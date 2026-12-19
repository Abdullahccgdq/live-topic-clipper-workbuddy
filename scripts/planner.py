"""Turn topic time ranges into an extraction plan, without editorial judgement."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
import re
import unicodedata

from common import ClipError, safe_name

VERSION = '1.1.9'


def keyword_hits(transcript, topic, limit=12):
    """Lexical recall aid for one topic across the entire transcript.

    Generates CJK/alphanumeric n-grams from the topic title/content, drops
    phrases too common to discriminate, and returns the highest-scoring
    contiguous windows. These are clues for repeated/nested occurrences, not
    proof; semantic paraphrases without shared words still need reading.
    """
    segments = transcript.get('segments', [])
    if not segments:
        return []
    text = ' '.join(str(topic.get(key) or '') for key in ('title', 'content', 'notes'))
    runs = re.findall(r'[\u4e00-\u9fffA-Za-z0-9]+', text)
    terms = set()
    for run in runs:
        if 2 <= len(run) <= 6:
            terms.add(run)
        for size in (2, 3, 4):
            for index in range(len(run) - size + 1):
                terms.add(run[index:index + size])
    if not terms:
        return []
    texts = [segment.get('text', '') for segment in segments]
    total = len(texts)
    cap = max(3, int(total * 0.005))
    weighted = {}
    for term in sorted(terms):
        frequency = sum(1 for line in texts if term in line)
        if 0 < frequency <= cap:
            weighted[term] = (math.log((total + 1) / (frequency + 1)) + 0.5) * len(term)
    windows = []
    for segment, line in zip(segments, texts):
        matched = [term for term in sorted(weighted) if term in line]
        if not matched:
            continue
        score = sum(weighted[term] for term in matched)
        start, end = float(segment['start']), float(segment['end'])
        if windows and start - windows[-1]['end'] <= 8.0:
            window = windows[-1]
            window['end'] = max(window['end'], end)
            window['score'] += score
            window['terms'].update(matched)
            window['text'] = (window['text'] + ' ' + line)[:400]
        else:
            windows.append({'start': start, 'end': end, 'score': score,
                            'terms': set(matched), 'text': line[:400]})
    windows.sort(key=lambda row: row['score'], reverse=True)
    result = []
    for window in windows[:limit]:
        top = sorted(window['terms'], key=lambda term: (weighted[term], len(term)), reverse=True)[:5]
        result.append({'start': round(window['start'], 2), 'end': round(window['end'], 2),
                       'score': round(window['score'], 1), 'terms': top,
                       'text': window['text'][:120]})
    return result


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ClipError(f'{label} must be finite numeric seconds')
    return float(value)


def keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ClipError(f'{label} must be an object')
    unknown = set(value) - set(allowed)
    if unknown:
        raise ClipError(f'Unknown {label} fields: {sorted(unknown)}')


def topic_folders(topics):
    folders, occupied = {}, {}
    for topic in topics:
        folder = safe_name(topic['id'])[:24].rstrip(' .') + '_' + safe_name(topic['title'])[:60].rstrip(' .')
        folded = unicodedata.normalize('NFKC', folder).casefold()
        if folded in occupied:
            raise ClipError(f'Topic folder names collide: {occupied[folded]} / {topic["id"]}')
        occupied[folded] = topic['id']
        folders[topic['id']] = folder
    return folders


def _assign_file_stems(clips):
    # Keep the numeric stem for descriptions and private cache paths. Allocate
    # globally unique delivery names so importing all folders stays unambiguous.
    totals = Counter(c['topic_id'] for c in clips)
    used = set()
    for clip in clips:
        base = safe_name(clip['topic_title'])
        device = unicodedata.normalize('NFKC', base.split('.')[0]).strip().upper()
        if device in {'CONIN$', 'CONOUT$'} or safe_name(device) == '_' + device:
            base = '_' + base
        serial = '_' + clip['stem'] if totals[clip['topic_id']] > 1 else ''
        attempt = 1
        while True:
            suffix = (f'~{attempt}' if attempt > 1 else '') + serial
            # Reserve suffix space, even for a title truncated to the limit.
            name = safe_name(base[:60 - len(suffix)].rstrip(' .') + suffix)
            key = unicodedata.normalize('NFKC', name).casefold()
            if key not in used:
                used.add(key)
                clip['file_stem'] = name
                break
            attempt += 1


def make_plan(data, topics, duration, run_id):
    """Check only topic accounting and executable ranges. Allow nested/overlapping topics."""
    duration = number(duration, 'Source duration')
    if duration <= 0:
        raise ClipError('Source duration must be positive')
    keys(data, {'schema_version', 'run_id', 'clips', 'not_found_topic_ids'}, 'plan')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 2:
        raise ClipError('Plan schema_version must be 2')
    if data.get('run_id') != run_id:
        raise ClipError('Plan belongs to another run; use the current prepared template')
    if not isinstance(data.get('clips'), list) or not isinstance(data.get('not_found_topic_ids'), list):
        raise ClipError('Plan needs clips:[] and not_found_topic_ids:[]')
    index = {topic['id']: topic for topic in topics}
    folders = topic_folders(topics)
    clips, duplicates = [], set()
    for position, item in enumerate(data['clips'], 1):
        label = f'Clip {position}'
        keys(item, {'topic_id', 'match_start', 'start', 'next_topic_start'}, label)
        identifier = item.get('topic_id')
        if not isinstance(identifier, str) or identifier not in index:
            raise ClipError(f'{label} has an unknown topic_id')
        start = number(item.get('start'), f'{label}.start')
        match = number(item.get('match_start'), f'{label}.match_start')
        if 'next_topic_start' not in item:
            raise ClipError(f'{label} needs next_topic_start (null only at source end)')
        next_start = item['next_topic_start']
        end = duration if next_start is None else number(next_start, f'{label}.next_topic_start')
        if not 0 <= start <= match < end <= duration:
            raise ClipError(f'{label} must satisfy 0 <= start <= match_start < end <= source duration')
        # A related call opening may predate the default 20-second context window.
        identity = (identifier, start, end)
        if identity in duplicates:
            raise ClipError(f'Duplicate extraction for {identifier} at {start}--{end}')
        duplicates.add(identity)
        clips.append({'topic_id': identifier, 'topic_title': index[identifier]['title'],
                      'match_start': match, 'start': start, 'end': end,
                      'next_topic_start': next_start, 'folder': folders[identifier]})
    absent = data['not_found_topic_ids']
    if any(not isinstance(value, str) or value not in index for value in absent):
        raise ClipError('not_found_topic_ids contains an unknown topic')
    if len(set(absent)) != len(absent):
        raise ClipError('Duplicate not_found topic id')
    found = {clip['topic_id'] for clip in clips}
    if found.intersection(absent):
        raise ClipError('A topic cannot have clips and also be not_found')
    missing = set(index) - found - set(absent)
    if missing:
        raise ClipError(f'Topics not yet accounted for: {sorted(missing)}; locate all occurrences or explicitly record not_found after searching')
    order = {topic['id']: n for n, topic in enumerate(topics)}
    clips.sort(key=lambda c: (c['start'], c['end'], order[c['topic_id']]))
    serials = Counter()
    for n, clip in enumerate(clips, 1):
        serials[clip['topic_id']] += 1
        clip.update(clip_id=f'C{n:03d}', stem=f'{serials[clip["topic_id"]]:03d}')
    _assign_file_stems(clips)
    return {'schema_version': 2, 'run_id': run_id, 'source_duration': duration,
            'clips': clips, 'not_found_topic_ids': [t for t in index if t in absent]}


def relationships(clip, clips):
    """Describe retained overlaps. No overlap is removed, merged or downgraded."""
    result = []
    for other in clips:
        if other['topic_id'] == clip['topic_id']:
            continue
        lower, upper = max(clip['start'], other['start']), min(clip['end'], other['end'])
        if lower >= upper:
            continue
        if clip['start'] == other['start'] and clip['end'] == other['end']:
            kind = '同一原素材范围分别归属两个话题，均独立保留'
        elif clip['start'] <= other['start'] and other['end'] <= clip['end']:
            kind = '包含该话题片段；本段完整保留，该话题另存'
        elif other['start'] <= clip['start'] and clip['end'] <= other['end']:
            kind = '本段包含在该话题片段中；两份分别保留'
        else:
            kind = '部分内容重叠；两份分别保留'
        result.append({'topic_id': other['topic_id'], 'topic_title': other['topic_title'],
                       'stem': other['stem'], 'start': other['start'], 'end': other['end'],
                       'overlap_start': lower, 'overlap_end': upper, 'description': kind})
    return result


def context_at(transcript, at, duration):
    at = number(at, 'at')
    if not 0 <= at < duration:
        raise ClipError('at must be within the source timeline')
    start, end = max(0.0, at - 20.0), min(duration, at + 30.0)
    return {'match_start': at, 'preceding_window': {'start': start, 'end': at},
            'context_start': start, 'context_end': end,
            'previous_context_at': start if start > 0 else None,
            'segments': [deepcopy(s) for s in transcript['segments'] if s['start'] < end and s['end'] > start]}

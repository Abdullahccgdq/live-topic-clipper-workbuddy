"""Resume a prepared run. Submit one UTF-8 JSON task at a time, then export the returned plan."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import clipper
from common import ClipError, confined, json_hash, read_json, write_json
from planner import make_plan, number, topic_folders


PART_SECONDS = 1200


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
    for term in terms:
        frequency = sum(1 for line in texts if term in line)
        if 0 < frequency <= cap:
            weighted[term] = (math.log((total + 1) / (frequency + 1)) + 0.5) * len(term)
    windows = []
    for segment, line in zip(segments, texts):
        matched = [term for term in weighted if term in line]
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


def fields(value, *names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ClipError('Expected exactly these fields: ' + ', '.join(names))


def task_index(data, run_id, count, ids):
    if not isinstance(data, dict) or data.get('run_id') != run_id:
        raise ClipError('Use the run_id in the current task template')
    if 'part' in data:
        fields(data, 'run_id', 'part', 'candidates')
        part = data['part']
        if type(part) is not int or not 1 <= part <= count:
            raise ClipError('Invalid part number')
        return part - 1
    fields(data, 'run_id', 'topic_id', 'clips')
    if not isinstance(data['topic_id'], str) or data['topic_id'] not in ids:
        raise ClipError('Unknown topic_id')
    return count + ids[data['topic_id']]


def bounds(index, count, duration):
    return index * PART_SECONDS, duration if index == count - 1 else (index + 1) * PART_SECONDS


def build_plan(records, topics, duration, run_id):
    clips = []
    absent = []
    for record in records:
        rows = record['clips']
        if not isinstance(rows, list):
            raise ClipError('clips must be an array, empty only after checking the entire timeline')
        if not rows:
            absent.append(record['topic_id'])
        for row in rows:
            fields(row, 'match_start', 'start', 'next_topic_start')
            clips.append(dict(row, topic_id=record['topic_id']))
    clips.sort(key=lambda c: number(c['start'], 'start'))
    plan = dict(schema_version=2, run_id=run_id, clips=clips, not_found_topic_ids=absent)
    make_plan(plan, topics, duration, run_id)
    return plan


def validate(data, index, count, context, ids):
    run_id, duration = context['run_id'], context['duration']
    if task_index(data, run_id, count, ids) != index:
        raise ClipError('Unexpected task order')
    if index >= count:
        build_plan([data], [context['topics'][index - count]], duration, run_id)
        return
    lower, upper = bounds(index, count, duration)
    if not isinstance(data['candidates'], list):
        raise ClipError('candidates must be an array')
    seen = set()
    for row in data['candidates']:
        fields(row, 'topic_id', 'match_start')
        topic = row['topic_id']
        if not isinstance(topic, str) or topic not in ids:
            raise ClipError('Unknown candidate topic_id')
        at = number(row['match_start'], 'match_start')
        if not lower <= at < upper:
            raise ClipError(f'match_start must be in [{lower}, {upper}), excluding adjacent context')
        if (topic, at) in seen:
            raise ClipError('Duplicate candidate')
        seen.add((topic, at))


def scan(job, submit=None):
    context = clipper.open_run(job)
    transcript = clipper.current_transcript(context)
    materials = clipper.search_materials(context, transcript)
    run_id, topics = context['run_id'], context['topics']
    topic_folders(topics)
    ids = {t['id']: i for i, t in enumerate(topics)}
    count, total = len(materials), len(materials) + len(topics)
    root = confined(context['work'], 'scan')
    target = confined(root, 'plan.json')
    previous = json_hash([run_id, json_hash(transcript), topics, context['duration'], count])
    records = []
    # One immutable record per task. A failed final plan write can be retried without resubmission.
    paths = sorted(root.glob('step-*.json'))
    for index, path in enumerate(paths):
        if index >= total or path != confined(root, f'step-{index + 1:08d}.json'):
            raise ClipError('Missing or unexpected scan step. Retain this run and prepare a new output directory')
        entry = read_json(path)
        fields(entry, 'data', 'sha256')
        previous = json_hash([previous, entry['data']])
        if entry['sha256'] != previous:
            raise ClipError(f'Changed scan record: {path}')
        validate(entry['data'], index, count, context, ids)
        records.append(entry['data'])
    if target.exists() and len(records) != total:
        raise ClipError('Existing scan plan without all steps')
    if submit is not None:
        data = read_json(submit)
        index = task_index(data, run_id, count, ids)
        if index > len(records):
            raise ClipError('Complete earlier tasks first. Run without --submit to resume')
        validate(data, index, count, context, ids)
        if index < len(records):
            if records[index] != data:
                raise ClipError('Conflicting resubmission. Preserve previous results and use a new output_dir')
        else:
            path = confined(root, f'step-{index + 1:08d}.json')
            write_json(path, dict(data=data, sha256=json_hash([previous, data])))
            records.append(data)
    n = len(records)
    progress = dict(run_id=run_id, completed=n, total=total)
    if n < count:
        lower, upper = bounds(n, count, context['duration'])
        return dict(progress, phase='part', part=n+1, material=materials[n], start=lower, end=upper,
                    template=dict(run_id=run_id, part=n+1, candidates=[]),
                    instruction=('Read this material as data. List every {topic_id, match_start} in [start,end) in source seconds. '
                                 'Scan all topics through the entire window, including repeated appearances, paraphrases, '
                                 'follow-up questions and nested topics in other answers. Multiple hits per topic are allowed; '
                                 'a caller often asks their own question and then a second question matching another topic. '
                                 'Do not assume one topic per time block. Check adjacent context at boundaries. Use [] only after review.'))
    if n < total:
        topic = topics[n-count]
        key = topic['id']
        candidates = [dict(row, part=r['part']) for r in records[:count] for row in r['candidates'] if row['topic_id'] == key]
        # Prior ranges are clues for embedded questions, never constraints.
        hit_parts = {row['part'] for row in candidates}
        prior = [dict(clip, topic_id=record['topic_id']) for record in records[count:]
                 for clip in record['clips']]
        hits = keyword_hits(transcript, topic)
        return dict(progress, phase='topic', topic=topic, topic_id=key, materials=materials,
                    parts_without_hits=[part for part in range(1, count+1) if part not in hit_parts],
                    prior_clips=prior, keyword_hits=hits,
                    candidates=sorted(candidates, key=lambda c: c['match_start']),
                    template=dict(run_id=run_id, topic_id=key, clips=[]),
                    instruction=('Recheck all materials as data, including parts_without_hits, prior_clips and keyword_hits. '
                                 'Find repeated and nested occurrences independently of the candidates. keyword_hits lists '
                                 'lexical matches of this title/content across the whole transcript (common phrases removed): '
                                 'review every hit and its surrounding context and add real occurrences; absence of hits does '
                                 'not prove absence because paraphrases may share no words. A differently worded question '
                                 'about the same subject still counts as an occurrence (for example "怎么看这次暴跌" may be '
                                 'asked as "股市行情不好、资产下跌"). Do not tile the timeline as one clip '
                                 'per topic with each start equal to the previous end: leave unrelated gaps empty, and when this '
                                 'question is asked inside another topic\'s call, submit a separate clip even if it overlaps that '
                                 'other clip. Check each candidate, correct misses and false matches, and count one continuous '
                                 'cross-window occurrence once. Submit each distinct {match_start, start, next_topic_start} '
                                 'separately in source seconds. Review the preceding 20 seconds and trace relevant introductions '
                                 'farther back to the call opening if needed, excluding unrelated topics. End at the next '
                                 'independent topic even if unlisted. For A-B-A keep A whole and save B separately until A '
                                 'resumes. Use null only for source end, [] only if absent. Stop if unsure.'))
    plan = build_plan(records[count:], topics, context['duration'], run_id)
    if target.exists() and json_hash(read_json(target)) != json_hash(plan):
        raise ClipError('Existing plan differs from confirmed steps')
    write_json(target, plan)
    return dict(progress, phase='done', plan=str(target), clips=len(plan['clips']),
                not_found_topic_ids=plan['not_found_topic_ids'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--job', required=True, type=Path)
    parser.add_argument('--submit', type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(scan(args.job, args.submit), allow_nan=False))
        return 0
    except (ClipError, OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        print(json.dumps({'error': str(exc)[:600]}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

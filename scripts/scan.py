"""Resume a prepared run. Submit one UTF-8 JSON task at a time, then export the returned plan."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import clipper
from common import ClipError, confined, json_hash, read_json, write_json
from planner import keyword_hits, make_plan, number, topic_folders


PART_SECONDS = 1200
HIT_SCORE = 13.0
STRONG_HIT = 200.0
GAP_SECONDS = 20.0
FOLLOWUP_TAIL = 150.0
FOLLOWUP_SPAN = 75.0
FOLLOWUP = re.compile(r'最后一个问题|还有一个问题|还有个问题|再问一个|再问一下|另外.{0,4}问题|别的|其他问题|再咨询|还有一个')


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
    if 'topic_id' in data:
        fields(data, 'run_id', 'topic_id', 'clips')
        if not isinstance(data['topic_id'], str) or data['topic_id'] not in ids:
            raise ClipError('Unknown topic_id')
        return count + ids[data['topic_id']]
    fields(data, 'run_id', 'audit')
    return count + len(ids)


def bounds(index, count, duration):
    return index * PART_SECONDS, duration if index == count - 1 else (index + 1) * PART_SECONDS


def build_plan(records, audit, topics, duration, run_id):
    clips = []
    for record in records:
        rows = record['clips']
        if not isinstance(rows, list):
            raise ClipError('clips must be an array, empty only after checking the entire timeline')
        for row in rows:
            fields(row, 'match_start', 'start', 'next_topic_start')
            clips.append(dict(row, topic_id=record['topic_id']))
    for row in audit:
        if row['decision'] == 'include':
            clips.append(dict(topic_id=row['topic_id'], match_start=row['match_start'],
                              start=row['start'], next_topic_start=row['next_topic_start']))
    clips.sort(key=lambda c: number(c['start'], 'start'))
    found = {clip['topic_id'] for clip in clips}
    absent = [topic['id'] for topic in topics if topic['id'] not in found]
    plan = dict(schema_version=2, run_id=run_id, clips=clips, not_found_topic_ids=absent)
    make_plan(plan, topics, duration, run_id)
    return plan


def window_text(transcript, start, end, limit=260):
    parts, size = [], 0
    for segment in transcript.get('segments', []):
        if segment['end'] > start - 2.0 and segment['start'] < end + 2.0:
            text = str(segment.get('text', ''))
            parts.append(text)
            size += len(text)
            if size >= limit:
                break
    return ' '.join(parts)[:limit]


def content_overlap(text, topic, limit=8):
    def grams(value):
        clean = ''.join(ch for ch in value if not ch.isspace() and ch not in '，。,.!?！？、；;：:"“”‘’()（）')
        return {clean[i:i + 3] for i in range(len(clean) - 2)}
    shared = grams(text) & grams(str(topic.get('title') or '') + str(topic.get('content') or ''))
    return sorted(shared)[:limit]


def audit_candidates(transcript, topics, records, duration):
    """Collect windows the per-topic pass tends to miss: strong lexical hits outside a
    topic's own clips, follow-up questions at the end of a call, and uncovered gaps."""
    segments = transcript.get('segments', [])
    own, spans = {}, []
    for record in records:
        rows = []
        for clip in record['clips']:
            end = duration if clip['next_topic_start'] is None else float(clip['next_topic_start'])
            rows.append((float(clip['start']), end))
            spans.append((float(clip['start']), end))
        own[record['topic_id']] = rows

    def covered(topic_id, start, end):
        length = max(end - start, 0.01)
        return any(min(end, b) - max(start, a) >= 0.5 * length for a, b in own.get(topic_id, []))

    threshold = max(12.0, HIT_SCORE * math.log(len(segments) + 2))
    hits = []
    for topic in topics:
        for hit in keyword_hits(transcript, topic):
            if hit['score'] < threshold or covered(topic['id'], hit['start'], hit['end']):
                continue
            text = window_text(transcript, hit['start'], hit['end'])
            hits.append(dict(kind='hit', topic_id=topic['id'], start=hit['start'], end=hit['end'],
                             score=hit['score'], terms=hit['terms'],
                             topic_title=str(topic.get('title') or ''),
                             topic_content=str(topic.get('content') or '')[:300],
                             content_overlap=content_overlap(text, topic), text=text))
    hits.sort(key=lambda row: (-row['score'], row['topic_id'], row['start']))

    followups = []
    for topic_id, rows in own.items():
        for start, end in rows:
            last = None
            for segment in segments:
                at = float(segment['start'])
                if at < start or at >= end or end - at > FOLLOWUP_TAIL:
                    continue
                if not FOLLOWUP.search(str(segment.get('text', ''))):
                    continue
                if last is not None and at <= last[1]:
                    last[1] = max(last[1], min(end, at + FOLLOWUP_SPAN))
                    continue
                last = [at, min(end, at + FOLLOWUP_SPAN)]
                followups.append(last)
    merged_followups = []
    for start, end in sorted(followups):
        if merged_followups and start <= merged_followups[-1][1] + 0.5:
            merged_followups[-1][1] = max(merged_followups[-1][1], end)
        else:
            merged_followups.append([start, end])
    followup_rows = []
    for start, end in merged_followups:
        text = window_text(transcript, start, end)
        if text:
            followup_rows.append(dict(kind='followup', topic_id=None, start=round(start, 2),
                                      end=round(end, 2), score=None, terms=[], text=text))

    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    gap_rows = []
    for index in range(len(merged) - 1):
        start, end = merged[index][1], merged[index + 1][0]
        if end - start < GAP_SECONDS:
            continue
        text = window_text(transcript, start, end)
        if text:
            gap_rows.append(dict(kind='gap', topic_id=None, start=round(start, 2),
                                 end=round(end, 2), score=None, terms=[], text=text))

    rows = hits + followup_rows + gap_rows
    for index, row in enumerate(rows, 1):
        row['id'] = index
    return rows


def validate(data, index, count, context, ids):
    run_id, duration = context['run_id'], context['duration']
    if task_index(data, run_id, count, ids) != index:
        raise ClipError('Unexpected task order')
    if index >= count:
        build_plan([data], [], [context['topics'][index - count]], duration, run_id)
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


def validate_audit(data, candidates, records, context, ids):
    run_id, duration = context['run_id'], context['duration']
    fields(data, 'run_id', 'audit')
    if data['run_id'] != run_id:
        raise ClipError('Use the run_id in the current task template')
    if not isinstance(data['audit'], list):
        raise ClipError('audit must be an array')
    if len(data['audit']) != len(candidates):
        raise ClipError(f'audit needs exactly one entry for each of the {len(candidates)} candidate ids')
    index = {row['id']: row for row in candidates}
    own = {}
    for record in records:
        own[record['topic_id']] = [
            (float(clip['start']), duration if clip['next_topic_start'] is None else float(clip['next_topic_start']))
            for clip in record['clips']]
    seen = set()
    included = 0
    for entry in data['audit']:
        if not isinstance(entry, dict) or 'id' not in entry:
            raise ClipError('Each audit entry needs an id and a decision')
        key = entry['id']
        if type(key) is not int or key not in index or key in seen:
            raise ClipError('Audit ids must match the candidate list once each')
        seen.add(key)
        candidate = index[key]
        decision = entry.get('decision')
        if decision == 'skip':
            fields(entry, 'id', 'decision', 'reason')
            if not isinstance(entry['reason'], str) or len(entry['reason'].strip()) < 4:
                raise ClipError(f'Audit {key} skipped without a concrete reason')
            continue
        if decision != 'include':
            raise ClipError(f'Audit {key} needs decision include or skip')
        included += 1
        fields(entry, 'id', 'decision', 'topic_id', 'match_start', 'start', 'next_topic_start')
        topic = entry['topic_id']
        if not isinstance(topic, str) or topic not in ids:
            raise ClipError(f'Audit {key} has an unknown topic_id')
        if candidate['kind'] == 'hit' and topic != candidate['topic_id']:
            raise ClipError(f'Audit {key} is a hit for {candidate["topic_id"]}; include it under that topic or skip it')
        start = number(entry['start'], f'Audit {key}.start')
        match = number(entry['match_start'], f'Audit {key}.match_start')
        next_start = entry['next_topic_start']
        end = duration if next_start is None else number(next_start, f'Audit {key}.next_topic_start')
        if not 0 <= start <= match < end <= duration:
            raise ClipError(f'Audit {key} must satisfy 0 <= start <= match_start < end <= source duration')
        if start < candidate['start'] - 20 or end > candidate['end'] + 20:
            raise ClipError(f'Audit {key} bounds must stay within 20 seconds of its window '
                            f'{candidate["start"]}--{candidate["end"]}')
        if min(end, candidate['end']) - max(start, candidate['start']) < min(2.0, (candidate['end'] - candidate['start']) / 2):
            raise ClipError(f'Audit {key} clip must overlap its candidate window')
        for a, b in own.get(topic, []):
            overlap = min(end, b) - max(start, a)
            if overlap >= 0.8 * min(end - start, b - a):
                raise ClipError(f'Audit {key} repeats a clip already submitted for {topic}')
    strong = sorted((row for row in candidates if row['kind'] == 'hit' and row['score'] >= STRONG_HIT),
                    key=lambda row: -row['score'])
    if included == 0 and strong:
        top = ', '.join(
            f'#{row["id"]} {row["topic_id"]} score {row["score"]:.0f}' +
            (f' shared {"/".join(row["content_overlap"][:3])}' if row.get('content_overlap') else '')
            for row in strong[:3])
        raise ClipError('Audit skipped every candidate although strong lexical hits remain (' + top +
                        '). Compare each hit text with its topic_content: a repeated occurrence inside another '
                        'topic\'s answer still counts. Include the real ones or explain why each is unrelated')


def scan(job, submit=None):
    context = clipper.open_run(job)
    transcript = clipper.current_transcript(context)
    materials = clipper.search_materials(context, transcript)
    run_id, topics = context['run_id'], context['topics']
    topic_folders(topics)
    ids = {t['id']: i for i, t in enumerate(topics)}
    count = len(materials)
    total = count + len(topics) + 1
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
        if index == total - 1:
            candidates = audit_candidates(transcript, topics, records[count:count + len(topics)], context['duration'])
            validate_audit(entry['data'], candidates, records[count:count + len(topics)], context, ids)
        else:
            validate(entry['data'], index, count, context, ids)
        records.append(entry['data'])
    if target.exists() and len(records) != total:
        raise ClipError('Existing scan plan without all steps')
    if submit is not None:
        data = read_json(submit)
        index = task_index(data, run_id, count, ids)
        if index > len(records):
            raise ClipError('Complete earlier tasks first. Run without --submit to resume')
        if index == total - 1:
            candidates = audit_candidates(transcript, topics, records[count:count + len(topics)], context['duration'])
            validate_audit(data, candidates, records[count:count + len(topics)], context, ids)
        else:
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
                                 'The material may end with program keyword hints (lexical clues, not conclusions): verify each in '
                                 'context and add real occurrences. Scan all topics through the entire window, including repeated '
                                 'appearances, paraphrases, follow-up questions and nested topics in other answers. Multiple hits '
                                 'per topic are allowed; a caller often asks their own question and then a second question matching '
                                 'another topic. Do not assume one topic per time block. Check adjacent context at boundaries. '
                                 'Use [] only after review.'))
    if n < count + len(topics):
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
    if n < total:
        candidates = audit_candidates(transcript, topics, records[count:count + len(topics)], context['duration'])
        return dict(progress, phase='audit', candidates=candidates,
                    template=dict(run_id=run_id, audit=[]),
                    instruction=('Audit the candidate windows below before the plan is built. Read every candidate text; '
                                 'for each id either include it as a real occurrence of a listed topic or skip it with a short reason. '
                                 'kind=hit is a lexical match tied to topic_id; each hit also shows topic_title, topic_content '
                                 'and content_overlap (three-character phrases shared with the topic row) as clues, not verdicts. '
                                 'Compare the window with topic_content: include it when the window repeats or '
                                 'paraphrases the experience or opinion written in topic_content, even if it is said while answering '
                                 'another caller or sits inside another topic\'s clip (a brief nested mention of 5-20 seconds counts, '
                                 'overlapping another clip is allowed). Generic scripts repeated to many callers (发私信、退50、'
                                 '整理成文字) are not an occurrence unless topic_content is about that script. skip when the words '
                                 'are about something else. kind=followup is the end of a call where the caller '
                                 'asks another question: map it to the topic that question matches, or skip if none. kind=gap is '
                                 'speech between two clips: map it to any topic it matches, or skip. Do not bulk-skip: high-score '
                                 'hits and follow-up questions are exactly where repeated occurrences hide. An audit that skips '
                                 'every candidate while any hit has score >= 200 is rejected, so re-read those hits against '
                                 'topic_content and include the real ones. Each include entry is '
                                 '{"id": n, "decision": "include", "topic_id": "Txxx", "match_start": a, "start": b, '
                                 '"next_topic_start": c} in source seconds with bounds within about 20 seconds of the window; each '
                                 'skip entry is {"id": n, "decision": "skip", "reason": "..."}.'))
    plan = build_plan(records[count:count + len(topics)], records[total - 1]['audit'],
                      topics, context['duration'], run_id)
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

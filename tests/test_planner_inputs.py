"""Regression tests for extraction scope, not editorial assessment."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import ClipError, read_json, write_json, write_text
from inputs import load_topics, load_transcript
from planner import context_at, make_plan, relationships, topic_folders
from asr import chunk_ranges, merge_segments

TOPICS = [{'id': 'A', 'title': '外层话题', 'content': '', 'notes': ''},
          {'id': 'B', 'title': '内嵌话题', 'content': '', 'notes': ''},
          {'id': 'C', 'title': '未出现话题', 'content': '', 'notes': ''}]


def sample_plan():
    return {'schema_version': 2, 'run_id': 'test-run',
            'clips': [{'topic_id': 'A', 'match_start': 25, 'start': 15, 'next_topic_start': 80},
                      {'topic_id': 'B', 'match_start': 43, 'start': 40, 'next_topic_start': 50},
                      {'topic_id': 'A', 'match_start': 100, 'start': 95, 'next_topic_start': None}],
            'not_found_topic_ids': ['C']}


class PlanTests(unittest.TestCase):
    def test_outer_inner_and_same_topic_multiple(self):
        plan = make_plan(sample_plan(), TOPICS, 120, 'test-run')
        self.assertEqual([(c['topic_id'], c['start'], c['end'], c['stem']) for c in plan['clips']],
                         [('A', 15, 80, '001'), ('B', 40, 50, '001'), ('A', 95, 120, '002')])
        self.assertIn('包含该话题片段', relationships(plan['clips'][0], plan['clips'])[0]['description'])
        self.assertIn('本段包含在', relationships(plan['clips'][1], plan['clips'])[0]['description'])

    def test_no_status_or_evidence_requirement(self):
        result = make_plan(sample_plan(), TOPICS, 120, 'test-run')
        self.assertEqual(len(result['clips']), 3)
        self.assertNotIn('status', result['clips'][0])
        self.assertNotIn('coverage_complete', result)

    def test_all_topics_must_be_accounted_for(self):
        data = sample_plan()
        data['not_found_topic_ids'] = []
        with self.assertRaisesRegex(ClipError, 'not yet accounted'):
            make_plan(data, TOPICS, 120, 'test-run')

    def test_empty_delivery_can_record_all_topics_not_found(self):
        data = {'schema_version': 2, 'run_id': 'r', 'clips': [], 'not_found_topic_ids': ['C', 'B', 'A']}
        self.assertEqual(make_plan(data, TOPICS, 120, 'r')['not_found_topic_ids'], ['A', 'B', 'C'])

    def test_first_twenty_seconds_available(self):
        transcript = {'segments': [{'start': 0, 'end': 4, 'text': '开场'}, {'start': 20, 'end': 25, 'text': '话题'}]}
        result = context_at(transcript, 22, 120)
        self.assertEqual(result['preceding_window'], {'start': 2, 'end': 22})
        self.assertEqual(len(result['segments']), 2)
        self.assertEqual(context_at(transcript, 5, 120)['preceding_window']['start'], 0)

    def test_related_lead_in_is_optional_not_fixed_padding(self):
        data = sample_plan()
        data['clips'][0]['start'] = data['clips'][0]['match_start']
        self.assertEqual(make_plan(data, TOPICS, 120, 'test-run')['clips'][0]['start'], 25)

    def test_bad_time_fields_rejected(self):
        cases = [('start', -1), ('start', True), ('start', float('nan')),
                 ('match_start', 9), ('next_topic_start', 121), ('next_topic_start', 20)]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                data = sample_plan()
                data['clips'][0][field] = value
                with self.assertRaises(ClipError):
                    make_plan(data, TOPICS, 120, 'test-run')

    def test_more_than_twenty_second_lead_in_rejected(self):
        data = sample_plan()
        data['clips'][0]['match_start'] = 40
        with self.assertRaisesRegex(ClipError, '20 seconds'):
            make_plan(data, TOPICS, 120, 'test-run')

    def test_duplicate_same_topic_range_rejected(self):
        data = sample_plan()
        data['clips'].append(deepcopy(data['clips'][0]))
        with self.assertRaisesRegex(ClipError, 'Duplicate extraction'):
            make_plan(data, TOPICS, 120, 'test-run')

    def test_identical_and_partially_overlapping_different_topics_preserved(self):
        data = sample_plan()
        data['clips'][1].update(start=15, match_start=20, next_topic_start=80)
        plan = make_plan(data, TOPICS, 120, 'test-run')
        self.assertEqual(len(plan['clips']), 3)
        self.assertIn('同一原素材范围', relationships(plan['clips'][0], plan['clips'])[0]['description'])
        data['clips'][1].update(start=70, match_start=75, next_topic_start=90)
        plan = make_plan(data, TOPICS, 120, 'test-run')
        self.assertIn('部分内容重叠', relationships(plan['clips'][0], plan['clips'])[0]['description'])

    def test_next_topic_can_be_outside_requested_table(self):
        data = sample_plan()
        data['clips'][0]['next_topic_start'] = 84.25
        self.assertEqual(make_plan(data, TOPICS, 120, 'test-run')['clips'][0]['end'], 84.25)

    def test_stale_run_rejected(self):
        with self.assertRaisesRegex(ClipError, 'another run'):
            make_plan(sample_plan(), TOPICS, 120, 'different-run')

    def test_contradictory_and_unknown_not_found_rejected(self):
        for missing in [['A', 'C'], ['unknown'], ['C', 'C']]:
            data = sample_plan()
            data['not_found_topic_ids'] = missing
            with self.assertRaises(ClipError):
                make_plan(data, TOPICS, 120, 'test-run')

    def test_old_review_fields_not_part_of_new_interface(self):
        data = sample_plan()
        data['coverage'] = []
        with self.assertRaisesRegex(ClipError, 'Unknown plan'):
            make_plan(data, TOPICS, 120, 'test-run')

    def test_portable_folder_collision_rejected(self):
        with self.assertRaisesRegex(ClipError, 'collide'):
            topic_folders([{'id': 'a', 'title': 'X'}, {'id': 'A', 'title': 'x'}])


class InputAndASRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = ROOT / '.validation' / ('inputs-' + uuid.uuid4().hex[:8])
        cls.work.mkdir(parents=True)

    def test_csv_literal_topics_ignores_editorial_columns(self):
        path = self.work / 'topics.csv'
        write_text(path, '编号,话题,内容,评分,禁用\nA,测试话题,要找的内容,任意文本,任意文本\n')
        topics = load_topics(path)
        self.assertEqual(topics[0], {'id': 'A', 'title': '测试话题', 'content': '要找的内容', 'notes': ''})

    def test_srt_preserves_source_times_without_invented_words(self):
        path = self.work / 'source.srt'
        write_text(path, '1\n00:00:02,000 --> 00:00:04,000\n内容\n')
        segment = load_transcript(path, 5)['segments'][0]
        self.assertEqual((segment['start'], segment['end']), (2, 4))
        self.assertNotIn('words', segment)

    def test_xlsx_topics_with_existing_openpyxl(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest('Optional existing openpyxl unavailable')
        workbook = Workbook()
        workbook.active.append(['编号', '话题', '内容'])
        workbook.active.append(['X', '表格话题', '字面内容'])
        path = self.work / 'topics.xlsx'
        workbook.save(path)
        workbook.close()
        self.assertEqual(load_topics(path)[0]['id'], 'X')

    def test_offline_asr_chunks_keep_original_timeline(self):
        ranges = chunk_ranges(25, 10, 5)
        self.assertEqual(ranges[1]['read_start'], 5)
        parts = [(ranges[0], [{'start': 1, 'end': 3, 'text': 'A'}]),
                 (ranges[1], [{'start': 11, 'end': 14, 'text': 'B'}])]
        merged, removed = merge_segments(parts)
        self.assertEqual([(s['start'], s['end']) for s in merged], [(1, 3), (11, 14)])
        self.assertEqual(removed, 0)


if __name__ == '__main__':
    unittest.main()

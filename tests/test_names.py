"""Delivery filename and subtitle configuration regressions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from clipper import load_job
from common import ClipError
from planner import make_plan


def names(titles, order):
    topics = [{'id': str(i), 'title': title} for i, title in enumerate(titles)]
    clips = [{'topic_id': str(i), 'start': n, 'match_start': n, 'next_topic_start': n + 1}
             for n, i in enumerate(order)]
    data = {'schema_version': 2, 'run_id': 'r', 'not_found_topic_ids': [], 'clips': clips[::-1]}
    return [c['file_stem'] for c in make_plan(data, topics, len(order), 'r')['clips']]


class NameTests(unittest.TestCase):
    def test_numbering_is_chronological_and_per_topic(self):
        self.assertEqual(names(['房价', '就业'], [0, 1, 0]), ['房价_001', '就业', '房价_002'])

    def test_reserved_and_disallowed_characters(self):
        result = names(['CON.txt', 'A/B:Q? .', '..', 'LPT²', 'NUL .x'], range(5))
        self.assertEqual(result, ['_CON.txt', 'A_B_Q_', 'untitled', '_LPT²', '_NUL .x'])

    def test_collisions_after_normalization_and_serials(self):
        result = names(['A/B', 'a:b', 'Ａ_B_001', 'a_b_002'], [0, 1, 2, 3, 0])
        self.assertEqual(result, ['A_B_001', 'a_b', 'Ａ_B_001~2', 'a_b_002', 'A_B~2_002'])

    def test_truncated_titles_keep_unique_suffixes(self):
        result = names(['话' * 120, '话' * 119 + '尾'], [0, 1, 0, 1])
        self.assertEqual(len(set(result)), 4)
        self.assertTrue(all(len(s) <= 60 for s in result))
        self.assertTrue(result[1].endswith('~2_001'))
        self.assertTrue(result[3].endswith('~2_002'))

    def test_non_boolean_subtitles_rejected(self):
        for value in (None, 1, 0, 'false', []):
            data = {'schema_version': 2, 'project_id': 'test', 'subtitles': value}
            with self.subTest(value=value), patch('clipper.read_json', return_value=data):
                with self.assertRaisesRegex(ClipError, 'subtitles must be boolean'):
                    load_job(__file__)

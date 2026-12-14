from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from asr import merge_segments  # noqa: E402


def chunk(core_start, core_end, read_start, read_end):
    return {"start": core_start, "end": core_end,
            "read_start": read_start, "read_end": read_end}


def segment(start, end, text="同一句话", confidence=-0.5):
    return {"start": start, "end": end, "text": text, "avg_logprob": confidence}


class ChunkSeamMergeTests(unittest.TestCase):
    def setUp(self):
        self.left = chunk(0, 10, 0, 15)
        self.right = chunk(10, 20, 5, 25)

    def assert_single_seam_utterance(self, first, second):
        merged, removed = merge_segments([
            (self.left, [segment(*first)]),
            (self.right, [segment(*second)]),
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["text"], "同一句话")
        self.assertEqual(removed, 1)
        self.assertEqual(merged[0]["id"], "S000001")

    def test_opposite_midpoint_shifts_do_not_drop_both_hypotheses(self):
        # The segment centers fall on the other chunk's side of the seam.
        self.assert_single_seam_utterance((9.1, 11.1), (8.9, 10.9))

    def test_reverse_midpoint_shift_does_not_duplicate_hypothesis(self):
        self.assert_single_seam_utterance((8.9, 10.9), (9.1, 11.1))

    def test_best_measured_confidence_is_kept_without_fabricating_times(self):
        first = segment(9.1, 11.1, confidence=-0.8)
        second = segment(8.9, 10.9, confidence=-0.1)
        merged, removed = merge_segments([(self.left, [first]), (self.right, [second])])
        self.assertEqual(removed, 1)
        self.assertEqual((merged[0]["start"], merged[0]["end"]), (8.9, 10.9))

    def test_real_repetition_with_distinct_time_is_preserved(self):
        merged, removed = merge_segments([
            (self.left, [segment(9.0, 9.8), segment(10.2, 11.0)]),
            (self.right, []),
        ])
        self.assertEqual(len(merged), 2)
        self.assertEqual(removed, 0)
        self.assertEqual([s["id"] for s in merged], ["S000001", "S000002"])

    def test_real_repetition_in_one_chunk_is_never_deduplicated(self):
        repeated = [segment(2, 3), segment(5, 6)]
        merged, removed = merge_segments([(self.left, repeated), (self.right, [])])
        self.assertEqual(len(merged), 2)
        self.assertEqual(removed, 0)

    def test_real_repetition_uses_word_times_when_segment_envelopes_overlap(self):
        first = segment(9.0, 11.0)
        first["words"] = [{"start": 9.8, "end": 10.0, "text": "同一句话"}]
        second = segment(9.5, 11.5)
        second["words"] = [{"start": 10.1, "end": 10.3, "text": "同一句话"}]
        merged, removed = merge_segments([(self.left, [first]), (self.right, [second])])
        self.assertEqual(len(merged), 2)
        self.assertEqual(removed, 0)

    def test_different_text_at_same_seam_time_is_preserved(self):
        merged, removed = merge_segments([
            (self.left, [segment(9.1, 11.1, "上一句")]),
            (self.right, [segment(8.9, 10.9, "下一句")]),
        ])
        self.assertEqual([s["text"] for s in merged], ["下一句", "上一句"])
        self.assertEqual(removed, 0)

    def test_matching_text_without_strong_temporal_overlap_is_preserved(self):
        merged, removed = merge_segments([
            (self.left, [segment(8.0, 9.0)]),
            (self.right, [segment(10.0, 11.0)]),
        ])
        self.assertEqual(len(merged), 2)
        self.assertEqual(removed, 0)

    def test_segments_outside_midpoint_owner_are_not_discarded(self):
        single = segment(9.5, 11.0)
        merged, removed = merge_segments([(self.left, [single]), (self.right, [])])
        self.assertEqual([(s["start"], s["end"]) for s in merged], [(9.5, 11.0)])
        self.assertEqual(removed, 0)

    def test_whitespace_only_text_difference_still_reconciles(self):
        merged, removed = merge_segments([
            (self.left, [segment(9.1, 11.1, "  同一句  话 ")]),
            (self.right, [segment(8.9, 10.9, "同一句  话")]),
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual(removed, 1)


if __name__ == "__main__":
    unittest.main()

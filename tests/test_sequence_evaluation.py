import unittest

import numpy as np

from toddler_ar.sequence_evaluation import (
    boundary_events,
    boundary_f1_counts,
    concordance_correlation_coefficient,
    contiguous_blocks,
    match_bouts,
    normalized_edit_score,
    run_length_segments,
    segment_f1_counts,
)


class SequenceEvaluationTests(unittest.TestCase):
    def test_annotation_gap_breaks_identical_labels_into_distinct_segments(self):
        timestamps = np.asarray([0.0, 0.5, 2.0, 2.5])
        blocks = contiguous_blocks(timestamps, 0.5)
        segments = run_length_segments(np.zeros(4, dtype=np.int64), blocks)
        self.assertEqual(blocks, [(0, 2), (2, 4)])
        self.assertEqual(len(segments), 2)
        self.assertNotEqual(segments[0].block, segments[1].block)

    def test_segment_f1_uses_temporal_iou_and_one_to_one_matching(self):
        blocks = [(0, 4)]
        truth = run_length_segments(np.asarray([0, 0, 1, 1]), blocks)
        prediction = run_length_segments(np.asarray([0, 0, 0, 1]), blocks)
        self.assertEqual(segment_f1_counts(truth, prediction, 0.50), (2, 0, 0, 1.0))
        self.assertEqual(segment_f1_counts(truth, prediction, 0.75), (0, 2, 2, 0.0))

    def test_normalized_edit_score_penalizes_inserted_segment(self):
        blocks = [(0, 4)]
        truth = run_length_segments(np.asarray([0, 0, 1, 1]), blocks)
        prediction = run_length_segments(np.asarray([0, 2, 2, 1]), blocks)
        self.assertAlmostEqual(normalized_edit_score(truth, prediction), 100 * 2 / 3)

    def test_hungarian_bout_matching_requires_same_class_and_minimum_iou(self):
        blocks = [(0, 6)]
        truth = run_length_segments(np.asarray([0, 0, 1, 1, 0, 0]), blocks)
        prediction = run_length_segments(np.asarray([0, 0, 1, 0, 0, 0]), blocks)
        matches, matched_truth, matched_prediction = match_bouts(
            truth, prediction, minimum_iou=0.10
        )
        self.assertEqual(len(matches), 3)
        self.assertEqual(matched_truth, {0, 1, 2})
        self.assertEqual(matched_prediction, {0, 1, 2})

    def test_boundary_metrics_exclude_outer_block_edges(self):
        blocks = [(0, 6)]
        truth = run_length_segments(np.asarray([0, 0, 1, 1, 2, 2]), blocks)
        prediction = run_length_segments(np.asarray([0, 0, 0, 1, 2, 2]), blocks)
        true_onsets = boundary_events(truth, "onset", 0.5)
        predicted_onsets = boundary_events(prediction, "onset", 0.5)
        self.assertEqual(len(true_onsets), 2)
        self.assertEqual(len(predicted_onsets), 2)
        self.assertEqual(
            boundary_f1_counts(true_onsets, predicted_onsets, 0.5),
            (2, 0, 0, 1.0),
        )

    def test_concordance_is_one_for_identical_durations(self):
        values = np.asarray([1.0, 2.0, 5.0])
        self.assertAlmostEqual(concordance_correlation_coefficient(values, values), 1.0)


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.bouts import (  # noqa: E402
    context_support_table,
    count_adjacent_transitions,
    extract_bouts,
)


class BoutTests(unittest.TestCase):
    def test_unknown_interval_breaks_bout(self) -> None:
        labels = np.array([0, 0, -1, -1, 0, 0, 1, 1])
        valid = labels >= 0
        bouts = extract_bouts(labels, valid)
        np.testing.assert_array_equal(bouts.label, [0, 0, 1])
        np.testing.assert_array_equal(bouts.start, [0, 4, 6])
        np.testing.assert_array_equal(bouts.end, [2, 6, 8])

    def test_transition_is_not_counted_across_unknown_gap(self) -> None:
        labels = np.array([0, 0, -1, 1, 1, 2])
        valid = labels >= 0
        self.assertEqual(count_adjacent_transitions(labels, valid), 1)

    def test_bout_lengths_sum_to_valid_samples(self) -> None:
        labels = np.array([-1, 0, 0, 1, 1, 1, -1, 2])
        valid = labels >= 0
        bouts = extract_bouts(labels, valid)
        self.assertEqual(int(bouts.length.sum()), int(np.count_nonzero(valid)))

    def test_context_support_uses_50_percent_overlap(self) -> None:
        bouts = pd.DataFrame(
            {
                "subject_id": ["1", "2"],
                "class_id": [0, 0],
                "duration_seconds": [2.0, 5.0],
            }
        )
        table = context_support_table(bouts, ["class_id"], [2], overlap_fraction=0.5)
        self.assertEqual(int(table.loc[0, "bouts_at_least_context"]), 2)
        self.assertEqual(int(table.loc[0, "possible_pure_windows_50pct_overlap"]), 5)


if __name__ == "__main__":
    unittest.main()

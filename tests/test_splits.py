from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.splits import (  # noqa: E402
    PartitionProblem,
    assignment_from_permutation,
    balanced_capacities,
    constraints_pass,
    partition_score,
)


class SplitTests(unittest.TestCase):
    def test_balanced_capacities(self) -> None:
        self.assertEqual(balanced_capacities(48, 5), (10, 10, 10, 9, 9))
        self.assertEqual(sum(balanced_capacities(39, 3)), 39)

    def test_assignment_preserves_capacities(self) -> None:
        assignment = assignment_from_permutation(np.arange(10), (4, 3, 3))
        np.testing.assert_array_equal(np.bincount(assignment), [4, 3, 3])

    def test_constraints_require_class_presence_in_fold_and_complement(self) -> None:
        presence = np.array(
            [
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1],
            ],
            dtype=bool,
        )
        self.assertTrue(constraints_pass(np.array([0, 0, 1, 1]), presence))
        presence[0, 1] = False
        presence[1, 1] = False
        self.assertFalse(constraints_pass(np.array([0, 0, 1, 1]), presence))

    def test_more_balanced_assignment_has_lower_score(self) -> None:
        features = np.array([[10, 0], [10, 0], [0, 10], [0, 10]], dtype=float)
        class_durations = np.array([[10, 1], [10, 1], [1, 10], [1, 10]], dtype=float)
        problem = PartitionProblem(
            balance_features=features,
            feature_weights=np.ones(2),
            class_durations=class_durations,
            class_presence=class_durations > 0,
            capacities=(2, 2),
        )
        balanced = np.array([0, 1, 0, 1])
        unbalanced = np.array([0, 0, 1, 1])
        self.assertLess(partition_score(balanced, problem), partition_score(unbalanced, problem))


if __name__ == "__main__":
    unittest.main()

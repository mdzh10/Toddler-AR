from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.multicollinearity import fit_multicollinearity_filter  # noqa: E402


class MulticollinearityTests(unittest.TestCase):
    def test_removes_constant_and_correlated_features_deterministically(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.normal(size=500)
        x = np.column_stack((a, 2 * a, rng.normal(size=500), np.ones(500)))
        result = fit_multicollinearity_filter(x, ("a", "a_copy", "b", "constant"), seed=2)
        self.assertIn(0, result.kept_indices)
        self.assertNotIn(1, result.kept_indices)
        self.assertNotIn(3, result.kept_indices)
        stages = {row["feature"]: row["stage"] for row in result.removed_rows}
        self.assertEqual(stages["a_copy"], "spearman_cluster")
        self.assertEqual(stages["constant"], "near_zero_variance")

    def test_mask_uses_only_supplied_training_rows(self) -> None:
        rng = np.random.default_rng(11)
        train = np.column_stack((np.arange(20), np.arange(20), rng.normal(size=20)))
        result = fit_multicollinearity_filter(train, ("first", "copy", "quadratic"))
        self.assertEqual(result.kept_indices.tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.timeline import (  # noqa: E402
    build_lookup_arrays,
    resample_continuous_timeline,
    target_source_indices,
)


class TimelineTests(unittest.TestCase):
    def setUp(self) -> None:
        fine_to_class = {i: i % 5 for i in range(24)}
        fine_to_class[4] = None
        self.behavior_lookup, self.transient_lookup = build_lookup_arrays(
            fine_to_class, {9, 14, 15, 17, 18, 20}
        )

    def test_exact_100_to_50_label_alignment(self) -> None:
        source_n = 101
        t = np.arange(source_n) / 100.0
        accel = np.column_stack(
            [np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), np.ones(source_n)]
        )
        fine = np.arange(source_n) % 24
        result = resample_continuous_timeline(
            accel,
            fine,
            source_hz=100,
            target_hz=50,
            behavior_lookup=self.behavior_lookup,
            transient_lookup=self.transient_lookup,
        )
        self.assertEqual(len(result.accel), 51)
        np.testing.assert_array_equal(result.source_indices, np.arange(0, 101, 2))
        np.testing.assert_array_equal(result.fine_labels, fine[::2])

    def test_unknown_and_excluded_labels_remain_invalid(self) -> None:
        accel = np.zeros((8, 3), dtype=float)
        fine = np.array([-1, -1, 4, 4, 9, 9, 23, 23])
        result = resample_continuous_timeline(
            accel,
            fine,
            source_hz=100,
            target_hz=50,
            behavior_lookup=self.behavior_lookup,
            transient_lookup=self.transient_lookup,
        )
        np.testing.assert_array_equal(result.fine_labels, [-1, 4, 9, 23])
        np.testing.assert_array_equal(result.valid_mask, [False, False, True, True])
        np.testing.assert_array_equal(result.transient_labels, [-1, -1, 1, 0])

    def test_target_indices_are_bounded(self) -> None:
        indices = target_source_indices(100, 100, 50, 50)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 98)
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < 100))

    def test_antialias_filter_suppresses_above_nyquist_signal(self) -> None:
        source_hz = 100
        t = np.arange(source_hz * 10) / source_hz
        low = np.sin(2 * np.pi * 5 * t)
        high = np.sin(2 * np.pi * 30 * t)
        fine = np.zeros(len(t), dtype=int)
        low_result = resample_continuous_timeline(
            np.column_stack([low, low, low]),
            fine,
            source_hz,
            50,
            self.behavior_lookup,
            self.transient_lookup,
        ).accel[:, 0]
        high_result = resample_continuous_timeline(
            np.column_stack([high, high, high]),
            fine,
            source_hz,
            50,
            self.behavior_lookup,
            self.transient_lookup,
        ).accel[:, 0]
        central = slice(25, -25)
        low_rms = float(np.sqrt(np.mean(low_result[central] ** 2)))
        high_rms = float(np.sqrt(np.mean(high_result[central] ** 2)))
        self.assertGreater(low_rms, 0.6)
        self.assertLess(high_rms, 0.05)


if __name__ == "__main__":
    unittest.main()

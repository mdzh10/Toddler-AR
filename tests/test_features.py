from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.features import extract_features_183, feature_names, feature_specs  # noqa: E402


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 50.0
        self.names = feature_names(self.fs)

    def test_dictionary_has_183_unique_features(self) -> None:
        specs = feature_specs(self.fs)
        self.assertEqual(len(specs), 183)
        self.assertEqual(len(set(self.names)), 183)
        self.assertEqual([row.index for row in specs], list(range(1, 184)))
        self.assertEqual(sum(row.source_set == "legacy_124" for row in specs), 124)
        self.assertEqual(sum(row.source_set == "added_59" for row in specs), 59)

    def test_synthetic_inputs_are_finite_across_contexts(self) -> None:
        rng = np.random.default_rng(7)
        for seconds in range(1, 11):
            n = int(seconds * self.fs)
            t = np.arange(n) / self.fs
            inputs = (
                np.column_stack((np.zeros(n), np.zeros(n), np.ones(n))),
                np.column_stack((0.1 * np.sin(2 * np.pi * t),
                                 0.05 * np.cos(2 * np.pi * t),
                                 np.ones(n))),
                rng.normal(size=(n, 3)),
            )
            for window in inputs:
                features = extract_features_183(window, self.fs)
                self.assertEqual(features.shape, (183,))
                self.assertTrue(np.isfinite(features).all())

    def test_rms_peak_and_enmo_constant_gravity(self) -> None:
        window = np.column_stack((np.zeros(50), np.zeros(50), np.ones(50)))
        values = dict(zip(self.names, extract_features_183(window, self.fs)))
        self.assertAlmostEqual(values["Z_RMS"], 1.0)
        self.assertAlmostEqual(values["Z_PeakValue"], 1.0)
        self.assertAlmostEqual(values["ENMO_Mean"], 0.0)
        self.assertAlmostEqual(values["Inclination_Z"], np.pi / 2)

    def test_orientation_terms_do_not_claim_yaw(self) -> None:
        orientation = [row for row in feature_specs(self.fs) if row.family == "orientation"]
        self.assertEqual([row.name for row in orientation],
                         ["Inclination_X", "Inclination_Y", "Inclination_Z"])
        self.assertEqual(orientation[1].legacy_alias, "yaw")
        self.assertIn("not heading", orientation[1].parameters)

    def test_dominant_frequency_tracks_sinusoid(self) -> None:
        seconds = 5
        t = np.arange(int(seconds * self.fs)) / self.fs
        window = np.column_stack((np.sin(2 * np.pi * 3 * t), np.zeros(len(t)), np.ones(len(t))))
        values = dict(zip(self.names, extract_features_183(window, self.fs)))
        self.assertAlmostEqual(values["DominantFrequency_X"], 3.0, places=6)

    def test_invalid_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_features_183(np.zeros((50, 2)), self.fs)


if __name__ == "__main__":
    unittest.main()

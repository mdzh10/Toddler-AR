from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.labels import load_label_spec  # noqa: E402


class LabelMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_label_spec(PROJECT_ROOT / "configs" / "labels.yaml")

    def test_frozen_label_mapping(self) -> None:
        self.assertEqual(
            dict(self.spec.class_names),
            {
                0: "Carried",
                1: "Sedentary",
                2: "Postural_Nonlocomotion",
                3: "Non_Walking_Movement",
                4: "Walk_Run",
            },
        )
        self.assertEqual(self.spec.fine_labels[10].name, "pushed on toy")
        self.assertEqual(self.spec.fine_labels[10].class_id, 0)
        self.assertEqual(self.spec.fine_labels[6].name, "jumping")
        self.assertEqual(self.spec.fine_labels[6].class_id, 3)
        self.assertEqual(self.spec.fine_labels[7].class_id, 2)
        self.assertEqual(self.spec.fine_labels[21].class_id, 2)
        self.assertEqual(self.spec.fine_labels[13].class_id, 4)
        self.assertEqual(self.spec.fine_labels[23].class_id, 4)
        self.assertTrue(self.spec.fine_labels[4].excluded)

    def test_transient_mapping(self) -> None:
        self.assertEqual(self.spec.transient_fine_ids, {9, 14, 15, 17, 18, 20})


if __name__ == "__main__":
    unittest.main()

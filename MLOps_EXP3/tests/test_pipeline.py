import unittest
import json
import pickle
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "decision_tree.pkl"
REPORT_PATH = BASE_DIR / "reports" / "metrics.json"


class TestMLPipeline(unittest.TestCase):

    def test_model_exists(self):
        self.assertTrue(MODEL_PATH.exists())

    def test_model_loads(self):
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)

        self.assertIsNotNone(model)

    def test_metrics_report_exists(self):
        self.assertTrue(REPORT_PATH.exists())

    def test_accuracy_is_valid(self):
        with open(REPORT_PATH, "r") as file:
            report = json.load(file)

        accuracy = report["accuracy"]

        self.assertGreaterEqual(accuracy, 0)
        self.assertLessEqual(accuracy, 1)

    def test_class_metrics_exist(self):
        with open(REPORT_PATH, "r") as file:
            report = json.load(file)

        self.assertEqual(
            set(report["class_metrics"].keys()),
            {"0", "1", "2"}
        )


if __name__ == "__main__":
    unittest.main()
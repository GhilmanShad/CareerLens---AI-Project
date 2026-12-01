"""Regression tests for the saved V6 evaluation dashboard."""
import importlib.util
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("streamlit") is not None, "Streamlit is not installed")
class ModelEvaluationTests(unittest.TestCase):
    def test_saved_reports_are_consistent(self):
        from modules.model_evaluation import load_evaluation_reports

        test, validation = load_evaluation_reports()
        matrix = test["confusion_matrix"]
        classes = test["classes"]
        self.assertEqual(len(classes), 6)
        self.assertEqual(len(matrix), len(classes))
        self.assertTrue(all(len(row) == len(classes) for row in matrix))
        self.assertEqual(sum(map(sum, matrix)), test["test_records"])
        correct = sum(row[i] for i, row in enumerate(matrix))
        self.assertAlmostEqual(correct / test["test_records"], test["metrics"]["accuracy"])
        for label, row in zip(classes, matrix):
            self.assertEqual(sum(row), test["classification_report"][label]["support"])
        self.assertEqual(f'{validation["accuracy"]:.2%}', "83.54%")

    def test_evaluation_without_loading_dataset(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.key == "nav_Model Evaluation").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Test accuracy"], "83.11%")
        self.assertEqual(metrics["Test records"], "18,972")
        self.assertEqual(len(app.dataframe), 2)
        self.assertEqual(app.dataframe[0].value.shape, (6, 3))
        self.assertEqual(app.dataframe[1].value.shape, (6, 5))

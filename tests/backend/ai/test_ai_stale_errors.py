"""Focused tests for the structured stale-prediction error contract."""

import unittest

from gui.web.backend.api.ai import _stale_prediction_error


class StalePredictionErrorTests(unittest.TestCase):
    def test_stale_before_inference_uses_stable_code(self):
        error = _stale_prediction_error("Prediction request is stale; reload the active model.")
        self.assertEqual(error.status_code, 409)
        self.assertEqual(error.detail["code"], "AI_PREDICTION_STALE")

    def test_stale_after_inference_uses_same_code_with_different_message(self):
        error = _stale_prediction_error("Prediction result is stale; discard and retry.")
        self.assertEqual(error.status_code, 409)
        self.assertEqual(error.detail["code"], "AI_PREDICTION_STALE")
        self.assertIn("result", error.detail["message"])


if __name__ == "__main__":
    unittest.main()

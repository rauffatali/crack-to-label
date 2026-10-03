from __future__ import annotations

import os
import unittest
from pathlib import Path

SAMPLE_IMAGE = Path("assets/sample_dataset/images/1.jpg")

WEIGHT_ENVVARS = {
    "SAM": "SAM1_CUSTOM_WEIGHTS",
    "SAM 2.1": "SAM2_CUSTOM_WEIGHTS",
    "SAM 3": "SAM3_CUSTOM_WEIGHTS",
}


def _weights_source_for_model(model_name: str) -> tuple[str, str]:
    env_var = WEIGHT_ENVVARS.get(model_name, "")
    if env_var:
        path = os.getenv(env_var, "").strip()
        if path:
            return "custom", path
    return "pretrained", ""


@unittest.skipUnless(
    os.environ.get("CRACK_TO_LABEL_RUN_MODEL_TESTS") == "1",
    "Set CRACK_TO_LABEL_RUN_MODEL_TESTS=1 to opt in to pretrained SAM inference tests.",
)
class SAMRunnerPretrainedTests(unittest.TestCase):
    """Opt-in end-to-end SAM inference checks using local or pretrained weights."""

    def _assert_runner_predicts(self, model_name: str) -> None:
        from PIL import Image

        from core.models.config import find_model_descriptor
        from core.models.registry import create_model_runner

        if not SAMPLE_IMAGE.exists():
            self.skipTest(f"Sample image {SAMPLE_IMAGE} is missing.")

        descriptor = find_model_descriptor("Instance Segmentation", model_name)
        if descriptor is None:
            self.skipTest(f"No descriptor registered for {model_name}.")

        weights_source, custom_path = _weights_source_for_model(model_name)
        if weights_source == "custom" and not Path(custom_path).exists():
            self.skipTest(f"{model_name} custom weights path '{custom_path}' does not exist.")

        runner = create_model_runner(descriptor)
        self.assertIsNotNone(runner, f"Runner for {model_name} could not be created.")

        runner.load_weights(weights_source, custom_path)
        with Image.open(SAMPLE_IMAGE) as source:
            prediction = runner.predict(source.convert("RGB"))

        self.assertIsNotNone(prediction.boxes)
        self.assertIsNotNone(prediction.labels)
        self.assertIsInstance(prediction.boxes, list)

    def test_sam_runner_predicts(self) -> None:
        """Run each pretrained-capable SAM runner when explicitly enabled."""
        for model_name in ("SAM", "SAM 2.1", "SAM 3"):
            with self.subTest(model=model_name):
                self._assert_runner_predicts(model_name)

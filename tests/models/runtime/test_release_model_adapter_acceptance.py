from __future__ import annotations

import unittest
from unittest.mock import patch

from core.models.config import (
    AI_MODEL_LIBRARY,
    AIModelDescriptor,
    find_model_descriptor,
)
from core.models.registry import create_model_runner
from gui.ctk.annotation_window import SegmentationAnnotator
from models.hf.base import HuggingFaceModelRunner


class _DisposableRunner:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.dispose_calls = 0
        self.load_calls = 0
        self.ensure_calls = 0

    def load_weights(self, _source, _path):
        self.load_calls += 1
        if self.fail:
            raise RuntimeError("synthetic load failure")

    def ensure_model_device(self):
        self.ensure_calls += 1

    def dispose(self):
        self.dispose_calls += 1


class _ConcreteHFRunner(HuggingFaceModelRunner):
    def load_weights(self, weights_source: str, custom_path: str):
        raise NotImplementedError

    def predict(self, image):
        raise NotImplementedError


def _window_with_runner(runner: _DisposableRunner) -> SegmentationAnnotator:
    window = object.__new__(SegmentationAnnotator)
    window.ai_config = {
        "category": "Instance Segmentation",
        "model": "Mask R-CNN (Torchvision)",
        "weights": "pretrained",
        "custom_weights_path": "",
        "size": "R50-FPN",
        "model_params": {},
    }
    window._ai_runner = runner
    window._ai_runner_cache_key = ("previous",)
    window._ai_runner_ready = True
    window._ai_runner_config = {"model": "previous"}
    return window


class ReleaseModelAdapterAcceptanceTests(unittest.TestCase):
    def test_active_catalog_has_34_descriptors_and_every_descriptor_maps_to_a_runner(self):
        descriptors = [
            descriptor
            for models in AI_MODEL_LIBRARY.values()
            for descriptor in models
        ]

        self.assertEqual(len(descriptors), 34)
        self.assertTrue(
            all(
                create_model_runner(descriptor, device="cpu") is not None
                for descriptor in descriptors
            )
        )

    def test_hugging_face_dispose_clears_adapter_owned_references_idempotently(self):
        descriptor = AIModelDescriptor(
            name="Synthetic HF",
            provider="test",
            description="Synthetic lifecycle fixture.",
            supported_devices=("cpu",),
        )
        runner = _ConcreteHFRunner(descriptor, device="cpu")
        runner._model = object()
        runner._processor = object()
        runner._checkpoint_id = "repository/model"
        runner.hf_token = "secret-token"

        runner.dispose()
        runner.dispose()

        self.assertIsNone(runner._model)
        self.assertIsNone(runner._processor)
        self.assertEqual(runner._checkpoint_id, "")
        self.assertIsNone(runner.hf_token)

    def test_ctk_successful_replacement_publishes_new_runner_then_disposes_previous(self):
        previous = _DisposableRunner()
        replacement = _DisposableRunner()
        window = _window_with_runner(previous)

        with patch(
            "gui.ctk.annotation_window.create_model_runner",
            return_value=replacement,
        ):
            result = window._ensure_ai_runner()

        self.assertIs(result, replacement)
        self.assertIs(window._ai_runner, replacement)
        self.assertTrue(window._ai_runner_ready)
        self.assertEqual(previous.dispose_calls, 1)
        self.assertEqual(replacement.dispose_calls, 0)

    def test_ctk_failed_replacement_disposes_candidate_and_preserves_previous_runner(self):
        previous = _DisposableRunner()
        replacement = _DisposableRunner(fail=True)
        window = _window_with_runner(previous)
        previous_config = dict(window._ai_runner_config)

        with patch(
            "gui.ctk.annotation_window.create_model_runner",
            return_value=replacement,
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic load failure"):
                window._ensure_ai_runner()

        self.assertIs(window._ai_runner, previous)
        self.assertTrue(window._ai_runner_ready)
        self.assertEqual(window._ai_runner_config, previous_config)
        self.assertEqual(previous.dispose_calls, 0)
        self.assertEqual(replacement.dispose_calls, 1)

    def test_ctk_reset_disposes_current_runner_once_and_clears_cached_state(self):
        runner = _DisposableRunner()
        window = _window_with_runner(runner)

        window._reset_ai_runner_cache()
        window._reset_ai_runner_cache()

        self.assertEqual(runner.dispose_calls, 1)
        self.assertIsNone(window._ai_runner)
        self.assertIsNone(window._ai_runner_cache_key)
        self.assertFalse(window._ai_runner_ready)
        self.assertIsNone(window._ai_runner_config)

    def test_control_descriptor_uses_torchvision_runner_without_loading_weights(self):
        descriptor = find_model_descriptor(
            "Instance Segmentation", "Mask R-CNN (Torchvision)"
        )
        runner = create_model_runner(descriptor, device="cpu")

        self.assertEqual(type(runner).__name__, "TorchvisionRCNNRunner")


if __name__ == "__main__":
    unittest.main()

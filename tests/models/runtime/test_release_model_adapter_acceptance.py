from __future__ import annotations

import unittest

from core.models.config import (
    AI_MODEL_LIBRARY,
    AIModelDescriptor,
    find_model_descriptor,
)
from core.models.registry import create_model_runner
from models.hf.base import HuggingFaceModelRunner


class _ConcreteHFRunner(HuggingFaceModelRunner):
    def load_weights(self, weights_source: str, custom_path: str):
        raise NotImplementedError

    def predict(self, image):
        raise NotImplementedError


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

    def test_control_descriptor_uses_torchvision_runner_without_loading_weights(self):
        descriptor = find_model_descriptor(
            "Instance Segmentation", "Mask R-CNN (Torchvision)"
        )
        runner = create_model_runner(descriptor, device="cpu")

        self.assertEqual(type(runner).__name__, "TorchvisionRCNNRunner")


if __name__ == "__main__":
    unittest.main()

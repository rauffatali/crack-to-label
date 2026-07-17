from __future__ import annotations

from PIL import Image

from models.base import ModelPrediction
from .base import HuggingFaceModelRunner


class HFSegmentAnythingRunner(HuggingFaceModelRunner):
    """Placeholder for Transformers-backed SAM, SAM2, SAM3, and SAM-HQ."""

    task_name = "sam"

    def load_weights(self, weights_source: str, custom_path: str):
        self._checkpoint_id = self._checkpoint_for_source(weights_source, custom_path)
        raise NotImplementedError(
            "Hugging Face SAM support is scaffolded but not wired yet. "
            "Prompt handling needs family-specific implementation."
        )

    def predict(self, image: Image.Image) -> ModelPrediction:
        raise NotImplementedError("Hugging Face SAM prediction is not implemented yet.")


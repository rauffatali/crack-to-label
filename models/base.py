from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional

from PIL import Image
import numpy as np
import torch

from core.models.config import AIModelDescriptor


@dataclass
class ModelPrediction:
    """Container for results returned by model runners."""

    boxes: List[List[int]]
    labels: List[str]
    scores: Optional[List[float]] = None
    mask: Optional[np.ndarray] = None


class BaseModelRunner(ABC):
    """Base interface for AI model runners."""

    def __init__(self, descriptor: AIModelDescriptor, device: Optional[str] = None):
        self.descriptor = descriptor
        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(target_device)
        self._model = None
    
    def ensure_model_device(self) -> bool:
        """Try to move model to self.device; fall back to CPU if needed."""
        model = getattr(self, "_model", None)
        if model is None:
            return False

        old_device = self.device
        to_fn = getattr(model, "to", None)

        if callable(to_fn):
            try:
                moved = to_fn(self.device)
                if moved is not None:
                    self._model = moved
                return self.device != old_device
            except Exception:
                pass

        # If move fails, align to model's current device
        current_device = None
        try:
            current_device = next(model.parameters()).device
        except Exception:
            current_device = None

        if current_device is not None:
            self.device = current_device
            return self.device != old_device

        # Last resort: CPU
        self.device = torch.device("cpu")
        if callable(to_fn):
            try:
                moved = to_fn(self.device)
                if moved is not None:
                    self._model = moved
            except Exception:
                pass

        return self.device != old_device

    @abstractmethod
    def load_weights(self, weights_source: str, custom_path: str):
        """Load the requested checkpoint."""
        ...

    @abstractmethod
    def predict(self, image: Image.Image) -> ModelPrediction:
        """Run inference on the provided image."""
        ...

    def prompt_predict(self, image: Image.Image, prompt: Any) -> ModelPrediction:
        """Run inference using prompt data (if supported)."""
        raise NotImplementedError("Prompt-based inference is not available for this runner.")


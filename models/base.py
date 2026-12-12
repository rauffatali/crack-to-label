from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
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


def _mps_is_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_built() and backend.is_available())


def _device_available(device_type: str) -> bool:
    if device_type == "cuda":
        return torch.cuda.is_available()
    if device_type == "mps":
        return _mps_is_available()
    if device_type == "cpu":
        return True
    return False


def resolve_runtime_device(
    descriptor: AIModelDescriptor,
    requested: str | torch.device | None = None,
) -> torch.device:
    """Pick the best runtime device supported by the model and host."""
    supported = tuple(
        dict.fromkeys(
            str(device_type).strip().lower()
            for device_type in (descriptor.supported_devices or ())
            if str(device_type).strip()
        )
    ) or ("cuda", "mps", "cpu")
    priority = ["cuda", "mps", "cpu"]

    candidates: list[str] = []
    if requested is not None:
        requested_type = torch.device(requested).type
        candidates.append(requested_type)
        for kind in priority:
            if kind not in candidates:
                candidates.append(kind)
    else:
        candidates = priority

    for kind in candidates:
        if kind in supported and _device_available(kind):
            if kind == "mps":
                # Some otherwise supported PyTorch/model operations still lack
                # native MPS kernels. Let them fall back to CPU instead of
                # failing the entire inference request.
                os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            return torch.device(kind)

    raise RuntimeError(
        f"Model '{descriptor.name}' is not supported on this platform. "
        f"Supported devices: {', '.join(supported)}."
    )


class BaseModelRunner(ABC):
    """Base interface for AI model runners."""

    def __init__(
        self,
        descriptor: AIModelDescriptor,
        device: str | torch.device | None = None,
    ):
        self.descriptor = descriptor
        self.device = resolve_runtime_device(descriptor, device)
        self.strict_device = False
        self._model = None
    
    def ensure_model_device(self) -> bool:
        """Place the model, preserving legacy CPU fallback for automatic callers."""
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
                if self.strict_device:
                    raise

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

    def dispose(self) -> None:
        """Release model-owned references when this runner is retired.

        Framework allocators may retain reusable CPU/GPU arenas after the live
        tensors are released.  Disposal deliberately clears references only;
        it does not force garbage collection or empty a global device cache.
        """
        self._model = None


def dispose_model_runner(runner: Any, *, logger: Any = None) -> None:
    """Invoke the first cleanup hook exposed by a retired runner."""
    if runner is None:
        return
    for name in ("close", "shutdown", "unload", "dispose"):
        hook = getattr(runner, name, None)
        if callable(hook):
            try:
                hook()
            except Exception:
                if logger is not None:
                    logger.exception("AI runner cleanup hook '%s' failed", name)
            return

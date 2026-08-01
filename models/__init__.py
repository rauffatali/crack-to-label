"""Inference and training model integrations.

The public inference exports remain available from :mod:`models`, but they are
loaded lazily so importing a training-planning subpackage does not initialize
torch, Ultralytics, or any inference backend.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "BaseModelRunner",
    "ModelPrediction",
    "SegmentAnythingModelRunner",
    "YOLOModelRunner",
    "TorchvisionRCNNRunner",
    "Detectron2RCNNRunner",
    "RFDETRModelRunner",
    "HuggingFaceModelRunner",
    "HFDETRModelRunner",
    "HFObjectDetectionModelRunner",
    "HFSegmentAnythingRunner",
    "HFSegmentationModelRunner",
]

_EXPORT_MODULES = {
    "BaseModelRunner": ".base",
    "ModelPrediction": ".base",
    "SegmentAnythingModelRunner": ".sam",
    "YOLOModelRunner": ".yolo",
    "TorchvisionRCNNRunner": ".torchvision",
    "Detectron2RCNNRunner": ".detectron2",
    "RFDETRModelRunner": ".detr",
    "HuggingFaceModelRunner": ".hf",
    "HFDETRModelRunner": ".hf",
    "HFObjectDetectionModelRunner": ".hf",
    "HFSegmentAnythingRunner": ".hf",
    "HFSegmentationModelRunner": ".hf",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

from __future__ import annotations

from typing import Optional, Type

from core.models.config import AIModelDescriptor
from models import (
    BaseModelRunner,
    SegmentAnythingModelRunner,
    YOLOModelRunner,
    TorchvisionRCNNRunner,
    Detectron2RCNNRunner,
    RFDETRModelRunner
)

_RUNNER_MAP: dict[str, Type[BaseModelRunner]] = {
    "SAM": SegmentAnythingModelRunner,
    "SAM 2.1": SegmentAnythingModelRunner,
    "SAM 3": SegmentAnythingModelRunner,
    "YOLO26": YOLOModelRunner,
    "YOLO11": YOLOModelRunner,
    "YOLOv8": YOLOModelRunner,
    "YOLO26 Segmentation": YOLOModelRunner,
    "YOLO26-E Segmentation": YOLOModelRunner,
    "YOLO11 Segmentation": YOLOModelRunner,
    "YOLOv8 Segmentation": YOLOModelRunner,
    "Faster R-CNN (Torchvision)": TorchvisionRCNNRunner,
    "Mask R-CNN (Torchvision)": TorchvisionRCNNRunner,
    "Faster R-CNN (Detectron2)": Detectron2RCNNRunner,
    "Mask R-CNN (Detectron2)": Detectron2RCNNRunner,
    "RF-DETR": RFDETRModelRunner,
    "RF-DETR Segmentation": RFDETRModelRunner,
}


def create_model_runner(
    descriptor: AIModelDescriptor,
    *,
    device: str | None = None,
    model_params: dict | None = None,
) -> Optional[BaseModelRunner]:
    """Return a runner that knows how to load and run the requested descriptor."""

    runner_cls = _RUNNER_MAP.get(descriptor.name)
    if runner_cls is None:
        name_lower = descriptor.name.lower()
        provider_lower = descriptor.provider.lower() if descriptor.provider else ""
        if "yolo" in name_lower:
            runner_cls = YOLOModelRunner
        elif "sam" in name_lower:
            runner_cls = SegmentAnythingModelRunner
        elif "rcnn" in name_lower or "r-cnn" in name_lower:
            if "detectron" in provider_lower:
                runner_cls = Detectron2RCNNRunner
            elif "torchvision" in provider_lower:
                runner_cls = TorchvisionRCNNRunner
            else:
                runner_cls = TorchvisionRCNNRunner
        else:
            return None

    try:
        runner = runner_cls(
            descriptor,
            device=device,
            model_params=model_params,
        )
    except TypeError:
        runner = runner_cls(descriptor, device=device)

    if model_params is not None:
        runner.model_params = model_params
    return runner



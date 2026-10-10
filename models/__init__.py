"""Model exports resolved when their runtime implementations are requested."""

from importlib import import_module as _import_module


_EXPORTS = {
    "BaseModelRunner": ("models.base", "BaseModelRunner"),
    "ModelPrediction": ("models.base", "ModelPrediction"),
    "SegmentAnythingModelRunner": ("models.sam", "SegmentAnythingModelRunner"),
    "YOLOModelRunner": ("models.yolo", "YOLOModelRunner"),
    "TorchvisionRCNNRunner": ("models.torchvision", "TorchvisionRCNNRunner"),
    "Detectron2RCNNRunner": ("models.detectron2", "Detectron2RCNNRunner"),
    "RFDETRModelRunner": ("models.detr", "RFDETRModelRunner"),
    "HuggingFaceModelRunner": ("models.hf.base", "HuggingFaceModelRunner"),
    "HFDETRModelRunner": ("models.hf.detr", "HFDETRModelRunner"),
    "HFObjectDetectionModelRunner": ("models.hf.object_detection", "HFObjectDetectionModelRunner"),
    "HFSegmentAnythingRunner": ("models.hf.sam", "HFSegmentAnythingRunner"),
    "HFSegmentationModelRunner": ("models.hf.segmentation", "HFSegmentationModelRunner"),
}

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


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(_import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

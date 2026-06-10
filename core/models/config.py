"""
Shared configuration data for AI model selection dialogs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class AIModelDescriptor:
    """Describes a single AI model option."""

    name: str
    provider: str
    description: str
    source: Optional[str] = None
    default_weights: str = "pretrained"
    available_sizes: Tuple[str, ...] = field(default_factory=lambda: ("default",))
    default_size: str = "default"
    size_labels: Dict[str, str] = field(default_factory=dict)
    supported_devices: Tuple[str, ...] = field(
        default_factory=lambda: ("cuda", "mps", "cpu")
    )


AI_MODEL_LIBRARY: Dict[str, List[AIModelDescriptor]] = {
    "Semantic Segmentation": [
        # Placeholder for future models.
    ],
    "Instance Segmentation": [
        AIModelDescriptor(
            name="SAM",
            provider="Meta",
            description="Segment Anything: Promptable mask generator that can work with bounding boxes, points, and sketches.",
            source="https://segment-anything.com",
            available_sizes=("vit_b", "vit_l", "vit_h"),
            default_size="vit_b",
            size_labels={
                "vit_b": "ViT Base",
                "vit_l": "ViT Large",
                "vit_h": "ViT Huge",
            },
        ),
        AIModelDescriptor(
            name="SAM 2.1",
            provider="Meta",
            description="Segment Anything 2.1: Promptable mask generator that can work with bounding boxes, points, and sketches.",
            source="https://segment-anything.com",
            available_sizes=("hiera_t", "hiera_s", "hiera_bplus", "hiera_l"),
            default_size="hiera_t",
            size_labels={
                "hiera_t": "Hiera Tiny",
                "hiera_s": "Hiera Small",
                "hiera_bplus": "Hiera Base+",
                "hiera_l": "Hiera Large",
            },
        ),
        AIModelDescriptor(
            name="SAM 3",
            provider="Meta",
            description=(
                "Segment Anything 3: Grounded promptable segmenter driven by "
                "text, box, or point prompts (including negative boxes / "
                "negative points). Does not support automatic mask generation "
                "or mask-based refinement prompts. On macOS, runs through the "
                "sam3-mac shim on CPU because its empty prompt tensors are not "
                "reliably supported by PyTorch MPS."
            ),
            source="https://segment-anything.com",
            supported_devices=("cuda", "cpu"),
            available_sizes=("default", "3.1"),
            default_size="default",
            size_labels={
                "default": "base",
                "3.1": "3.1 multiplex",
            },
        ),
        AIModelDescriptor(
            name="Mask R-CNN (Torchvision)",
            provider="Torchvision",
            description="Torchvision Mask R-CNN pretrained on COCO.",
            supported_devices=("cuda", "cpu"),
            available_sizes=("R50-FPN", "R50-FPN-V2"),
            default_size="R50-FPN",
            size_labels={
                "R50-FPN": "ResNet50 with FPN",
                "R50-FPN-V2": "ResNet50 with FPN v2",
            },
        ),
        # AIModelDescriptor(
        #     name="Mask R-CNN (Detectron2)",
        #     provider="Detectron2",
        #     description="Detectron2 Mask R-CNN pretrained on COCO.",
        #     supported_devices=("cuda", "cpu"),
        #     available_sizes=("R50-FPN", "R101-FPN"),
        #     default_size="R50-FPN",
        #     size_labels={
        #         "R50-FPN": "ResNet50 with FPN",
        #         "R101-FPN": "ResNet101 with FPN",
        #     },
        # ),
        AIModelDescriptor(
            name="YOLO26-E Segmentation",
            provider="Ultralytics",
            description=(
                "YOLO26-E open-vocabulary instance segmentation with text and visual "
                "prompts (box-guided), plus prompt-free checkpoint variants."
            ),
            source="https://docs.ultralytics.com/models/yolo26/",
            available_sizes=("n", "s", "m", "l", "x", "n-pf", "s-pf", "m-pf", "l-pf", "x-pf"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
                "n-pf": "nano (prompt-free)",
                "s-pf": "small (prompt-free)",
                "m-pf": "medium (prompt-free)",
                "l-pf": "large (prompt-free)",
                "x-pf": "extra large (prompt-free)",
            },
        ),
        AIModelDescriptor(
            name="YOLO26 Segmentation",
            provider="Ultralytics",
            description="YOLO26 segment branch that predicts masks together with bounding boxes.",
            source="https://docs.ultralytics.com/models/yolo26/",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="YOLOv8 Segmentation",
            provider="Ultralytics",
            description="YOLOv8 segment branch that predicts masks together with bounding boxes.",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="YOLO11 Segmentation",
            provider="Ultralytics",
            description="YOLO11 segment branch that predicts masks together with bounding boxes.",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="RF-DETR Segmentation",
            provider="Roboflow",
            description="RF-DETR segmentation models (beta) with mask outputs.",
            source="https://github.com/roboflow/rf-detr",
            available_sizes=("n", "s", "m", "l", "xl", "2xl"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "xl": "xlarge (PML)",
                "2xl": "2xlarge (PML)",
            },
        ),
    ],
    "Object Detection": [
        AIModelDescriptor(
            name="YOLO26",
            provider="Ultralytics",
            description="Latest YOLO series model with end-to-end, NMS-free detection.",
            source="https://docs.ultralytics.com/models/yolo26/",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="YOLO11",
            provider="Ultralytics",
            description="Latest YOLO series model with improved anchor-free detection and faster inference.",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="YOLOv8",
            provider="Ultralytics",
            description="YOLOv8 detection model optimized for real-time inference.",
            available_sizes=("n", "s", "m", "l", "x"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "x": "extra large",
            },
        ),
        AIModelDescriptor(
            name="Faster R-CNN (Torchvision)",
            provider="Torchvision",
            description="Torchvision Faster R-CNN pretrained on COCO.",
            supported_devices=("cuda", "cpu"),
            available_sizes=("R50-FPN", "R50-FPN-V2"),
            default_size="R50-FPN",
            size_labels={
                "R50-FPN": "ResNet50 with FPN",
                "R50-FPN-V2": "ResNet50 with FPN v2",
            },
        ),
        # AIModelDescriptor(
        #     name="Faster R-CNN (Detectron2)",
        #     provider="Detectron2",
        #     description="Detectron2 Faster R-CNN pretrained on COCO.",
        #     supported_devices=("cuda", "cpu"),
        #     available_sizes=("R50-FPN", "R101-FPN"),
        #     default_size="R50-FPN",
        #     size_labels={
        #         "R50-FPN": "ResNet50 with FPN",
        #         "R101-FPN": "ResNet101 with FPN",
        #     },
        # ),
        AIModelDescriptor(
            name="RF-DETR",
            provider="Roboflow",
            description="RF-DETR foundation model for object detection.",
            source="https://github.com/roboflow/rf-detr",
            available_sizes=("n", "s", "m", "l", "xl", "2xl"),
            default_size="n",
            size_labels={
                "n": "nano",
                "s": "small",
                "m": "medium",
                "l": "large",
                "xl": "xlarge (PML)",
                "2xl": "2xlarge (PML)",
            },
        ),
    ],
}


def get_category_names() -> List[str]:
    """Return the ordered list of AI model categories."""
    return list(AI_MODEL_LIBRARY.keys())


def get_models_for_category(category: str) -> List[AIModelDescriptor]:
    """Return the AI models available for a given category."""
    return AI_MODEL_LIBRARY.get(category, [])


def find_model_descriptor(category: str, model_name: str) -> Optional[AIModelDescriptor]:
    """Look up the descriptor for a given category/model pair."""
    for descriptor in get_models_for_category(category):
        if descriptor.name == model_name:
            return descriptor
    return None


def is_category_available(category: str) -> bool:
    """Check whether the category has any configured models."""
    return bool(get_models_for_category(category))


def get_size_display(descriptor: Optional[AIModelDescriptor], size_code: str) -> str:
    """Return human-friendly size string (includes description if available)."""
    if not descriptor or not size_code:
        return size_code
    label = descriptor.size_labels.get(size_code, "")
    return f"{size_code} ({label})" if label else size_code


def format_ai_info(config: Dict[str, str]) -> str:
    """Render a user-friendly summary of the current AI selection."""
    task = config.get("category", "").strip()
    model = config.get("model", "").strip()
    provider = config.get("provider", "").strip()

    if not task or not model:
        return ""

    lines = [
        f"Task: {task}",
        f"Model: {model}",
    ]

    if provider:
        lines.append(f"Provider: {provider}")

    weights_label = "Custom" if config.get("weights") == "custom" else "Pretrained"
    lines.append(f"Weights: {weights_label}")
    size = config.get("size", "").strip()
    if size:
        descriptor = find_model_descriptor(task, model)
        size_display = get_size_display(descriptor, size)
        lines.append(f"Size: {size_display}")

    return "\n".join(lines)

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
    source_label: str = ""
    backend: str = "native"
    runner_key: str = ""
    default_weights: str = "pretrained"
    available_sizes: Tuple[str, ...] = field(default_factory=lambda: ("default",))
    default_size: str = "default"
    size_labels: Dict[str, str] = field(default_factory=dict)
    checkpoint_ids: Dict[str, str] = field(default_factory=dict)
    supported_devices: Tuple[str, ...] = field(
        default_factory=lambda: ("cuda", "mps", "cpu")
    )
    # Hugging Face repository metadata
    gated: bool = False
    auth_provider: Optional[str] = None
    repository_id: Optional[str] = None
    repository_revision: Optional[str] = None
    repository_filename: Optional[str] = None
    repository_access_url: Optional[str] = None
    repository_ids: Dict[str, str] = field(default_factory=dict)
    repository_filenames: Dict[str, str] = field(default_factory=dict)


MODEL_BACKEND_FILTER_LABELS: Dict[str, str] = {
    "all": "All",
    "native": "Source",
    "hf": "Hugging Face",
    "ultralytics": "Ultralytics",
    "torchvision": "Torchvision",
    "roboflow": "Roboflow",
}

MODEL_TASK_BY_CATEGORY: Dict[str, str] = {
    "Semantic Segmentation": "semantic_segmentation",
    "Instance Segmentation": "instance_segmentation",
    "Object Detection": "object_detection",
}

AI_MODEL_LIBRARY: Dict[str, List[AIModelDescriptor]] = {
    "Semantic Segmentation": [
        AIModelDescriptor(
            name="SegFormer (Transformers)",
            provider="NVIDIA",
            backend="hf",
            runner_key="segmentation",
            description=(
                "SegFormer semantic segmentation checkpoints loaded through "
                "Hugging Face Transformers. Uses ADE20K labels by default."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/segformer",
            source_label="Hugging Face | SegFormer",
            available_sizes=("b0-ade", "b1-ade", "b2-ade", "b3-ade", "b4-ade", "b5-ade"),
            default_size="b0-ade",
            size_labels={
                "b0-ade": "B0 ADE20K 512",
                "b1-ade": "B1 ADE20K 512",
                "b2-ade": "B2 ADE20K 512",
                "b3-ade": "B3 ADE20K 512",
                "b4-ade": "B4 ADE20K 512",
                "b5-ade": "B5 ADE20K 640",
            },
            checkpoint_ids={
                "b0-ade": "nvidia/segformer-b0-finetuned-ade-512-512",
                "b1-ade": "nvidia/segformer-b1-finetuned-ade-512-512",
                "b2-ade": "nvidia/segformer-b2-finetuned-ade-512-512",
                "b3-ade": "nvidia/segformer-b3-finetuned-ade-512-512",
                "b4-ade": "nvidia/segformer-b4-finetuned-ade-512-512",
                "b5-ade": "nvidia/segformer-b5-finetuned-ade-640-640",
            },
        ),
        AIModelDescriptor(
            name="Mask2Former (Transformers)",
            provider="Meta",
            backend="hf",
            runner_key="segmentation",
            description=(
                "Mask2Former semantic segmentation checkpoints loaded through "
                "Hugging Face Transformers. Uses ADE20K labels by default."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/mask2former",
            source_label="Hugging Face | Mask2Former",
            available_sizes=("tiny-ade", "small-ade", "base-ade", "large-ade"),
            default_size="small-ade",
            size_labels={
                "tiny-ade": "Swin Tiny ADE20K",
                "small-ade": "Swin Small ADE20K",
                "base-ade": "Swin Base ADE20K",
                "large-ade": "Swin Large ADE20K",
            },
            checkpoint_ids={
                "tiny-ade": "facebook/mask2former-swin-tiny-ade-semantic",
                "small-ade": "facebook/mask2former-swin-small-ade-semantic",
                "base-ade": "facebook/mask2former-swin-base-ade-semantic",
                "large-ade": "facebook/mask2former-swin-large-ade-semantic",
            },
        ),
        AIModelDescriptor(
            name="OneFormer (Transformers)",
            provider="SHI Labs",
            backend="hf",
            runner_key="segmentation",
            description=(
                "OneFormer semantic segmentation checkpoints loaded through "
                "Hugging Face Transformers. The runner supplies the semantic task token."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/oneformer",
            source_label="Hugging Face | OneFormer",
            available_sizes=("tiny-ade", "large-ade"),
            default_size="tiny-ade",
            size_labels={
                "tiny-ade": "Swin Tiny ADE20K",
                "large-ade": "Swin Large ADE20K",
            },
            checkpoint_ids={
                "tiny-ade": "shi-labs/oneformer_ade20k_swin_tiny",
                "large-ade": "shi-labs/oneformer_ade20k_swin_large",
            },
        ),
        AIModelDescriptor(
            name="CLIPSeg (Transformers)",
            provider="CIDAS",
            backend="hf",
            runner_key="segmentation",
            description=(
                "CLIPSeg text-prompted image segmentation loaded through "
                "Hugging Face Transformers. Enter one or more comma-separated "
                "text prompts before prediction."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/clipseg",
            source_label="Hugging Face | CLIPSeg",
            available_sizes=("rd64-refined", "rd64"),
            default_size="rd64-refined",
            size_labels={
                "rd64-refined": "CIDAS/clipseg-rd64-refined",
                "rd64": "CIDAS/clipseg-rd64",
            },
            checkpoint_ids={
                "rd64-refined": "CIDAS/clipseg-rd64-refined",
                "rd64": "CIDAS/clipseg-rd64",
            },
        ),
    ],
    "Instance Segmentation": [
        AIModelDescriptor(
            name="SAM",
            provider="Meta",
            description="Segment Anything: Promptable mask generator that can work with bounding boxes, points, and sketches.",
            source="https://segment-anything.metademolab.com/",
            source_label="Meta | Segment Anything",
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
            source="https://ai.meta.com/research/sam2/",
            source_label="Meta | Segment Anything 2.1",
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
            source="https://ai.meta.com/research/sam3/",
            source_label="Meta | Segment Anything 3",
            supported_devices=("cuda", "cpu"),
            available_sizes=("default", "3.1"),
            default_size="default",
            size_labels={
                "default": "base",
                "3.1": "3.1 multiplex",
            },
            gated=True,
            auth_provider="huggingface",
            repository_id="facebook/sam3",
            repository_revision="main",
            repository_filename="sam3.pt",
            repository_access_url="https://huggingface.co/facebook/sam3",
            repository_ids={"default": "facebook/sam3", "3.1": "facebook/sam3.1"},
            repository_filenames={"default": "sam3.pt", "3.1": "sam3.1_multiplex.pt"},
        ),
        AIModelDescriptor(
            name="Mask R-CNN (Torchvision)",
            provider="Torchvision",
            backend="torchvision",
            description="Torchvision Mask R-CNN pretrained on COCO.",
            source="https://docs.pytorch.org/vision/main/models/mask_rcnn.html",
            source_label="Torchvision | Mask R-CNN",
            supported_devices=("cuda", "cpu"),
            available_sizes=("R50-FPN", "R50-FPN-V2"),
            default_size="R50-FPN",
            size_labels={
                "R50-FPN": "ResNet50 with FPN",
                "R50-FPN-V2": "ResNet50 with FPN v2",
            },
        ),
        AIModelDescriptor(
            name="Mask2Former (Transformers)",
            provider="Meta",
            backend="hf",
            runner_key="segmentation",
            description=(
                "Mask2Former COCO instance segmentation checkpoints loaded "
                "through Hugging Face Transformers."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/mask2former",
            source_label="Hugging Face | Mask2Former",
            available_sizes=("tiny-coco", "small-coco", "base-coco", "large-coco"),
            default_size="small-coco",
            size_labels={
                "tiny-coco": "Swin Tiny COCO",
                "small-coco": "Swin Small COCO",
                "base-coco": "Swin Base COCO",
                "large-coco": "Swin Large COCO",
            },
            checkpoint_ids={
                "tiny-coco": "facebook/mask2former-swin-tiny-coco-instance",
                "small-coco": "facebook/mask2former-swin-small-coco-instance",
                "base-coco": "facebook/mask2former-swin-base-coco-instance",
                "large-coco": "facebook/mask2former-swin-large-coco-instance",
            },
        ),
        AIModelDescriptor(
            name="OneFormer (Transformers)",
            provider="SHI Labs",
            backend="hf",
            runner_key="segmentation",
            description=(
                "OneFormer instance segmentation checkpoints loaded through "
                "Hugging Face Transformers. The runner supplies the instance task token."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/oneformer",
            source_label="Hugging Face | OneFormer",
            available_sizes=("tiny-ade", "large-coco"),
            default_size="tiny-ade",
            size_labels={
                "tiny-ade": "Swin Tiny ADE20K",
                "large-coco": "Swin Large COCO",
            },
            checkpoint_ids={
                "tiny-ade": "shi-labs/oneformer_ade20k_swin_tiny",
                "large-coco": "shi-labs/oneformer_coco_swin_large",
            },
        ),
        AIModelDescriptor(
            name="SegGPT (Transformers)",
            provider="BAAI",
            backend="hf",
            runner_key="segmentation",
            description=(
                "SegGPT in-context segmentation loaded through Hugging Face "
                "Transformers. In this app it uses the current image plus a "
                "selected polygon mask as the prompt image/mask pair."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/seggpt",
            source_label="Hugging Face | SegGPT",
            supported_devices=("cuda", "cpu"),
            available_sizes=("vit-large",),
            default_size="vit-large",
            size_labels={
                "vit-large": "BAAI/seggpt-vit-large",
            },
            checkpoint_ids={
                "vit-large": "BAAI/seggpt-vit-large",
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
            backend="ultralytics",
            description=(
                "YOLO26-E open-vocabulary instance segmentation with text and visual "
                "prompts (box-guided), plus prompt-free checkpoint variants."
            ),
            source="https://docs.ultralytics.com/models/yoloe",
            source_label="Ultralytics | YOLO26-E",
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
            backend="ultralytics",
            description="YOLO26 segment branch that predicts masks together with bounding boxes.",
            source="https://docs.ultralytics.com/models/yolo26",
            source_label="Ultralytics | YOLO26",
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
            backend="ultralytics",
            description="YOLOv8 segment branch that predicts masks together with bounding boxes.",
            source="https://docs.ultralytics.com/models/yolov8",
            source_label="Ultralytics | YOLOv8",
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
            backend="ultralytics",
            description="YOLO11 segment branch that predicts masks together with bounding boxes.",
            source="https://docs.ultralytics.com/models/yolo11",
            source_label="Ultralytics | YOLO11",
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
            backend="roboflow",
            description="RF-DETR segmentation models (beta) with mask outputs.",
            source="https://rfdetr.roboflow.com/latest/",
            source_label="Roboflow | RF-DETR Segmentation",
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
        AIModelDescriptor(
            name="DETR Segmentation (Transformers)",
            provider="Meta",
            backend="hf",
            runner_key="detr",
            description=(
                "DETR panoptic/instance segmentation checkpoints loaded through "
                "Hugging Face Transformers."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/detr",
            source_label="Hugging Face | DETR Segmentation",
            available_sizes=("r50-panoptic", "r101-panoptic", "r50-dc5-panoptic"),
            default_size="r50-panoptic",
            size_labels={
                "r50-panoptic": "facebook/detr-resnet-50-panoptic",
                "r101-panoptic": "facebook/detr-resnet-101-panoptic",
                "r50-dc5-panoptic": "facebook/detr-resnet-50-dc5-panoptic",
            },
            checkpoint_ids={
                "r50-panoptic": "facebook/detr-resnet-50-panoptic",
                "r101-panoptic": "facebook/detr-resnet-101-panoptic",
                "r50-dc5-panoptic": "facebook/detr-resnet-50-dc5-panoptic",
            },
        ),
        AIModelDescriptor(
            name="RF-DETR Segmentation (Transformers)",
            provider="Roboflow",
            backend="hf",
            runner_key="detr",
            description=(
                "RF-DETR instance segmentation checkpoints loaded through "
                "Hugging Face Transformers."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/rf_detr",
            source_label="Hugging Face | RF-DETR Segmentation",
            available_sizes=("default", "nano", "small", "medium", "large", "xlarge", "xxlarge"),
            default_size="default",
            size_labels={
                "default": "Roboflow/rf-detr-segmentation",
                "nano": "Roboflow/rf-detr-seg-nano",
                "small": "Roboflow/rf-detr-seg-small",
                "medium": "Roboflow/rf-detr-seg-medium",
                "large": "Roboflow/rf-detr-seg-large",
                "xlarge": "Roboflow/rf-detr-seg-xlarge",
                "xxlarge": "Roboflow/rf-detr-seg-xxlarge",
            },
            checkpoint_ids={
                "default": "Roboflow/rf-detr-segmentation",
                "nano": "Roboflow/rf-detr-seg-nano",
                "small": "Roboflow/rf-detr-seg-small",
                "medium": "Roboflow/rf-detr-seg-medium",
                "large": "Roboflow/rf-detr-seg-large",
                "xlarge": "Roboflow/rf-detr-seg-xlarge",
                "xxlarge": "Roboflow/rf-detr-seg-xxlarge",
            },
        ),
    ],
    "Object Detection": [
        AIModelDescriptor(
            name="YOLO26",
            provider="Ultralytics",
            backend="ultralytics",
            description="Latest YOLO series model with end-to-end, NMS-free detection.",
            source="https://docs.ultralytics.com/models/yolo26",
            source_label="Ultralytics | YOLO26",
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
            backend="ultralytics",
            description="Latest YOLO series model with improved anchor-free detection and faster inference.",
            source="https://docs.ultralytics.com/models/yolo11",
            source_label="Ultralytics | YOLO11",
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
            backend="ultralytics",
            description="YOLOv8 detection model optimized for real-time inference.",
            source="https://docs.ultralytics.com/models/yolov8",
            source_label="Ultralytics | YOLOv8",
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
            name="YOLOS (Transformers)",
            provider="HUST Vision Lab",
            backend="hf",
            runner_key="object-detection",
            description=(
                "YOLOS object detector loaded through Hugging Face Transformers. "
                "Uses a Vision Transformer with object-detection heads and COCO labels."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/yolos",
            source_label="Hugging Face | YOLOS",
            available_sizes=("tiny", "small", "base"),
            default_size="tiny",
            size_labels={
                "tiny": "hustvl/yolos-tiny",
                "small": "hustvl/yolos-small",
                "base": "hustvl/yolos-base",
            },
            checkpoint_ids={
                "tiny": "hustvl/yolos-tiny",
                "small": "hustvl/yolos-small",
                "base": "hustvl/yolos-base",
            },
        ),
        AIModelDescriptor(
            name="D-FINE (Transformers)",
            provider="USTC Community",
            backend="hf",
            runner_key="object-detection",
            description=(
                "D-FINE real-time object detector loaded through Hugging Face "
                "Transformers. Uses fine-grained distribution refinement for "
                "strong localization accuracy."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/d_fine",
            source_label="Hugging Face | D-FINE",
            available_sizes=("nano", "small", "medium", "large", "xlarge"),
            default_size="nano",
            size_labels={
                "nano": "ustc-community/dfine-nano-coco",
                "small": "ustc-community/dfine-small-coco",
                "medium": "ustc-community/dfine-medium-coco",
                "large": "ustc-community/dfine-large-coco",
                "xlarge": "ustc-community/dfine-xlarge-coco",
            },
            checkpoint_ids={
                "nano": "ustc-community/dfine-nano-coco",
                "small": "ustc-community/dfine-small-coco",
                "medium": "ustc-community/dfine-medium-coco",
                "large": "ustc-community/dfine-large-coco",
                "xlarge": "ustc-community/dfine-xlarge-coco",
            },
        ),
        AIModelDescriptor(
            name="DEIMv2 (Transformers)",
            provider="Harshal Janjani",
            backend="hf",
            runner_key="object-detection",
            description=(
                "DEIMv2 real-time object detector loaded through Hugging Face "
                "Transformers. Uses improved matching for efficient DETR-style "
                "object detection."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/deimv2",
            source_label="Hugging Face | DEIMv2",
            available_sizes=("pico", "nano", "small"),
            default_size="nano",
            size_labels={
                "pico": "harshaljanjani/DEIMv2_HGNetv2_PICO_COCO_Transformers",
                "nano": "harshaljanjani/DEIMv2_HGNetv2_N_COCO_Transformers",
                "small": "harshaljanjani/DEIMv2_DINOv3_S_COCO_Transformers",
            },
            checkpoint_ids={
                "pico": "harshaljanjani/DEIMv2_HGNetv2_PICO_COCO_Transformers",
                "nano": "harshaljanjani/DEIMv2_HGNetv2_N_COCO_Transformers",
                "small": "harshaljanjani/DEIMv2_DINOv3_S_COCO_Transformers",
            },
        ),
        AIModelDescriptor(
            name="DETR (Transformers)",
            provider="Meta",
            backend="hf",
            runner_key="detr",
            description=(
                "Original DETR object detector loaded through Hugging Face Transformers. "
                "Uses end-to-end transformer object queries and COCO labels."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/detr",
            source_label="Hugging Face | DETR",
            available_sizes=("r50", "r101", "r50-dc5", "r101-dc5"),
            default_size="r50",
            size_labels={
                "r50": "facebook/detr-resnet-50",
                "r101": "facebook/detr-resnet-101",
                "r50-dc5": "facebook/detr-resnet-50-dc5",
                "r101-dc5": "facebook/detr-resnet-101-dc5",
            },
            checkpoint_ids={
                "r50": "facebook/detr-resnet-50",
                "r101": "facebook/detr-resnet-101",
                "r50-dc5": "facebook/detr-resnet-50-dc5",
                "r101-dc5": "facebook/detr-resnet-101-dc5",
            },
        ),
        AIModelDescriptor(
            name="RT-DETR (Transformers)",
            provider="PekingU",
            backend="hf",
            runner_key="detr",
            description=(
                "RT-DETR object detector loaded through Hugging Face Transformers. "
                "Real-time DETR-family architecture with end-to-end predictions."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/rt_detr",
            source_label="Hugging Face | RT-DETR",
            available_sizes=("r18vd", "r34vd", "r50vd", "r101vd"),
            default_size="r18vd",
            size_labels={
                "r18vd": "PekingU/rtdetr_r18vd",
                "r34vd": "PekingU/rtdetr_r34vd",
                "r50vd": "PekingU/rtdetr_r50vd",
                "r101vd": "PekingU/rtdetr_r101vd",
            },
            checkpoint_ids={
                "r18vd": "PekingU/rtdetr_r18vd",
                "r34vd": "PekingU/rtdetr_r34vd",
                "r50vd": "PekingU/rtdetr_r50vd",
                "r101vd": "PekingU/rtdetr_r101vd",
            },
        ),
        AIModelDescriptor(
            name="RT-DETRv2 (Transformers)",
            provider="PekingU",
            backend="hf",
            runner_key="detr",
            description=(
                "RT-DETRv2 object detector loaded through Hugging Face Transformers. "
                "Improves RT-DETR with deployment-oriented and training-strategy updates."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/rt_detr_v2",
            source_label="Hugging Face | RT-DETRv2",
            available_sizes=("r18vd", "r34vd", "r50vd", "r101vd"),
            default_size="r18vd",
            size_labels={
                "r18vd": "PekingU/rtdetr_v2_r18vd",
                "r34vd": "PekingU/rtdetr_v2_r34vd",
                "r50vd": "PekingU/rtdetr_v2_r50vd",
                "r101vd": "PekingU/rtdetr_v2_r101vd",
            },
            checkpoint_ids={
                "r18vd": "PekingU/rtdetr_v2_r18vd",
                "r34vd": "PekingU/rtdetr_v2_r34vd",
                "r50vd": "PekingU/rtdetr_v2_r50vd",
                "r101vd": "PekingU/rtdetr_v2_r101vd",
            },
        ),
        AIModelDescriptor(
            name="Deformable DETR (Transformers)",
            provider="SenseTime",
            backend="hf",
            runner_key="detr",
            description=(
                "Deformable DETR object detector loaded through Hugging Face Transformers. "
                "Uses deformable attention over sparse sampling points."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/deformable_detr",
            source_label="Hugging Face | Deformable DETR",
            available_sizes=("default", "box-refine", "box-refine-two-stage", "single-scale", "single-scale-dc5"),
            default_size="default",
            size_labels={
                "default": "SenseTime/deformable-detr",
                "box-refine": "SenseTime/deformable-detr-with-box-refine",
                "box-refine-two-stage": "SenseTime/deformable-detr-with-box-refine-two-stage",
                "single-scale": "SenseTime/deformable-detr-single-scale",
                "single-scale-dc5": "SenseTime/deformable-detr-single-scale-dc5",
            },
            checkpoint_ids={
                "default": "SenseTime/deformable-detr",
                "box-refine": "SenseTime/deformable-detr-with-box-refine",
                "box-refine-two-stage": "SenseTime/deformable-detr-with-box-refine-two-stage",
                "single-scale": "SenseTime/deformable-detr-single-scale",
                "single-scale-dc5": "SenseTime/deformable-detr-single-scale-dc5",
            },
        ),
        AIModelDescriptor(
            name="Conditional DETR (Transformers)",
            provider="Microsoft",
            backend="hf",
            runner_key="detr",
            description=(
                "Conditional DETR object detector loaded through Hugging Face Transformers. "
                "Uses conditional cross-attention for faster DETR convergence."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/conditional_detr",
            source_label="Hugging Face | Conditional DETR",
            available_sizes=("r50",),
            default_size="r50",
            size_labels={"r50": "microsoft/conditional-detr-resnet-50"},
            checkpoint_ids={"r50": "microsoft/conditional-detr-resnet-50"},
        ),
        AIModelDescriptor(
            name="DAB-DETR (Transformers)",
            provider="IDEA Research",
            backend="hf",
            runner_key="detr",
            description=(
                "DAB-DETR object detector loaded through Hugging Face Transformers. "
                "Uses dynamically updated anchor boxes as DETR queries."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/dab-detr",
            source_label="Hugging Face | DAB-DETR",
            available_sizes=("r50", "r50-dc5", "r50-pat3", "r50-dc5-pat3"),
            default_size="r50",
            size_labels={
                "r50": "IDEA-Research/dab-detr-resnet-50",
                "r50-dc5": "IDEA-Research/dab-detr-resnet-50-dc5",
                "r50-pat3": "IDEA-Research/dab-detr-resnet-50-pat3",
                "r50-dc5-pat3": "IDEA-Research/dab-detr-resnet-50-dc5-pat3",
            },
            checkpoint_ids={
                "r50": "IDEA-Research/dab-detr-resnet-50",
                "r50-dc5": "IDEA-Research/dab-detr-resnet-50-dc5",
                "r50-pat3": "IDEA-Research/dab-detr-resnet-50-pat3",
                "r50-dc5-pat3": "IDEA-Research/dab-detr-resnet-50-dc5-pat3",
            },
        ),
        AIModelDescriptor(
            name="LW-DETR (Transformers)",
            provider="LW-DETR",
            backend="hf",
            runner_key="detr",
            description=(
                "LW-DETR object detector loaded through Hugging Face Transformers. "
                "Lightweight DETR-family architecture for efficient detection."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/lw_detr",
            source_label="Hugging Face | LW-DETR",
            available_sizes=("tiny", "small", "medium", "large", "xlarge"),
            default_size="small",
            size_labels={
                "tiny": "AnnaZhang/lwdetr_tiny_60e_coco",
                "small": "AnnaZhang/lwdetr_small_60e_coco",
                "medium": "AnnaZhang/lwdetr_medium_60e_coco",
                "large": "AnnaZhang/lwdetr_large_60e_coco",
                "xlarge": "AnnaZhang/lwdetr_xlarge_60e_coco",
            },
            checkpoint_ids={
                "tiny": "AnnaZhang/lwdetr_tiny_60e_coco",
                "small": "AnnaZhang/lwdetr_small_60e_coco",
                "medium": "AnnaZhang/lwdetr_medium_60e_coco",
                "large": "AnnaZhang/lwdetr_large_60e_coco",
                "xlarge": "AnnaZhang/lwdetr_xlarge_60e_coco",
            },
        ),
        AIModelDescriptor(
            name="RF-DETR (Transformers)",
            provider="Roboflow",
            backend="hf",
            runner_key="detr",
            description=(
                "RF-DETR object detector loaded through Hugging Face Transformers. "
                "Transformers integration for Roboflow RF-DETR checkpoints."
            ),
            source="https://huggingface.co/docs/transformers/model_doc/rf_detr",
            source_label="Hugging Face | RF-DETR",
            available_sizes=("nano", "small", "base", "medium", "large"),
            default_size="base",
            size_labels={
                "nano": "Roboflow/rf-detr-nano",
                "small": "Roboflow/rf-detr-small",
                "base": "Roboflow/rf-detr-base",
                "medium": "Roboflow/rf-detr-medium",
                "large": "Roboflow/rf-detr-large",
            },
            checkpoint_ids={
                "nano": "Roboflow/rf-detr-nano",
                "small": "Roboflow/rf-detr-small",
                "base": "Roboflow/rf-detr-base",
                "medium": "Roboflow/rf-detr-medium",
                "large": "Roboflow/rf-detr-large",
            },
        ),
        AIModelDescriptor(
            name="Faster R-CNN (Torchvision)",
            provider="Torchvision",
            backend="torchvision",
            description="Torchvision Faster R-CNN pretrained on COCO.",
            source="https://docs.pytorch.org/vision/main/models/faster_rcnn.html",
            source_label="Torchvision | Faster R-CNN",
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
            backend="roboflow",
            description="RF-DETR foundation model for object detection.",
            source="https://rfdetr.roboflow.com/latest/",
            source_label="Roboflow | RF-DETR",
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


def normalize_model_backend_filter(backend_filter: str | None) -> str:
    """Normalize catalog backend filters used by CTk and Web UIs."""
    value = str(backend_filter or "all").strip().lower()
    aliases = {
        "": "all",
        "hugging face": "hf",
        "transformers": "hf",
        "hf transformers": "hf",
        "yolo": "ultralytics",
        "rfdetr": "roboflow",
        "rf-detr": "roboflow",
    }
    value = aliases.get(value, value)
    return value if value in MODEL_BACKEND_FILTER_LABELS else "all"


def get_model_backend_filters() -> Dict[str, str]:
    """Return backend-filter keys and labels for model-selection UIs."""
    return dict(MODEL_BACKEND_FILTER_LABELS)


def model_matches_backend_filter(
    descriptor: AIModelDescriptor,
    backend_filter: str | None,
) -> bool:
    """Return whether a descriptor belongs in a backend-filtered catalog view."""
    value = normalize_model_backend_filter(backend_filter)
    if value == "all":
        return True

    backend = (descriptor.backend or "native").strip().lower()

    if value == "hf":
        return backend == "hf"
    if value == "ultralytics":
        return backend == "ultralytics"
    if value == "torchvision":
        return backend == "torchvision"
    if value == "roboflow":
        return backend == "roboflow"
    if value == "native":
        return backend == "native"

    return True


def get_category_names() -> List[str]:
    """Return the ordered list of AI model categories."""
    return list(AI_MODEL_LIBRARY.keys())


def get_models_for_category(
    category: str,
    backend_filter: str | None = None,
) -> List[AIModelDescriptor]:
    """Return the AI models available for a given category."""
    models = AI_MODEL_LIBRARY.get(category, [])
    filter_key = normalize_model_backend_filter(backend_filter)
    if filter_key == "all":
        return models
    return [model for model in models if model_matches_backend_filter(model, filter_key)]


def get_model_category(descriptor: AIModelDescriptor) -> str:
    """Return the catalog category that owns a descriptor."""
    for category, models in AI_MODEL_LIBRARY.items():
        if any(model is descriptor for model in models):
            return category

    # Fallback for equivalent descriptors in tests or future copied configs.
    descriptor_name = (descriptor.name or "").strip()
    if descriptor_name:
        for category, models in AI_MODEL_LIBRARY.items():
            if any(model.name == descriptor_name for model in models):
                return category

    return ""


def get_model_task(descriptor: AIModelDescriptor) -> str:
    """Return the internal task key derived from the descriptor's catalog category."""
    return MODEL_TASK_BY_CATEGORY.get(get_model_category(descriptor), "")


def find_model_descriptor(category: str, model_name: str) -> Optional[AIModelDescriptor]:
    """Look up the descriptor for a given category/model pair."""
    for descriptor in get_models_for_category(category):
        if descriptor.name == model_name:
            return descriptor
    return None


def is_category_available(
    category: str,
    backend_filter: str | None = None,
) -> bool:
    """Check whether the category has any configured models."""
    return bool(
        get_models_for_category(
            category,
            backend_filter=backend_filter,
        )
    )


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

    backend = config.get("backend", "").strip()
    if backend:
        lines.append(f"Backend: {backend}")

    weights_label = "Custom" if config.get("weights") == "custom" else "Pretrained"
    lines.append(f"Weights: {weights_label}")
    size = config.get("size", "").strip()
    if size:
        descriptor = find_model_descriptor(task, model)
        size_display = get_size_display(descriptor, size)
        lines.append(f"Size: {size_display}")

    return "\n".join(lines)

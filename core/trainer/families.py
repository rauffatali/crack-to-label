"""Non-destructive Trainer linkage for the existing active Model Lake catalog."""

from __future__ import annotations

from core.models.config import AI_MODEL_LIBRARY

from .models import (
    AnnotationRepresentation,
    CatalogModelReference,
    CheckpointKind,
    ModelFamilyDescriptor,
    TrainingStatus,
    TrainingTask,
)
from .registries import ModelFamilyRegistry, RegistryValidationError


HF = "huggingface-transformers"
ULTRALYTICS = "ultralytics"
ROBOFLOW = "roboflow"
TORCHVISION = "torchvision"
META = "meta"

SEM = TrainingTask.SEMANTIC_SEGMENTATION
INST = TrainingTask.INSTANCE_SEGMENTATION
DET = TrainingTask.OBJECT_DETECTION


def _refs(*pairs: tuple[str, str]) -> tuple[CatalogModelReference, ...]:
    return tuple(CatalogModelReference(category, name) for category, name in pairs)


def _family(
    family_id: str,
    display_name: str,
    framework_id: str,
    inference_adapter_id: str,
    catalog_models: tuple[CatalogModelReference, ...],
    tasks: tuple[TrainingTask, ...],
    checkpoints: tuple[CheckpointKind, ...],
    *,
    training_status: TrainingStatus = TrainingStatus.UNSUPPORTED,
    training_adapter_id: str | None = None,
    planned_training_adapter_id: str | None = None,
    training_tasks: tuple[TrainingTask, ...] = (),
    representations: tuple[AnnotationRepresentation, ...] = (),
    experimental: bool = False,
) -> ModelFamilyDescriptor:
    return ModelFamilyDescriptor(
        family_id=family_id,
        display_name=display_name,
        framework_id=framework_id,
        inference_adapter_id=inference_adapter_id,
        catalog_models=catalog_models,
        supported_inference_tasks=tasks,
        supported_checkpoint_kinds=checkpoints,
        training_status=training_status,
        training_adapter_id=training_adapter_id,
        planned_training_adapter_id=planned_training_adapter_id,
        supported_training_tasks=training_tasks,
        required_annotation_representations=representations,
        experimental=experimental,
    )


HF_REPO = (CheckpointKind.HUGGING_FACE_REPOSITORY,)
PT = (CheckpointKind.PYTORCH_CHECKPOINT,)
STATE_DICT = (CheckpointKind.PYTORCH_STATE_DICT,)


# This table links families to catalog entries; it does not replace or modify
# AI_MODEL_LIBRARY. Duplicated catalog entries for a single architecture and
# inference path (Mask2Former and OneFormer) intentionally share one family.
MODEL_FAMILY_DESCRIPTORS: tuple[ModelFamilyDescriptor, ...] = (
    _family(
        "segformer",
        "SegFormer",
        HF,
        "hf-segmentation",
        _refs(("Semantic Segmentation", "SegFormer (Transformers)")),
        (SEM,),
        HF_REPO,
    ),
    _family(
        "mask2former",
        "Mask2Former",
        HF,
        "hf-segmentation",
        _refs(
            ("Semantic Segmentation", "Mask2Former (Transformers)"),
            ("Instance Segmentation", "Mask2Former (Transformers)"),
        ),
        (SEM, INST),
        HF_REPO,
    ),
    _family(
        "oneformer",
        "OneFormer",
        HF,
        "hf-segmentation",
        _refs(
            ("Semantic Segmentation", "OneFormer (Transformers)"),
            ("Instance Segmentation", "OneFormer (Transformers)"),
        ),
        (SEM, INST),
        HF_REPO,
    ),
    _family(
        "clipseg",
        "CLIPSeg",
        HF,
        "hf-segmentation",
        _refs(("Semantic Segmentation", "CLIPSeg (Transformers)")),
        (SEM,),
        HF_REPO,
    ),
    _family(
        "sam",
        "Segment Anything",
        META,
        "native-sam",
        _refs(("Instance Segmentation", "SAM")),
        (INST,),
        STATE_DICT,
    ),
    _family(
        "sam-2-1",
        "Segment Anything 2.1",
        META,
        "native-sam",
        _refs(("Instance Segmentation", "SAM 2.1")),
        (INST,),
        PT,
    ),
    _family(
        "sam-3",
        "Segment Anything 3",
        META,
        "native-sam",
        _refs(("Instance Segmentation", "SAM 3")),
        (INST,),
        PT,
    ),
    _family(
        "mask-r-cnn-torchvision",
        "Mask R-CNN",
        TORCHVISION,
        "torchvision-rcnn",
        _refs(("Instance Segmentation", "Mask R-CNN (Torchvision)")),
        (INST,),
        STATE_DICT,
    ),
    _family(
        "seggpt",
        "SegGPT",
        HF,
        "hf-segmentation",
        _refs(("Instance Segmentation", "SegGPT (Transformers)")),
        (INST,),
        HF_REPO,
    ),
    _family(
        "yolo26-e-segmentation",
        "YOLO26-E Segmentation",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Instance Segmentation", "YOLO26-E Segmentation")),
        (INST,),
        PT,
    ),
    _family(
        "yolo26-segmentation",
        "YOLO26 Segmentation",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Instance Segmentation", "YOLO26 Segmentation")),
        (INST,),
        PT,
    ),
    _family(
        "yolov8-segmentation",
        "YOLOv8 Segmentation",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Instance Segmentation", "YOLOv8 Segmentation")),
        (INST,),
        PT,
    ),
    _family(
        "yolo11-segmentation",
        "YOLO11 Segmentation",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Instance Segmentation", "YOLO11 Segmentation")),
        (INST,),
        PT,
    ),
    _family(
        "rf-detr-segmentation-roboflow",
        "RF-DETR Segmentation (Roboflow)",
        ROBOFLOW,
        "roboflow-rf-detr",
        _refs(("Instance Segmentation", "RF-DETR Segmentation")),
        (INST,),
        PT,
        experimental=True,
    ),
    _family(
        "detr-segmentation",
        "DETR Segmentation",
        HF,
        "hf-detr",
        _refs(("Instance Segmentation", "DETR Segmentation (Transformers)")),
        (INST,),
        HF_REPO,
    ),
    _family(
        "rf-detr-segmentation-transformers",
        "RF-DETR Segmentation (Transformers)",
        HF,
        "hf-detr",
        _refs(("Instance Segmentation", "RF-DETR Segmentation (Transformers)")),
        (INST,),
        HF_REPO,
    ),
    _family(
        "yolo26-detection",
        "YOLO26 Detection",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Object Detection", "YOLO26")),
        (DET,),
        PT,
    ),
    _family(
        "yolo11-detection",
        "YOLO11 Detection",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Object Detection", "YOLO11")),
        (DET,),
        PT,
        training_status=TrainingStatus.PLANNING_AVAILABLE,
        training_adapter_id="ultralytics-yolo-detection",
        training_tasks=(DET,),
        representations=(AnnotationRepresentation.BOXES,),
    ),
    _family(
        "yolov8-detection",
        "YOLOv8 Detection",
        ULTRALYTICS,
        "ultralytics-yolo",
        _refs(("Object Detection", "YOLOv8")),
        (DET,),
        PT,
    ),
    _family(
        "yolos",
        "YOLOS",
        HF,
        "hf-object-detection",
        _refs(("Object Detection", "YOLOS (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "d-fine",
        "D-FINE",
        HF,
        "hf-object-detection",
        _refs(("Object Detection", "D-FINE (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "deimv2",
        "DEIMv2",
        HF,
        "hf-object-detection",
        _refs(("Object Detection", "DEIMv2 (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "detr",
        "DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "rt-detr",
        "RT-DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "RT-DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "rt-detr-v2",
        "RT-DETRv2",
        HF,
        "hf-detr",
        _refs(("Object Detection", "RT-DETRv2 (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "deformable-detr",
        "Deformable DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "Deformable DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "conditional-detr",
        "Conditional DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "Conditional DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "dab-detr",
        "DAB-DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "DAB-DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "lw-detr",
        "LW-DETR",
        HF,
        "hf-detr",
        _refs(("Object Detection", "LW-DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "rf-detr-detection-transformers",
        "RF-DETR Detection (Transformers)",
        HF,
        "hf-detr",
        _refs(("Object Detection", "RF-DETR (Transformers)")),
        (DET,),
        HF_REPO,
    ),
    _family(
        "faster-r-cnn-torchvision",
        "Faster R-CNN",
        TORCHVISION,
        "torchvision-rcnn",
        _refs(("Object Detection", "Faster R-CNN (Torchvision)")),
        (DET,),
        STATE_DICT,
    ),
    _family(
        "rf-detr-detection-roboflow",
        "RF-DETR Detection (Roboflow)",
        ROBOFLOW,
        "roboflow-rf-detr",
        _refs(("Object Detection", "RF-DETR")),
        (DET,),
        PT,
    ),
)


def active_catalog_references() -> frozenset[tuple[str, str]]:
    return frozenset(
        (category, model.name)
        for category, models in AI_MODEL_LIBRARY.items()
        for model in models
    )


def build_model_family_registry() -> ModelFamilyRegistry:
    registry = ModelFamilyRegistry(MODEL_FAMILY_DESCRIPTORS)
    represented = registry.catalog_references()
    active = active_catalog_references()
    if represented != active:
        missing = sorted(active - represented)
        extra = sorted(represented - active)
        raise RegistryValidationError(
            "Trainer family catalog linkage is inconsistent "
            f"(missing={len(missing)}, extra={len(extra)})."
        )
    return registry

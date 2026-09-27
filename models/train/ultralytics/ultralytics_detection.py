"""Bounded Ultralytics YOLO11 object-detection planning adapter."""

from __future__ import annotations

from .ultralytics_common import (
    DeferredTrainingOperation,
    ParameterValidationError,
    UltralyticsYoloAdapterBase,
)

ADAPTER_ID = "ultralytics-yolo-detection"
FAMILY_ID = "yolo11-detection"


class UltralyticsYoloDetectionAdapter(UltralyticsYoloAdapterBase):
    adapter_id = ADAPTER_ID
    family_id = FAMILY_ID
    training_task = "object_detection"
    display_name = "Ultralytics YOLO Detection Planning Adapter"
    family_label = "YOLO11 Detection"
    mask_policy = "conservative_requires_resolved_class_and_instance_policy"

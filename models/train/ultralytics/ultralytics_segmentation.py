"""Bounded Ultralytics YOLO11 instance-segmentation planning adapter."""

from __future__ import annotations

from .ultralytics_common import UltralyticsYoloAdapterBase

SEGMENTATION_ADAPTER_ID = "ultralytics-yolo-segmentation"
SEGMENTATION_FAMILY_ID = "yolo11-segmentation"


class UltralyticsYoloSegmentationAdapter(UltralyticsYoloAdapterBase):
    adapter_id = SEGMENTATION_ADAPTER_ID
    family_id = SEGMENTATION_FAMILY_ID
    training_task = "instance_segmentation"
    display_name = "Ultralytics YOLO Segmentation Planning Adapter"
    family_label = "YOLO11 Segmentation"
    mask_policy = "preserve_polygons_or_vectorize_single_class_binary_masks"

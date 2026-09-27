"""Regression tests for task-aware structured dry-run annotation validation."""

from __future__ import annotations

import unittest

from core.trainer.local_dry_run_worker import (
    DryRunValidationError,
    validate_canonical_annotation,
)


class DryRunAnnotationValidationTests(unittest.TestCase):
    def test_detection_schema_v1_remains_supported(self):
        document = {
            "schema_version": 1,
            "snapshot_image_id": "train-000001",
            "width": 64,
            "height": 48,
            "negative_example": False,
            "objects": [
                {
                    "class_index": 0,
                    "application_class_id": 0,
                    "bbox_xyxy_pixels": [5.0, 6.0, 30.0, 24.0],
                }
            ],
        }
        self.assertEqual(validate_canonical_annotation(document, class_count=1), 1)

    def test_segmentation_schema_v2_polygon_is_supported(self):
        document = {
            "schema_version": 2,
            "task": "instance_segmentation",
            "snapshot_image_id": "train-000001",
            "width": 64,
            "height": 48,
            "negative_example": False,
            "objects": [
                {
                    "class_index": 0,
                    "application_class_id": 0,
                    "polygon_xy_pixels": [
                        [5.0, 5.0],
                        [30.0, 5.0],
                        [30.0, 20.0],
                        [5.0, 20.0],
                    ],
                }
            ],
        }
        self.assertEqual(validate_canonical_annotation(document, class_count=1), 1)

    def test_segmentation_zero_area_polygon_is_rejected_safely(self):
        document = {
            "schema_version": 2,
            "task": "instance_segmentation",
            "snapshot_image_id": "train-000001",
            "width": 64,
            "height": 48,
            "negative_example": False,
            "objects": [
                {
                    "class_index": 0,
                    "application_class_id": 0,
                    "polygon_xy_pixels": [[5.0, 5.0], [10.0, 10.0], [15.0, 15.0]],
                }
            ],
        }
        with self.assertRaises(DryRunValidationError) as caught:
            validate_canonical_annotation(document, class_count=1)
        self.assertEqual(caught.exception.code, "SEGMENTATION_ANNOTATION_GEOMETRY_INVALID")

    def test_segmentation_snapshot_cannot_be_reduced_to_box(self):
        document = {
            "schema_version": 2,
            "task": "instance_segmentation",
            "snapshot_image_id": "train-000001",
            "width": 64,
            "height": 48,
            "negative_example": False,
            "objects": [
                {
                    "class_index": 0,
                    "application_class_id": 0,
                    "polygon_xy_pixels": [[5.0, 5.0], [30.0, 5.0], [30.0, 20.0]],
                    "bbox_xyxy_pixels": [5.0, 5.0, 30.0, 20.0],
                }
            ],
        }
        with self.assertRaises(DryRunValidationError) as caught:
            validate_canonical_annotation(document, class_count=1)
        self.assertEqual(caught.exception.code, "SEGMENTATION_ANNOTATION_REDUCED_TO_BOX")


if __name__ == "__main__":
    unittest.main()

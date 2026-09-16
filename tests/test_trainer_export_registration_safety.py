"""Safety regressions for the web Sync to Trainer registration bridge."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from core.trainer.readiness import TrainingReadinessError
from gui.web.backend.services.trainer_output_registration import (
    _reviewed_annotation,
    install_export_training_registration,
    register_synced_yolo_outputs_for_training,
)


class ExportRegistrationSafetyTests(unittest.TestCase):
    def test_install_is_noop_when_optional_sync_export_is_unavailable(self) -> None:
        module = SimpleNamespace()

        install_export_training_registration(module)

        self.assertFalse(hasattr(module, "sync_dataset_exports"))

    def test_registration_rejects_traversal_image_identity_before_file_access(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ctl-export-registration-") as temp:
            dataset = Path(temp) / "dataset"
            dataset.mkdir()

            with self.assertRaises(TrainingReadinessError):
                register_synced_yolo_outputs_for_training(
                    dataset_path=str(dataset),
                    image_files=["../outside.png"],
                    class_labels=["crack"],
                    include_bbox=False,
                    include_segmentation=True,
                )

    def test_invalid_geometry_filter_keeps_labels_aligned(self) -> None:
        annotation = _reviewed_annotation(
            boxes=[],
            box_labels=[],
            polygons=[
                [[1.0, 1.0], [2.0, 2.0]],
                [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0]],
            ],
            polygon_labels=["discarded", "crack"],
        )

        self.assertEqual(len(annotation.polygons), 1)
        self.assertEqual(annotation.polygon_labels, ["crack"])
        self.assertEqual(annotation.polygon_review_status, ["reviewed"])
        self.assertEqual(annotation.polygon_needs_review, [False])


if __name__ == "__main__":
    unittest.main()

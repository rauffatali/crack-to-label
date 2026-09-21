"""Safety regressions for the web Sync to Trainer registration bridge."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.readiness import TrainingReadinessError, content_record_path
from gui.web.backend.services.trainer_output_registration import (
    _reviewed_annotation,
    install_export_training_registration,
    reconcile_existing_app_outputs_for_training,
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

    def test_reconciliation_rejects_traversal_image_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ctl-output-reconcile-") as temp:
            dataset = Path(temp) / "dataset"
            dataset.mkdir()

            with self.assertRaises(TrainingReadinessError):
                reconcile_existing_app_outputs_for_training(
                    dataset_path=str(dataset),
                    image_files=["../outside.png"],
                    class_labels=["crack"],
                )

    def test_malformed_existing_output_is_not_registered_or_selectable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ctl-output-reconcile-") as temp:
            dataset = Path(temp) / "dataset"
            rel_path = "images/crack.png"
            image_path = dataset / rel_path
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (64, 64), (10, 20, 30)).save(image_path)

            output_root = Path(
                resolve_dataset_export_dir(
                    str(dataset),
                    rel_path,
                    "output",
                    use_split_dirs=True,
                )
            )
            yolo_dir = output_root / "mask" / "yolo"
            yolo_dir.mkdir(parents=True)
            (yolo_dir / "crack.txt").write_text(
                "this is not valid yolo\n",
                encoding="utf-8",
            )

            registered = reconcile_existing_app_outputs_for_training(
                dataset_path=str(dataset),
                image_files=[rel_path],
                class_labels=["crack"],
            )

            self.assertEqual(registered, 0)
            self.assertFalse(content_record_path(dataset, rel_path).exists())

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

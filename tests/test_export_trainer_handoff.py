"""Regression coverage for Sync export → Trainer app-output discovery."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.readiness import (
    APP_OUTPUT,
    APPROVED_FOR_TRAINING,
    SOURCE_DATASET,
    build_readiness_report,
    content_record_path,
    set_approval,
)
from gui.web.backend.services.trainer_output_registration import (
    register_synced_yolo_outputs_for_training,
)


class ExportTrainerHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-export-trainer-")
        self.dataset = Path(self.temp.name) / "dataset"
        image_dir = self.dataset / "images"
        image_dir.mkdir(parents=True)
        self.rel_path = "images/crack-01.png"
        Image.new("RGB", (100, 80), (30, 40, 50)).save(
            self.dataset / self.rel_path
        )
        self.labels = ["crack"]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_synced_segmentation(self) -> Path:
        output_root = Path(
            resolve_dataset_export_dir(
                str(self.dataset),
                self.rel_path,
                "output",
                use_split_dirs=True,
            )
        )
        yolo_dir = output_root / "mask" / "yolo"
        yolo_dir.mkdir(parents=True, exist_ok=True)
        path = yolo_dir / "crack-01.txt"
        path.write_text(
            "0 0.10 0.10 0.80 0.10 0.80 0.80 0.10 0.80\n",
            encoding="utf-8",
        )
        return path

    def test_synced_yolo_seg_becomes_approvable_app_output_only(self) -> None:
        self.write_synced_segmentation()

        registered = register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )

        self.assertEqual(registered, 1)
        self.assertTrue(content_record_path(self.dataset, self.rel_path).is_file())

        app_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        self.assertEqual(app_report.candidate_images, 1)
        self.assertEqual(len(app_report.items), 1)
        item = app_report.items[0]
        self.assertEqual(item.source_domain, APP_OUTPUT)
        self.assertTrue(item.eligible)
        self.assertTrue(item.can_approve)
        self.assertFalse(item.selectable)
        self.assertIn("polygons", item.representations)

        # Generated app output must never leak into source-dataset provenance.
        source_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=SOURCE_DATASET,
            page_size=20,
        )
        self.assertEqual(source_report.candidate_images, 0)

        set_approval(
            self.dataset,
            self.rel_path,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="regression-test",
        )
        approved_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        approved = approved_report.items[0]
        self.assertTrue(approved.selectable)
        self.assertEqual(approved.approval_state, APPROVED_FOR_TRAINING)

    def test_reexport_changes_content_digest_and_stales_old_approval(self) -> None:
        yolo_path = self.write_synced_segmentation()
        register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )
        set_approval(
            self.dataset,
            self.rel_path,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="regression-test",
        )

        yolo_path.write_text(
            "0 0.20 0.20 0.70 0.20 0.70 0.70 0.20 0.70\n",
            encoding="utf-8",
        )
        register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )

        report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        item = report.items[0]
        self.assertFalse(item.selectable)
        self.assertEqual(report.stale_approval_images, 1)


if __name__ == "__main__":
    unittest.main()

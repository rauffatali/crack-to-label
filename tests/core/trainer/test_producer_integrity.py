from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from core.io.export import sync_dataset_exports
from core.state.app import ImageAnnotation
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    AppOutputLifecycle,
    LifecycleError,
    approval_manifest_path,
    content_record_path,
)


class TrainerProducerIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / "images/sample.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(image)
        self.rel_path = "images/sample.png"
        self.service = AppOutputLifecycle(self.root, ["crack"])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def export(self, box=None):
        annotation = ImageAnnotation(
            boxes=[box or [2, 2, 12, 12]],
            labels=["crack"],
            box_review_status=["reviewed"],
        )
        return sync_dataset_exports(
            dataset_path=str(self.root),
            image_files=[self.rel_path],
            class_labels=["crack"],
            labels_from_dataset=True,
            in_memory_annotations={str(self.root / self.rel_path): annotation},
            export_yolo=True,
            export_coco=False,
            export_voc=False,
            export_mask_binary=False,
            export_mask_multiclass=False,
            export_mask_instance=False,
            export_mask_instance_rgb=False,
        )

    def test_successful_shared_export_adopts_without_approving(self) -> None:
        results = self.export()
        self.assertTrue(results)
        self.assertTrue(all(ok for _name, ok, _error in results))
        self.assertTrue(content_record_path(self.root, self.rel_path).is_file())
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "awaiting_approval")
        self.assertFalse(status.eligible)
        self.assertIsNone(status.approved_identity)

    def test_identical_successful_rewrite_preserves_matching_approval(self) -> None:
        self.export()
        before = self.service.status(self.rel_path)
        self.service.approve(
            self.rel_path,
            expected_raw_identity=before.current_raw_identity,
            state=APPROVED_FOR_TRAINING,
        )
        rewritten = self.export()
        self.assertTrue(all(ok for _name, ok, _error in rewritten))
        self.assertTrue(self.service.status(self.rel_path).eligible)

    def test_changed_successful_export_updates_adoption_but_stales_old_approval(self) -> None:
        self.export()
        first = self.service.status(self.rel_path)
        self.service.approve(
            self.rel_path,
            expected_raw_identity=first.current_raw_identity,
            state=APPROVED_FOR_TRAINING,
        )
        self.export([2, 2, 13, 12])
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "stale")
        self.assertEqual(status.adopted_identity, status.current_raw_identity)
        self.assertNotEqual(status.approved_identity, status.current_raw_identity)
        self.assertFalse(status.eligible)

    def test_exact_producer_rewrite_after_record_loss_requires_new_approval(self) -> None:
        self.export()
        approved = self.service.status(self.rel_path)
        self.service.approve(
            self.rel_path,
            expected_raw_identity=approved.current_raw_identity,
            state=APPROVED_FOR_TRAINING,
        )
        content_record_path(self.root, self.rel_path).unlink()
        self.assertEqual(self.service.status(self.rel_path).state, "requires_adoption")

        results = self.export()
        status = self.service.status(self.rel_path)

        self.assertTrue(all(ok for _name, ok, _error in results))
        self.assertEqual(status.state, "awaiting_approval")
        self.assertFalse(status.eligible)
        self.assertIsNone(status.approved_identity)
        approvals = json.loads(
            approval_manifest_path(self.root, self.rel_path).read_text(encoding="utf-8")
        )["approvals"]
        self.assertNotIn(self.rel_path, approvals)

    def test_failed_export_does_not_publish_a_new_content_identity(self) -> None:
        self.export()
        old_record = content_record_path(self.root, self.rel_path).read_text(encoding="utf-8")
        changed = self.root / "output/bbox/yolo/sample.txt"

        def partial_failure(*_args, **_kwargs):
            changed.write_text("0 0.5 0.5 0.8 0.5\n", encoding="utf-8")
            return [("YOLO", False, RuntimeError("partial write"))]

        with patch("core.io.export._sync_dataset_exports", side_effect=partial_failure):
            results = sync_dataset_exports(
                dataset_path=str(self.root),
                image_files=[self.rel_path],
                class_labels=["crack"],
                labels_from_dataset=True,
                in_memory_annotations={},
                export_yolo=True,
                export_coco=False,
                export_voc=False,
                export_mask_binary=False,
                export_mask_multiclass=False,
                export_mask_instance=False,
                export_mask_instance_rgb=False,
            )
        self.assertFalse(results[0][1])
        self.assertEqual(content_record_path(self.root, self.rel_path).read_text(encoding="utf-8"), old_record)

    def test_failed_empty_export_does_not_confirm_empty_output(self) -> None:
        def failure(*_args, **_kwargs):
            target = self.root / "output/bbox/yolo/sample.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("", encoding="utf-8")
            return [("YOLO", False, RuntimeError("write failed"))]

        with patch("core.io.export._sync_dataset_exports", side_effect=failure):
            sync_dataset_exports(
                dataset_path=str(self.root),
                image_files=[self.rel_path],
                class_labels=["crack"],
                labels_from_dataset=True,
                in_memory_annotations={},
                export_yolo=True,
                export_coco=False,
                export_voc=False,
                export_mask_binary=False,
                export_mask_multiclass=False,
                export_mask_instance=False,
                export_mask_instance_rgb=False,
            )
        self.assertFalse(content_record_path(self.root, self.rel_path).exists())
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "requires_adoption")
        self.assertFalse(status.eligible)

    def test_corrupt_lifecycle_metadata_is_not_replaced_by_producer_sync(self) -> None:
        self.export()
        record = content_record_path(self.root, self.rel_path)
        record.write_text("corrupt", encoding="utf-8")
        results = self.export([2, 2, 13, 12])
        self.assertTrue(all(ok for _name, ok, _error in results))
        self.assertEqual(record.read_text(encoding="utf-8"), "corrupt")
        self.assertEqual(self.service.status(self.rel_path).reason_code, "repair_required")


if __name__ == "__main__":
    unittest.main()

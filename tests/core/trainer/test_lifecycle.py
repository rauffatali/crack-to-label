from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.trainer.output_identity import (
    RawOutputValidationError,
    compute_raw_app_output_identity,
)
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    AppOutputLifecycle,
    LifecycleConflictError,
    LifecycleError,
    approval_manifest_path,
    content_record_path,
)
import core.trainer.readiness as readiness


class AppOutputLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rel_path = "images/sample.png"
        image = self.root / self.rel_path
        image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(image)
        self.output = self.root / "output/bbox/yolo/sample.txt"
        self.output.parent.mkdir(parents=True)
        self.output.write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")
        self.service = AppOutputLifecycle(self.root, ["crack", "pothole"])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def identity(self, labels=None) -> str:
        return compute_raw_app_output_identity(
            self.root,
            self.rel_path,
            labels if labels is not None else ["crack", "pothole"],
        ).raw_identity_digest

    def adopt_and_approve(self, state: str = APPROVED_FOR_TRAINING) -> str:
        identity = self.identity()
        self.service.adopt(self.rel_path, expected_raw_identity=identity)
        self.service.approve(self.rel_path, expected_raw_identity=identity, state=state)
        return identity

    def _write_original_pr_records(self, *, change=None):
        # Original PR #1 persisted annotation/class summaries, not image-bound
        # identities. Use the actual v1 structure, not a downgraded v2 payload.
        content = content_record_path(self.root, self.rel_path)
        manifest = approval_manifest_path(self.root, self.rel_path)
        content.parent.mkdir(parents=True, exist_ok=True)
        record = {"schema_version": 1, "rel_path": self.rel_path,
                  "annotation_digest": "a" * 64, "class_map_digest": "b" * 64,
                  "annotation_count": 1, "box_count": 1, "polygon_count": 0,
                  "class_count": 1, "class_instance_counts": {"crack": 1},
                  "has_unresolved_review": False, "invalid_labels": []}
        if change:
            record.update(change)
        content.write_text(json.dumps(record), encoding="utf-8")
        manifest.write_text(json.dumps({"schema_version": 1, "approvals": {
            self.rel_path: {"annotation_digest": "a" * 64, "class_map_digest": "b" * 64,
                            "reviewed_at": "2026-01-01T00:00:00Z", "reviewer": "",
                            "state": APPROVED_FOR_TRAINING},
            "images/other.png": {"annotation_digest": "c" * 64, "class_map_digest": "b" * 64,
                                 "reviewed_at": "2026-01-01T00:00:00Z", "reviewer": "",
                                 "state": APPROVED_FOR_TRAINING}
        }}), encoding="utf-8")
        return content, manifest

    def test_original_pr_content_can_be_explicitly_readopted_but_not_implicitly_approved(self):
        content, manifest = self._write_original_pr_records()
        original = (content.read_bytes(), manifest.read_bytes(), self.output.read_bytes())
        identity = self.identity()
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "requires_adoption")
        self.assertEqual(status.reason_code, "legacy_content_reapproval_required")
        self.assertEqual(status.current_raw_identity, identity)
        self.assertFalse(status.eligible)
        self.assertIsNone(status.approved_identity)
        self.assertEqual((content.read_bytes(), manifest.read_bytes(), self.output.read_bytes()), original)
        with self.assertRaises(LifecycleError):
            self.service.approve(self.rel_path, expected_raw_identity=identity, state=APPROVED_FOR_TRAINING)
        with self.assertRaises(LifecycleConflictError):
            self.service.adopt(self.rel_path, expected_raw_identity="0"*64)
        self.assertEqual((content.read_bytes(), manifest.read_bytes(), self.output.read_bytes()), original)
        adopted = self.service.adopt(self.rel_path, expected_raw_identity=identity)
        self.assertEqual(adopted.state, "awaiting_approval")
        self.assertFalse(adopted.eligible)
        self.assertEqual(json.loads(content.read_text())["schema_version"], 2)
        approvals = json.loads(manifest.read_text())["approvals"]
        self.assertNotIn(self.rel_path, approvals)
        self.assertEqual(approvals["images/other.png"]["annotation_digest"], "c"*64)
        self.assertEqual(approvals["images/other.png"]["schema_version"], 1)
        approved = self.service.approve(self.rel_path, expected_raw_identity=identity, state=APPROVED_FOR_TRAINING)
        self.assertTrue(approved.eligible)
        self.assertEqual(self.output.read_bytes(), original[2])

    def test_malformed_or_foreign_v1_content_still_requires_repair(self):
        for change in ({"rel_path": "images/other.png"}, {"annotation_digest": "bad"},
                       {"schema_version": True}, {"schema_version": 3},
                       {"box_count": 2}, {"has_unresolved_review": "false"},
                       {"raw_identity_digest": "a"*64}):
            with self.subTest(change=change):
                content, manifest = self._write_original_pr_records(change=change)
                before = content.read_bytes(), manifest.read_bytes()
                self.assertEqual(self.service.status(self.rel_path).reason_code, "repair_required")
                with self.assertRaises(LifecycleError):
                    self.service.adopt(self.rel_path, expected_raw_identity=self.identity())
                self.assertEqual((content.read_bytes(), manifest.read_bytes()), before)

    def test_legacy_recovery_clears_even_a_matching_v2_approval_before_replacing_content(self):
        content, manifest = self._write_original_pr_records()
        identity = self.identity()
        manifest.write_text(json.dumps({"schema_version":2,"approvals":{
            self.rel_path: {"schema_version":2,"state":APPROVED_FOR_TRAINING,
                            "approved_at":"2026-01-01T00:00:00Z","approved_identity_digest":identity}
        }}),encoding="utf-8")
        self.assertFalse(self.service.status(self.rel_path).eligible)
        self.assertFalse(self.service.adopt(self.rel_path,expected_raw_identity=identity).eligible)
        self.assertNotIn(self.rel_path,json.loads(manifest.read_text())["approvals"])

    def test_valid_output_without_record_requires_adoption(self) -> None:
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "requires_adoption")
        self.assertFalse(status.eligible)
        self.assertIsNotNone(status.current_raw_identity)

    def test_adoption_does_not_approve(self) -> None:
        identity = self.identity()
        status = self.service.adopt(self.rel_path, expected_raw_identity=identity)
        self.assertEqual(status.state, "awaiting_approval")
        self.assertEqual(status.adopted_identity, identity)
        self.assertIsNone(status.approved_identity)
        self.assertFalse(approval_manifest_path(self.root, self.rel_path).exists())

    def test_matching_nonempty_approval_is_eligible(self) -> None:
        identity = self.adopt_and_approve()
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "approved")
        self.assertEqual(status.current_raw_identity, identity)
        self.assertEqual(status.adopted_identity, identity)
        self.assertEqual(status.approved_identity, identity)
        self.assertTrue(status.eligible)

    def test_confirmed_empty_requires_an_explicit_empty_output(self) -> None:
        self.output.write_text("\n# explicitly empty\n", encoding="utf-8")
        identity = self.identity()
        status = self.service.adopt(self.rel_path, expected_raw_identity=identity)
        self.assertEqual(status.annotation_count, 0)
        self.assertFalse(status.eligible)
        status = self.service.approve(
            self.rel_path,
            expected_raw_identity=identity,
            state=CONFIRMED_EMPTY,
        )
        self.assertEqual(status.state, "approved")
        self.assertTrue(status.eligible)

    def test_wrong_approval_mode_is_rejected(self) -> None:
        identity = self.identity()
        self.service.adopt(self.rel_path, expected_raw_identity=identity)
        with self.assertRaises(LifecycleError):
            self.service.approve(self.rel_path, expected_raw_identity=identity, state=CONFIRMED_EMPTY)

        self.output.write_text("", encoding="utf-8")
        empty_identity = self.identity()
        self.service.adopt(self.rel_path, expected_raw_identity=empty_identity)
        with self.assertRaises(LifecycleError):
            self.service.approve(
                self.rel_path,
                expected_raw_identity=empty_identity,
                state=APPROVED_FOR_TRAINING,
            )

    def test_re_adoption_preserves_a_matching_approval(self) -> None:
        identity = self.adopt_and_approve()
        status = self.service.adopt(self.rel_path, expected_raw_identity=identity)
        self.assertTrue(status.eligible)
        self.assertEqual(status.approved_identity, identity)

    def test_missing_content_recovery_clears_only_that_images_approval(self) -> None:
        recovered_identity = self.adopt_and_approve()
        other_rel_path = "images/other.png"
        other_image = self.root / other_rel_path
        other_image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), "white").save(other_image)
        other_output = self.root / "output/bbox/yolo/other.txt"
        other_output.parent.mkdir(parents=True, exist_ok=True)
        other_output.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        other_identity = compute_raw_app_output_identity(
            self.root, other_rel_path, ["crack", "pothole"]
        ).raw_identity_digest
        self.service.adopt(other_rel_path, expected_raw_identity=other_identity)
        self.service.approve(
            other_rel_path,
            expected_raw_identity=other_identity,
            state=APPROVED_FOR_TRAINING,
        )

        content_record_path(self.root, self.rel_path).unlink()
        self.assertEqual(self.service.status(self.rel_path).state, "requires_adoption")
        recovered = self.service.adopt(
            self.rel_path, expected_raw_identity=recovered_identity
        )

        self.assertEqual(recovered.state, "awaiting_approval")
        self.assertFalse(recovered.eligible)
        self.assertIsNone(recovered.approved_identity)
        self.assertTrue(content_record_path(self.root, self.rel_path).is_file())
        approvals = json.loads(
            approval_manifest_path(self.root, self.rel_path).read_text(encoding="utf-8")
        )["approvals"]
        self.assertNotIn(self.rel_path, approvals)
        self.assertEqual(
            approvals[other_rel_path]["approved_identity_digest"], other_identity
        )

    def test_missing_content_recovery_clears_approval_before_record_write(self) -> None:
        identity = self.adopt_and_approve()
        record_path = content_record_path(self.root, self.rel_path)
        record_path.unlink()
        write_json_atomic = readiness._write_json_atomic

        def fail_record_write(path, payload, dataset_root):
            if path == record_path:
                raise LifecycleError("metadata_write_failed", "injected record-write failure")
            write_json_atomic(path, payload, dataset_root)

        with patch(
            "core.trainer.readiness._write_json_atomic",
            side_effect=fail_record_write,
        ):
            with self.assertRaises(LifecycleError):
                self.service.adopt(self.rel_path, expected_raw_identity=identity)

        approvals = json.loads(
            approval_manifest_path(self.root, self.rel_path).read_text(encoding="utf-8")
        )["approvals"]
        self.assertNotIn(self.rel_path, approvals)
        self.assertFalse(record_path.exists())
        self.assertEqual(self.service.status(self.rel_path).state, "requires_adoption")

    def test_reapproval_is_idempotent(self) -> None:
        identity = self.adopt_and_approve()
        path = approval_manifest_path(self.root, self.rel_path)
        first = json.loads(path.read_text(encoding="utf-8"))["approvals"][self.rel_path]
        status = self.service.approve(
            self.rel_path,
            expected_raw_identity=identity,
            state=APPROVED_FOR_TRAINING,
        )
        second = json.loads(path.read_text(encoding="utf-8"))["approvals"][self.rel_path]
        self.assertTrue(status.eligible)
        self.assertEqual(first, second)

    def test_revocation_and_repeated_revocation_are_safe(self) -> None:
        identity = self.adopt_and_approve()
        status = self.service.revoke(self.rel_path, expected_raw_identity=identity)
        self.assertEqual(status.state, "awaiting_approval")
        self.assertFalse(status.eligible)
        repeated = self.service.revoke(self.rel_path, expected_raw_identity=identity)
        self.assertEqual(repeated.state, "awaiting_approval")
        self.assertTrue(content_record_path(self.root, self.rel_path).exists())

    def test_stale_adoption_conflicts(self) -> None:
        old_identity = self.identity()
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        with self.assertRaises(LifecycleConflictError):
            self.service.adopt(self.rel_path, expected_raw_identity=old_identity)

    def test_stale_approval_conflicts(self) -> None:
        old_identity = self.identity()
        self.service.adopt(self.rel_path, expected_raw_identity=old_identity)
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        with self.assertRaises(LifecycleConflictError):
            self.service.approve(
                self.rel_path,
                expected_raw_identity=old_identity,
                state=APPROVED_FOR_TRAINING,
            )

    def test_same_size_same_mtime_geometry_change_is_detected_passively(self) -> None:
        self.adopt_and_approve()
        before = self.output.stat()
        previous = self.output.read_text(encoding="utf-8")
        changed = previous.replace("0.250000", "0.350000", 1)
        self.assertEqual(len(previous), len(changed))
        self.output.write_text(changed, encoding="utf-8")
        os.utime(self.output, ns=(before.st_atime_ns, before.st_mtime_ns))
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "stale")
        self.assertFalse(status.eligible)

    def test_same_path_image_byte_replacement_invalidates_approval(self) -> None:
        self.adopt_and_approve()
        Image.new("RGB", (16, 16), "black").save(self.root / self.rel_path)
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "stale")
        self.assertFalse(status.eligible)

    def test_ordered_class_map_change_invalidates_approval(self) -> None:
        self.adopt_and_approve()
        changed = AppOutputLifecycle(self.root, ["pothole", "crack"]).status(self.rel_path)
        self.assertEqual(changed.state, "stale")
        self.assertNotEqual(changed.current_raw_identity, changed.adopted_identity)

    def test_review_metadata_change_invalidates_approval(self) -> None:
        self.write_review_metadata(review_status="reviewed")
        self.adopt_and_approve()
        self.write_review_metadata(review_status="not_reviewed")
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "stale")
        self.assertFalse(status.eligible)

    def test_readoption_and_reapproval_of_new_identity_restores_eligibility(self) -> None:
        old_identity = self.adopt_and_approve()
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        changed = self.identity()
        self.assertNotEqual(old_identity, changed)
        self.assertEqual(self.service.status(self.rel_path).state, "stale")
        self.service.adopt(self.rel_path, expected_raw_identity=changed)
        approved = self.service.approve(
            self.rel_path,
            expected_raw_identity=changed,
            state=APPROVED_FOR_TRAINING,
        )
        self.assertTrue(approved.eligible)
        self.assertEqual(approved.approved_identity, changed)

    def test_fresh_service_reconstructs_approval_and_detects_closed_period_change(self) -> None:
        identity = self.adopt_and_approve()
        del self.service
        reloaded = AppOutputLifecycle(self.root, ["crack", "pothole"])
        self.assertTrue(reloaded.status(self.rel_path).eligible)
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        after_restart = AppOutputLifecycle(self.root, ["crack", "pothole"]).status(self.rel_path)
        self.assertEqual(after_restart.state, "stale")
        self.assertNotEqual(after_restart.current_raw_identity, identity)

    def test_content_reversion_with_intact_metadata_restores_matching_approval(self) -> None:
        identity = self.adopt_and_approve()
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        self.assertEqual(self.service.status(self.rel_path).state, "stale")

        self.output.write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")
        reverted = self.service.status(self.rel_path)

        self.assertEqual(reverted.state, "approved")
        self.assertTrue(reverted.eligible)
        self.assertEqual(reverted.current_raw_identity, identity)
        self.assertEqual(reverted.adopted_identity, identity)
        self.assertEqual(reverted.approved_identity, identity)

    def test_corrupt_content_record_never_revives_an_old_approval(self) -> None:
        self.adopt_and_approve()
        record = content_record_path(self.root, self.rel_path)
        record.write_text("{broken", encoding="utf-8")
        self.output.write_text("0 0.500000 0.500000 0.350000 0.250000\n", encoding="utf-8")
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "repair_required")
        with self.assertRaises(LifecycleError):
            self.service.adopt(self.rel_path, expected_raw_identity=self.identity())
        self.output.write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")
        self.assertEqual(self.service.status(self.rel_path).reason_code, "repair_required")

    def test_corrupt_approval_manifest_fails_closed(self) -> None:
        self.adopt_and_approve()
        approval_manifest_path(self.root, self.rel_path).write_text("not json", encoding="utf-8")
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "repair_required")
        with self.assertRaises(LifecycleError):
            self.service.adopt(self.rel_path, expected_raw_identity=self.identity())

    def test_legacy_approval_without_identity_is_stale_until_reapproved(self) -> None:
        identity = self.identity()
        self.service.adopt(self.rel_path, expected_raw_identity=identity)
        approval_manifest_path(self.root, self.rel_path).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "approvals": {self.rel_path: {"state": APPROVED_FOR_TRAINING}},
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(self.service.status(self.rel_path).state, "stale")
        with self.assertRaises(LifecycleError):
            self.service.approve(
                self.rel_path,
                expected_raw_identity=identity,
                state=APPROVED_FOR_TRAINING,
            )
        self.service.adopt(self.rel_path, expected_raw_identity=identity)
        status = self.service.approve(
            self.rel_path,
            expected_raw_identity=identity,
            state=APPROVED_FOR_TRAINING,
        )
        self.assertTrue(status.eligible)

    def test_canonical_and_legacy_output_conflict_cannot_be_adopted(self) -> None:
        split_rel = "images/train/sample.png"
        split_image = self.root / split_rel
        split_image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(split_image)
        canonical = self.root / "output/train/bbox/yolo/sample.txt"
        legacy = self.root / "train/output/bbox/yolo/sample.txt"
        canonical.parent.mkdir(parents=True)
        legacy.parent.mkdir(parents=True)
        canonical.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        legacy.write_text("0 0.5 0.5 0.35 0.25\n", encoding="utf-8")
        service = AppOutputLifecycle(self.root, ["crack", "pothole"])
        status = service.status(split_rel)
        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "conflicting_output_roots")
        with self.assertRaises(RawOutputValidationError):
            service.adopt(split_rel, expected_raw_identity="0" * 64)

    def test_unsafe_image_identity_cannot_be_adopted(self) -> None:
        with self.assertRaises(RawOutputValidationError):
            self.service.status("../outside.png")
        with self.assertRaises(RawOutputValidationError):
            self.service.adopt("../outside.png", expected_raw_identity="0" * 64)

    def test_semantic_yolo_rewrite_preserves_identity(self) -> None:
        before = self.identity()
        self.output.write_text("  0   0.500000 0.500000 0.250000 0.250000   # same box\n", encoding="utf-8")
        self.assertEqual(self.identity(), before)

    def test_malformed_yolo_input_is_invalid(self) -> None:
        self.output.write_text("not a yolo row\n", encoding="utf-8")
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "malformed_annotations")

    def test_malformed_coco_types_are_reported_as_invalid_output(self) -> None:
        coco = self.root / "output/bbox/coco/annotations.json"
        coco.parent.mkdir(parents=True)
        coco.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": self.rel_path}],
                    "annotations": [
                        {"id": 1, "image_id": 1, "category_id": [], "bbox": [0, 0, 2, 2]}
                    ],
                    "categories": [{"id": [], "name": "crack"}],
                }
            ),
            encoding="utf-8",
        )

        status = self.service.status(self.rel_path)

        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "malformed_annotations")

    def test_invalid_class_index_is_rejected(self) -> None:
        self.output.write_text("4 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        with self.assertRaises(RawOutputValidationError) as raised:
            self.identity()
        self.assertEqual(raised.exception.code, "malformed_annotations")

    def test_malformed_review_metadata_is_invalid(self) -> None:
        metadata = self.root / "output/METADATA.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text("{bad", encoding="utf-8")
        status = self.service.status(self.rel_path)
        self.assertEqual(status.state, "invalid")
        self.assertEqual(status.reason_code, "invalid_review_metadata")

    def write_review_metadata(self, *, review_status: str) -> None:
        metadata = self.root / "output/METADATA.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "annotations": [
                {
                    "image_id": self.rel_path,
                    "annotation_format": "bbox",
                    "canonical_label": "crack",
                    "instance_id": 1,
                    "geometry": {"bbox_xyxy": [6, 6, 10, 10]},
                    "needs_review": False,
                    "review_status": review_status,
                }
            ]
        }
        metadata.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

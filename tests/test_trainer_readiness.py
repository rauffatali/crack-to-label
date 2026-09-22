"""Trainer Phase 1B digest-bound approval and readiness tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from fastapi import HTTPException

from core.state.app import ImageAnnotation
import core.trainer.readiness as readiness_module
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    TrainingReadinessError,
    annotation_digest,
    approval_manifest_path,
    build_readiness_report,
    bulk_revoke_approvals,
    bulk_set_approvals,
    class_map_digest,
    content_record_path,
    revoke_approval,
    set_approval,
    write_content_record,
)
from gui.web.backend.api import trainer as trainer_api
from gui.web.backend.schemas import TrainingApprovalRequest, TrainingBulkApprovalRequest


class TrainerReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-trainer-ready-")
        self.root = Path(self.temp.name)
        self.rel = "images/sample.png"
        image = self.root / self.rel
        image.parent.mkdir(parents=True)
        Image.new("RGB", (12, 8), "white").save(image)
        self.labels = ["crack"]

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def reviewed_annotation() -> ImageAnnotation:
        return ImageAnnotation(
            boxes=[[1.0, 1.0, 8.0, 6.0]],
            labels=["crack"],
            box_needs_review=[False],
            box_review_status=["reviewed"],
        )

    def test_bulk_approval_writes_shared_manifest_once_and_preserves_explicit_gate(self):
        rel_paths = [self.rel]
        for index in range(1, 4):
            rel = f"images/sample-{index}.png"
            Image.new("RGB", (12, 8), "white").save(self.root / rel)
            rel_paths.append(rel)
        for rel in rel_paths:
            write_content_record(
                self.root,
                rel,
                self.reviewed_annotation(),
                self.labels,
            )

        before = build_readiness_report(
            self.root,
            rel_paths,
            self.labels,
            page_size=len(rel_paths),
        )
        self.assertEqual(before.approvable_images, 4)
        self.assertEqual(before.revokable_images, 0)
        self.assertEqual(before.eligible_images, 0)

        original_write = readiness_module._write_json_atomic
        with patch.object(
            readiness_module,
            "_write_json_atomic",
            wraps=original_write,
        ) as writer:
            affected = bulk_set_approvals(
                self.root,
                rel_paths,
                state=APPROVED_FOR_TRAINING,
                class_labels=self.labels,
                reviewer="bulk-reviewer",
            )

        self.assertEqual(affected, 4)
        # All unsplit image approvals share one canonical approval manifest.
        # Bulk review must therefore avoid four repeated manifest rewrites.
        self.assertEqual(writer.call_count, 1)

        approved = build_readiness_report(
            self.root,
            rel_paths,
            self.labels,
            page_size=len(rel_paths),
        )
        self.assertEqual(approved.approvable_images, 0)
        self.assertEqual(approved.revokable_images, 4)
        self.assertEqual(approved.eligible_images, 4)

        self.assertEqual(bulk_revoke_approvals(self.root, rel_paths), 4)
        revoked = build_readiness_report(
            self.root,
            rel_paths,
            self.labels,
            page_size=len(rel_paths),
        )
        self.assertEqual(revoked.approvable_images, 4)
        self.assertEqual(revoked.revokable_images, 0)
        self.assertEqual(revoked.eligible_images, 0)

    def test_bulk_approval_rolls_back_when_a_later_split_manifest_write_fails(self):
        rel_paths = ["train/images/a.png", "val/images/b.png"]
        for rel in rel_paths:
            image = self.root / rel
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 8), "white").save(image)
            write_content_record(
                self.root,
                rel,
                self.reviewed_annotation(),
                self.labels,
            )
        self.assertNotEqual(
            approval_manifest_path(self.root, rel_paths[0]),
            approval_manifest_path(self.root, rel_paths[1]),
        )

        original_write = readiness_module._write_json_atomic
        writes = 0

        def fail_second_manifest(path, value):
            nonlocal writes
            writes += 1
            if writes == 2:
                raise OSError("synthetic second-manifest failure")
            return original_write(path, value)

        with patch.object(
            readiness_module,
            "_write_json_atomic",
            side_effect=fail_second_manifest,
        ):
            with self.assertRaises(TrainingReadinessError):
                bulk_set_approvals(
                    self.root,
                    rel_paths,
                    state=APPROVED_FOR_TRAINING,
                    class_labels=self.labels,
                    reviewer="bulk-reviewer",
                )

        report = build_readiness_report(
            self.root,
            rel_paths,
            self.labels,
            page_size=2,
        )
        self.assertEqual(report.eligible_images, 0)
        self.assertEqual(report.revokable_images, 0)
        self.assertEqual(report.approvable_images, 2)

    def test_digests_are_deterministic_and_class_order_is_significant(self):
        annotation = self.reviewed_annotation()
        self.assertEqual(annotation_digest(annotation), annotation_digest(annotation))
        self.assertEqual(class_map_digest(["a", "b"]), class_map_digest(["a", "b"]))
        self.assertNotEqual(class_map_digest(["a", "b"]), class_map_digest(["b", "a"]))

    def test_explicit_approval_makes_current_canonical_output_eligible(self):
        annotation = self.reviewed_annotation()
        write_content_record(self.root, self.rel, annotation, self.labels)
        set_approval(
            self.root,
            self.rel,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="reviewer",
        )

        report = build_readiness_report(self.root, [self.rel], self.labels)
        self.assertEqual(report.eligible_images, 1)
        self.assertEqual(report.ineligible_images, 0)
        self.assertTrue(report.items[0].eligible)
        self.assertEqual(report.items[0].source_domain, "app_output")
        self.assertEqual(report.items[0].approval_state, APPROVED_FOR_TRAINING)

    def test_later_annotation_save_invalidates_digest_bound_approval(self):
        first = self.reviewed_annotation()
        write_content_record(self.root, self.rel, first, self.labels)
        set_approval(
            self.root,
            self.rel,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="reviewer",
        )
        changed = self.reviewed_annotation()
        changed.boxes = [[2.0, 1.0, 9.0, 6.0]]
        write_content_record(self.root, self.rel, changed, self.labels)

        item = build_readiness_report(self.root, [self.rel], self.labels).items[0]
        self.assertFalse(item.eligible)
        self.assertEqual(item.state, "invalidated")
        self.assertIn("annotations_changed", item.reason_codes)

    def test_live_class_map_change_invalidates_save_and_approval(self):
        write_content_record(self.root, self.rel, self.reviewed_annotation(), self.labels)
        set_approval(
            self.root,
            self.rel,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="reviewer",
        )
        item = build_readiness_report(self.root, [self.rel], ["fissure"]).items[0]
        self.assertFalse(item.eligible)
        self.assertIn("class_map_changed_since_save", item.reason_codes)
        self.assertIn("class_map_changed_since_approval", item.reason_codes)

    def test_confirmed_empty_is_durable_and_distinct_from_never_saved(self):
        empty = ImageAnnotation()
        write_content_record(self.root, self.rel, empty, self.labels)
        record = set_approval(
            self.root,
            self.rel,
            state=CONFIRMED_EMPTY,
            class_labels=self.labels,
            reviewer="reviewer",
        )
        self.assertEqual(record["state"], CONFIRMED_EMPTY)
        self.assertTrue(content_record_path(self.root, self.rel).is_file())
        self.assertTrue(approval_manifest_path(self.root, self.rel).is_file())

        item = build_readiness_report(self.root, [self.rel], self.labels).items[0]
        self.assertTrue(item.eligible)
        self.assertTrue(item.confirmed_empty)
        self.assertEqual(item.annotation_count, 0)

        other = self.root / "images/never-saved.png"
        Image.new("RGB", (4, 4), "white").save(other)
        never = build_readiness_report(
            self.root, ["images/never-saved.png"], self.labels
        )
        self.assertEqual(never.candidate_images, 0)
        self.assertEqual(never.items, ())

    def test_source_annotation_without_canonical_record_is_ineligible(self):
        source = self.root / "labels/sample.txt"
        source.parent.mkdir(parents=True)
        source.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        report = build_readiness_report(self.root, [self.rel], self.labels)
        self.assertEqual(report.candidate_images, 0)
        source_report = build_readiness_report(
            self.root,
            [self.rel],
            self.labels,
            annotation_source="source_dataset",
        )
        self.assertEqual(source_report.candidate_images, 1)
        self.assertEqual(source_report.items[0].source_domain, "source_dataset")

    def test_approval_enforces_empty_nonempty_and_review_invariants(self):
        write_content_record(self.root, self.rel, self.reviewed_annotation(), self.labels)
        with self.assertRaisesRegex(TrainingReadinessError, "confirmed empty"):
            set_approval(
                self.root,
                self.rel,
                state=CONFIRMED_EMPTY,
                class_labels=self.labels,
                reviewer="reviewer",
            )

        unresolved = self.reviewed_annotation()
        unresolved.box_review_status = ["not_reviewed"]
        write_content_record(self.root, self.rel, unresolved, self.labels)
        with self.assertRaisesRegex(TrainingReadinessError, "review status"):
            set_approval(
                self.root,
                self.rel,
                state=APPROVED_FOR_TRAINING,
                class_labels=self.labels,
                reviewer="reviewer",
            )

    def test_revoke_returns_to_ineligible_without_removing_content_record(self):
        write_content_record(self.root, self.rel, ImageAnnotation(), self.labels)
        set_approval(
            self.root,
            self.rel,
            state=CONFIRMED_EMPTY,
            class_labels=self.labels,
            reviewer="reviewer",
        )
        self.assertTrue(revoke_approval(self.root, self.rel))
        self.assertFalse(revoke_approval(self.root, self.rel))
        self.assertTrue(content_record_path(self.root, self.rel).is_file())
        report = build_readiness_report(self.root, [self.rel], self.labels)
        self.assertEqual(report.candidate_images, 0)

    def test_manifest_is_stable_sorted_json_and_leaves_no_temp_file(self):
        second_rel = "images/second.png"
        Image.new("RGB", (4, 4), "white").save(self.root / second_rel)
        for rel in (second_rel, self.rel):
            write_content_record(self.root, rel, ImageAnnotation(), self.labels)
            set_approval(
                self.root,
                rel,
                state=CONFIRMED_EMPTY,
                class_labels=self.labels,
                reviewer="reviewer",
            )
        path = approval_manifest_path(self.root, self.rel)
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(list(payload["approvals"]), sorted(payload["approvals"]))
        self.assertFalse(list(path.parent.glob("*.tmp")))


class TrainerReadinessApiTests(unittest.TestCase):
    def test_no_dataset_returns_empty_read_only_report(self):
        session = SimpleNamespace(
            is_loaded=lambda: False,
            dataset_path=None,
            images=[],
            labels=[],
        )
        with patch.object(trainer_api, "get_session", return_value=session):
            response = trainer_api.trainer_readiness()
        self.assertFalse(response.dataset_loaded)
        self.assertEqual(response.items, [])

    def test_bulk_api_requires_current_confirmed_count_and_never_silently_approves(self):
        with tempfile.TemporaryDirectory(prefix="ctl-trainer-bulk-api-") as temp:
            root = Path(temp)
            rel_paths = ["images/a.png", "images/b.png"]
            for rel in rel_paths:
                image = root / rel
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), "white").save(image)
                write_content_record(
                    root,
                    rel,
                    TrainerReadinessTests.reviewed_annotation(),
                    ["crack"],
                )
            session = SimpleNamespace(
                is_loaded=lambda: True,
                dataset_path=root,
                images=rel_paths,
                labels=["crack"],
            )

            with patch.object(trainer_api, "get_session", return_value=session):
                with self.assertRaises(HTTPException) as stale:
                    trainer_api.update_training_approvals_bulk(
                        TrainingBulkApprovalRequest(
                            action="approve",
                            expected_count=1,
                            confirmation=True,
                            reviewer="reviewer",
                        )
                    )
                self.assertEqual(stale.exception.status_code, 409)
                unchanged = build_readiness_report(root, rel_paths, ["crack"], page_size=2)
                self.assertEqual(unchanged.approved_images, 0)

                approved = trainer_api.update_training_approvals_bulk(
                    TrainingBulkApprovalRequest(
                        action="approve",
                        expected_count=2,
                        confirmation=True,
                        reviewer="reviewer",
                    )
                )
                self.assertEqual(approved.affected_count, 2)
                after_approve = build_readiness_report(root, rel_paths, ["crack"], page_size=2)
                self.assertEqual(after_approve.eligible_images, 2)

                revoked = trainer_api.update_training_approvals_bulk(
                    TrainingBulkApprovalRequest(
                        action="revoke",
                        expected_count=2,
                        confirmation=True,
                        reviewer="reviewer",
                    )
                )
                self.assertEqual(revoked.affected_count, 2)
                after_revoke = build_readiness_report(root, rel_paths, ["crack"], page_size=2)
                self.assertEqual(after_revoke.eligible_images, 0)

    def test_api_approval_and_revocation_return_current_item(self):
        with tempfile.TemporaryDirectory(prefix="ctl-trainer-api-") as temp:
            root = Path(temp)
            rel = "images/sample.png"
            image = root / rel
            image.parent.mkdir(parents=True)
            Image.new("RGB", (4, 4), "white").save(image)
            write_content_record(root, rel, ImageAnnotation(), ["crack"])
            session = SimpleNamespace(
                is_loaded=lambda: True,
                dataset_path=root,
                images=[rel],
                labels=["crack"],
            )
            with patch.object(trainer_api, "get_session", return_value=session):
                approved = trainer_api.update_training_approval(
                    0,
                    TrainingApprovalRequest(
                        state=CONFIRMED_EMPTY,
                        reviewer="reviewer",
                    ),
                )
                revoked = trainer_api.delete_training_approval(0)
            self.assertTrue(approved.item.eligible)
            self.assertTrue(approved.item.confirmed_empty)
            self.assertFalse(revoked.item.eligible)


if __name__ == "__main__":
    unittest.main()

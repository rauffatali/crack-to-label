"""Tests for train-only Human Loop feedback eligibility enforcement."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.domain import FeedbackOutcome, FeedbackRecord
from core.miirag.feedback_guard import FeedbackSplitGuard
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from core.miirag.service import HumanLoopService
from core.miirag.splits import DatasetSplitConfig, DatasetSplitManifest, save_split_manifest


class FeedbackSplitGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = DatasetSplitManifest(
            created_at=datetime(2026, 8, 8, tzinfo=timezone.utc),
            source_digest="digest-001",
            source_count=3,
            config=DatasetSplitConfig(train_fraction=1/3, validation_fraction=1/3, test_fraction=1/3, seed=42),
            train=("images/train.png",),
            validation=("images/val.png",),
            test=("images/test.png",),
        )
        self.guard = FeedbackSplitGuard.from_manifest(self.manifest)

    def _record(self, image_id: str, suffix: str) -> FeedbackRecord:
        now = datetime.now(timezone.utc)
        geometry = {"polygons": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}
        return FeedbackRecord(
            feedback_session_id=f"feedback-{suffix}",
            proposal_id=f"proposal-{suffix}",
            image_id=image_id,
            model_version="v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal=geometry,
            final_annotation=geometry,
            started_at=now,
            completed_at=now,
        )

    def test_roles_are_resolved_with_normalised_paths(self) -> None:
        self.assertEqual(self.guard.role_for("images\\train.png"), "train")
        self.assertEqual(self.guard.role_for("images/val.png"), "validation")
        self.assertEqual(self.guard.role_for("images/test.png"), "test")
        self.assertIsNone(self.guard.role_for("images/unknown.png"))

    def test_service_accepts_training_split_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            service = HumanLoopService(Path(tempdir) / "miirag", feedback_guard=self.guard)
            status = service.append_feedback(self._record("images/train.png", "train"))
            self.assertEqual(status.total_records, 1)
            self.assertEqual(len(service.feedback_store.records("v0")), 1)

    def test_service_rejects_validation_and_test_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            service = HumanLoopService(Path(tempdir) / "miirag", feedback_guard=self.guard)
            for image_id, role in (("images/val.png", "validation"), ("images/test.png", "test")):
                with self.subTest(role=role):
                    with self.assertRaisesRegex(ValueError, f"frozen baseline {role} split"):
                        service.append_feedback(self._record(image_id, role))
            self.assertEqual(service.feedback_store.records("v0"), [])

    def test_service_rejects_unknown_image(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            service = HumanLoopService(Path(tempdir) / "miirag", feedback_guard=self.guard)
            with self.assertRaisesRegex(ValueError, "not present in the frozen baseline split manifest"):
                service.append_feedback(self._record("images/unknown.png", "unknown"))
            self.assertEqual(service.feedback_store.records("v0"), [])

    def test_service_discovers_dataset_local_split_for_new_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir) / "output" / "miirag"
            save_split_manifest(root / "baseline_split.json", self.manifest)
            registry = ModelVersionRegistry(root / "models")
            registry.register(
                ModelVersionEntry(
                    version_id="v0",
                    model_family="yolo-segmentation",
                    adapter_id="ultralytics-yolo-segmentation",
                    checkpoint_path=str(root / "training" / "v0" / "weights" / "best.pt"),
                    parent_version=None,
                    created_at=datetime.now(timezone.utc),
                    status=ModelVersionStatus.ACTIVE,
                    metrics={},
                    metadata={"source_split_digest": self.manifest.source_digest},
                )
            )

            service = HumanLoopService(root)
            self.assertIsNotNone(service.feedback_guard)
            self.assertEqual(service.feedback_guard.source_digest, self.manifest.source_digest)
            self.assertTrue(service.feedback_image_eligible("images/train.png"))
            self.assertFalse(service.feedback_image_eligible("images/val.png"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

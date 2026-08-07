"""Unit tests for MIIRAG candidate-training orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.adapters import (
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
)
from core.miirag.feedback_split import build_feedback_split_manifest
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from core.miirag.store import FrozenFeedbackBatch
from core.miirag.training import CandidateTrainingCoordinator, CandidateTrainingSpec


class _FakeTrainingAdapter(TrainingAdapter):
    adapter_id = "fake-yolo-segmentation"

    def __init__(self) -> None:
        self.requests: list[TrainingRequest] = []

    def train(self, request: TrainingRequest) -> TrainingResult:
        self.requests.append(request)
        checkpoint = request.output_dir / request.run_id / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"candidate")
        return TrainingResult(
            adapter_id=self.adapter_id,
            run_id=request.run_id,
            base_model_version=request.base_model_version,
            candidate_checkpoint=checkpoint,
            metrics={"dice": 0.74},
            metadata={"epochs": request.epochs},
        )


class CandidateTrainingCoordinatorTests(unittest.TestCase):
    """Verify candidate training is gated by active model and feedback identity."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.now = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)
        self.model_registry = ModelVersionRegistry(self.root / "registry")
        self.parent = ModelVersionEntry(
            version_id="v0",
            model_family="yolo-segmentation",
            adapter_id="baseline",
            checkpoint_path=str(self.root / "v0.pt"),
            parent_version=None,
            created_at=self.now,
            status=ModelVersionStatus.ACTIVE,
        )
        self.model_registry.register(self.parent)
        self.adapter = _FakeTrainingAdapter()
        adapters = TrainingAdapterRegistry()
        adapters.register("yolo-segmentation", self.adapter)
        self.coordinator = CandidateTrainingCoordinator(adapters, self.model_registry)
        self.batch = FrozenFeedbackBatch(
            batch_id="batch-001",
            model_version="v0",
            created_at=self.now,
            feedback_session_ids=tuple(f"session-{index}" for index in range(10)),
            threshold=10,
            corrected_records=4,
        )
        self.feedback_split = build_feedback_split_manifest(self.batch, created_at=self.now)
        self.base_checkpoint = self.root / "v0.pt"
        self.base_checkpoint.write_bytes(b"baseline")
        self.data_config = self.root / "feedback.yaml"
        self.data_config.write_text("path: .\ntrain: train/images\nval: val/images\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _spec(self, **overrides) -> CandidateTrainingSpec:
        values = {
            "model_family": "yolo-segmentation",
            "candidate_version": "v1",
            "parent_version": "v0",
            "base_checkpoint": self.base_checkpoint,
            "data_config": self.data_config,
            "output_dir": self.root / "runs",
            "epochs": 30,
        }
        values.update(overrides)
        return CandidateTrainingSpec(**values)

    def test_training_registers_candidate_without_promoting_it(self) -> None:
        outcome = self.coordinator.train_candidate(
            self._spec(),
            self.batch,
            self.feedback_split,
            created_at=self.now,
        )

        self.assertEqual(len(self.adapter.requests), 1)
        self.assertEqual(self.adapter.requests[0].base_model_version, "v0")
        self.assertEqual(outcome.model_entry.status, ModelVersionStatus.CANDIDATE)
        self.assertEqual(outcome.model_entry.parent_version, "v0")
        self.assertEqual(outcome.model_entry.metrics["dice"], 0.74)
        self.assertEqual(outcome.model_entry.metadata["feedback_batch_id"], "batch-001")
        self.assertEqual(outcome.model_entry.metadata["feedback_train_count"], 8)
        self.assertEqual(outcome.model_entry.metadata["feedback_validation_count"], 2)
        self.assertEqual(self.model_registry.active("yolo-segmentation").version_id, "v0")
        self.assertEqual(self.model_registry.get("v1").status, ModelVersionStatus.CANDIDATE)

    def test_inactive_parent_blocks_training_before_adapter_call(self) -> None:
        self.model_registry.register(
            ModelVersionEntry(
                version_id="old-v0",
                model_family="yolo-segmentation",
                adapter_id="baseline",
                checkpoint_path=str(self.root / "old.pt"),
                parent_version=None,
                created_at=self.now,
                status=ModelVersionStatus.SUPERSEDED,
            )
        )
        wrong_batch = FrozenFeedbackBatch(
            batch_id="old-batch",
            model_version="old-v0",
            created_at=self.now,
            feedback_session_ids=self.batch.feedback_session_ids,
            threshold=10,
            corrected_records=4,
        )
        wrong_split = build_feedback_split_manifest(wrong_batch, created_at=self.now)
        with self.assertRaises(ValueError):
            self.coordinator.train_candidate(
                self._spec(parent_version="old-v0"),
                wrong_batch,
                wrong_split,
                created_at=self.now,
            )
        self.assertEqual(self.adapter.requests, [])

    def test_feedback_batch_must_match_parent_version(self) -> None:
        mismatched_batch = FrozenFeedbackBatch(
            batch_id=self.batch.batch_id,
            model_version="another-version",
            created_at=self.now,
            feedback_session_ids=self.batch.feedback_session_ids,
            threshold=self.batch.threshold,
            corrected_records=self.batch.corrected_records,
        )
        mismatched_split = build_feedback_split_manifest(mismatched_batch, created_at=self.now)
        with self.assertRaises(ValueError):
            self.coordinator.train_candidate(
                self._spec(),
                mismatched_batch,
                mismatched_split,
                created_at=self.now,
            )
        self.assertEqual(self.adapter.requests, [])

    def test_existing_candidate_version_is_rejected(self) -> None:
        self.model_registry.register(
            ModelVersionEntry(
                version_id="v1",
                model_family="yolo-segmentation",
                adapter_id="previous",
                checkpoint_path=str(self.root / "existing.pt"),
                parent_version="v0",
                created_at=self.now,
                status=ModelVersionStatus.CANDIDATE,
            )
        )
        with self.assertRaises(ValueError):
            self.coordinator.train_candidate(
                self._spec(),
                self.batch,
                self.feedback_split,
                created_at=self.now,
            )
        self.assertEqual(self.adapter.requests, [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

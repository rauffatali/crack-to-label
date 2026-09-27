"""Unit tests for MIIRAG feedback-batch train/validation manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.feedback_split import (
    FeedbackSplitConfig,
    build_feedback_split_manifest,
    load_feedback_split_manifest,
    save_feedback_split_manifest,
)
from core.miirag.store import FrozenFeedbackBatch


class FeedbackSplitManifestTests(unittest.TestCase):
    """Verify deterministic and protected feedback train/validation assignments."""

    def setUp(self) -> None:
        self.created_at = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)
        self.batch = FrozenFeedbackBatch(
            batch_id="batch-001",
            model_version="yolo11-seg-v0",
            created_at=self.created_at,
            feedback_session_ids=tuple(f"session-{index:03d}" for index in range(10)),
            threshold=10,
            corrected_records=4,
        )

    def test_default_split_is_eighty_twenty_for_ten_records(self) -> None:
        manifest = build_feedback_split_manifest(self.batch, created_at=self.created_at)
        self.assertEqual(len(manifest.train_session_ids), 8)
        self.assertEqual(len(manifest.validation_session_ids), 2)
        self.assertFalse(set(manifest.train_session_ids) & set(manifest.validation_session_ids))
        self.assertEqual(
            set(manifest.train_session_ids) | set(manifest.validation_session_ids),
            set(self.batch.feedback_session_ids),
        )

    def test_same_seed_produces_same_assignment(self) -> None:
        config = FeedbackSplitConfig(seed=99)
        first = build_feedback_split_manifest(self.batch, config, created_at=self.created_at)
        second = build_feedback_split_manifest(self.batch, config, created_at=self.created_at)
        self.assertEqual(first.train_session_ids, second.train_session_ids)
        self.assertEqual(first.validation_session_ids, second.validation_session_ids)

    def test_invalid_fractions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FeedbackSplitConfig(train_fraction=0.9, validation_fraction=0.2)

    def test_at_least_two_records_are_required(self) -> None:
        tiny = FrozenFeedbackBatch(
            batch_id="tiny",
            model_version="v0",
            created_at=self.created_at,
            feedback_session_ids=("one",),
            threshold=1,
            corrected_records=1,
        )
        with self.assertRaises(ValueError):
            build_feedback_split_manifest(tiny)

    def test_manifest_detects_changed_batch_membership(self) -> None:
        manifest = build_feedback_split_manifest(self.batch, created_at=self.created_at)
        changed = FrozenFeedbackBatch(
            batch_id=self.batch.batch_id,
            model_version=self.batch.model_version,
            created_at=self.batch.created_at,
            feedback_session_ids=self.batch.feedback_session_ids[:-1] + ("different",),
            threshold=self.batch.threshold,
            corrected_records=self.batch.corrected_records,
        )
        with self.assertRaises(ValueError):
            manifest.verify_batch(changed)

    def test_manifest_round_trip_and_overwrite_protection(self) -> None:
        manifest = build_feedback_split_manifest(self.batch, created_at=self.created_at)
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "feedback-split.json"
            save_feedback_split_manifest(path, manifest)
            restored = load_feedback_split_manifest(path)
            self.assertEqual(restored, manifest)
            restored.verify_batch(self.batch)
            with self.assertRaises(FileExistsError):
                save_feedback_split_manifest(path, manifest)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

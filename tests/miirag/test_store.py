"""Unit tests for MIIRAG local feedback persistence and threshold freezing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag import FeedbackOutcome, FeedbackRecord, FeedbackStore, HumanLoopConfig


class FeedbackStoreTests(unittest.TestCase):
    """Exercise append-only persistence and versioned threshold batches."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.store = FeedbackStore(self.root)
        self.started = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _record(
        self,
        index: int,
        outcome: FeedbackOutcome,
        *,
        model_version: str = "yolo11-seg-v0",
    ) -> FeedbackRecord:
        final = None if outcome is FeedbackOutcome.REJECTED else {"polygons": [[[index, 0], [index + 1, 1], [index + 2, 0]]]}
        return FeedbackRecord(
            feedback_session_id=f"session-{index:03d}",
            proposal_id=f"proposal-{index:03d}",
            image_id=f"images/road-{index:03d}.jpg",
            model_version=model_version,
            outcome=outcome,
            initial_proposal={"polygons": [[[index, 0], [index + 1, 2], [index + 2, 0]]]},
            final_annotation=final,
            started_at=self.started + timedelta(minutes=index),
            completed_at=self.started + timedelta(minutes=index, seconds=15),
            edit_count=0 if outcome is FeedbackOutcome.ACCEPTED else 2,
        )

    def test_append_and_reload_record(self) -> None:
        source = self._record(1, FeedbackOutcome.CORRECTED)
        self.store.append(source)

        loaded = self.store.records(source.model_version)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].feedback_session_id, source.feedback_session_id)
        self.assertEqual(loaded[0].outcome, FeedbackOutcome.CORRECTED)

    def test_duplicate_session_id_is_rejected(self) -> None:
        record = self._record(1, FeedbackOutcome.ACCEPTED)
        self.store.append(record)
        with self.assertRaises(ValueError):
            self.store.append(record)

    def test_pools_are_separated_by_model_version(self) -> None:
        self.store.append(self._record(1, FeedbackOutcome.ACCEPTED, model_version="v0"))
        self.store.append(self._record(2, FeedbackOutcome.CORRECTED, model_version="v1"))

        self.assertEqual(len(self.store.records("v0")), 1)
        self.assertEqual(len(self.store.records("v1")), 1)
        self.assertEqual(self.store.records("v0")[0].model_version, "v0")
        self.assertEqual(self.store.records("v1")[0].model_version, "v1")

    def test_status_counts_rejected_records_as_negative_feedback(self) -> None:
        config = HumanLoopConfig(enabled=True, threshold=3, minimum_corrected=1)
        self.store.append(self._record(1, FeedbackOutcome.ACCEPTED))
        self.store.append(self._record(2, FeedbackOutcome.REJECTED))
        self.store.append(self._record(3, FeedbackOutcome.CORRECTED))

        status = self.store.status("yolo11-seg-v0", config)
        self.assertEqual(status.total_records, 3)
        self.assertEqual(status.eligible_records, 3)
        self.assertEqual(status.corrected_records, 1)
        self.assertTrue(status.ready)

    def test_disabled_loop_never_reports_ready(self) -> None:
        config = HumanLoopConfig(enabled=False, threshold=1, minimum_corrected=0)
        self.store.append(self._record(1, FeedbackOutcome.ACCEPTED))
        self.assertFalse(self.store.status("yolo11-seg-v0", config).ready)

    def test_freeze_batch_reserves_records_once(self) -> None:
        config = HumanLoopConfig(enabled=True, threshold=3, minimum_corrected=1)
        outcomes = [
            FeedbackOutcome.ACCEPTED,
            FeedbackOutcome.CORRECTED,
            FeedbackOutcome.ACCEPTED,
            FeedbackOutcome.REDRAWN,
        ]
        for index, outcome in enumerate(outcomes, start=1):
            self.store.append(self._record(index, outcome))

        batch = self.store.freeze_batch(
            "yolo11-seg-v0",
            config,
            batch_id="batch-001",
            created_at=self.started,
        )
        self.assertEqual(batch.threshold, 3)
        self.assertEqual(len(batch.feedback_session_ids), 3)
        self.assertGreaterEqual(batch.corrected_records, 1)

        remaining = self.store.available_records("yolo11-seg-v0")
        self.assertEqual(len(remaining), 1)
        self.assertNotIn(remaining[0].feedback_session_id, batch.feedback_session_ids)

        batches = self.store.frozen_batches("yolo11-seg-v0")
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].feedback_session_ids, batch.feedback_session_ids)

    def test_freeze_requires_threshold_and_minimum_corrections(self) -> None:
        config = HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=1)
        self.store.append(self._record(1, FeedbackOutcome.ACCEPTED))
        self.store.append(self._record(2, FeedbackOutcome.ACCEPTED))

        status = self.store.status("yolo11-seg-v0", config)
        self.assertEqual(status.eligible_records, 2)
        self.assertEqual(status.corrected_records, 0)
        self.assertFalse(status.ready)
        with self.assertRaises(ValueError):
            self.store.freeze_batch("yolo11-seg-v0", config, batch_id="not-ready")

    def test_freeze_prioritises_corrections_when_needed(self) -> None:
        config = HumanLoopConfig(enabled=True, threshold=3, minimum_corrected=2)
        self.store.append(self._record(1, FeedbackOutcome.ACCEPTED))
        self.store.append(self._record(2, FeedbackOutcome.ACCEPTED))
        self.store.append(self._record(3, FeedbackOutcome.CORRECTED))
        self.store.append(self._record(4, FeedbackOutcome.REDRAWN))

        batch = self.store.freeze_batch(
            "yolo11-seg-v0",
            config,
            batch_id="correction-priority",
            created_at=self.started,
        )
        selected = {
            record.feedback_session_id: record
            for record in self.store.records("yolo11-seg-v0")
            if record.feedback_session_id in batch.feedback_session_ids
        }
        correction_count = sum(record.outcome.is_correction for record in selected.values())
        self.assertEqual(len(selected), 3)
        self.assertGreaterEqual(correction_count, 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

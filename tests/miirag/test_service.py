"""Unit tests for the MIIRAG application-facing service layer."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from core.miirag import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from core.miirag.service import DEFAULT_TRAINING_MODEL_FAMILY, HumanLoopService


class HumanLoopServiceTests(unittest.TestCase):
    """Verify configuration, capability gating, and feedback orchestration."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.service = HumanLoopService(self.root)
        self.started = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _record(self, index: int, outcome: FeedbackOutcome) -> FeedbackRecord:
        final = None if outcome is FeedbackOutcome.REJECTED else {"polygons": [[[0, 0], [1, 2], [2, 0]]]}
        return FeedbackRecord(
            feedback_session_id=f"session-{index}",
            proposal_id=f"proposal-{index}",
            image_id=f"images/{index}.jpg",
            model_version="yolo11-seg-v0",
            outcome=outcome,
            initial_proposal={"polygons": [[[0, 0], [1, 1], [2, 0]]]},
            final_annotation=final,
            started_at=self.started + timedelta(minutes=index),
            completed_at=self.started + timedelta(minutes=index, seconds=10),
        )

    def test_defaults_are_loaded_without_creating_config_file(self) -> None:
        config = self.service.load_config()
        self.assertEqual(config, HumanLoopConfig())
        self.assertFalse(self.service.config_path.exists())

    def test_saved_config_round_trip(self) -> None:
        source = HumanLoopConfig(
            enabled=True,
            threshold=3,
            minimum_corrected=1,
            manual_promotion=True,
        )
        self.service.save_config(source)
        restored = HumanLoopService(self.root).load_config()
        self.assertEqual(restored, source)

    def test_default_capabilities_register_only_first_training_family(self) -> None:
        payload = self.service.capabilities()
        self.assertTrue(payload["human_loop_available"])
        self.assertEqual(payload["supported_training_families"], [DEFAULT_TRAINING_MODEL_FAMILY])
        self.assertEqual(
            payload["adapters"][DEFAULT_TRAINING_MODEL_FAMILY],
            "ultralytics-yolo-segmentation",
        )

    def test_append_feedback_returns_updated_threshold_status(self) -> None:
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=1))
        first = self.service.append_feedback(self._record(1, FeedbackOutcome.ACCEPTED))
        self.assertFalse(first.ready)
        second = self.service.append_feedback(self._record(2, FeedbackOutcome.CORRECTED))
        self.assertTrue(second.ready)
        self.assertEqual(second.eligible_records, 2)

    def test_append_feedback_rejects_records_after_target_is_closed(self) -> None:
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0))
        first = self.service.append_feedback(self._record(1, FeedbackOutcome.ACCEPTED))

        self.assertTrue(first.ready)
        with self.assertRaisesRegex(ValueError, "feedback target is already reached"):
            self.service.append_feedback(self._record(2, FeedbackOutcome.ACCEPTED))
        self.assertEqual(len(self.service.feedback_store.records("yolo11-seg-v0")), 1)

    def test_append_feedback_if_open_uses_explicit_campaign_configuration(self) -> None:
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=5, minimum_corrected=0))
        campaign_config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)

        first_status, first_appended = self.service.append_feedback_if_open(
            self._record(1, FeedbackOutcome.ACCEPTED),
            config=campaign_config,
        )
        second_status, second_appended = self.service.append_feedback_if_open(
            self._record(2, FeedbackOutcome.ACCEPTED),
            config=campaign_config,
        )

        self.assertTrue(first_appended)
        self.assertTrue(first_status.ready)
        self.assertFalse(second_appended)
        self.assertTrue(second_status.ready)
        self.assertEqual(len(self.service.feedback_store.records("yolo11-seg-v0")), 1)

    def test_freeze_uses_persisted_configuration(self) -> None:
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=1))
        self.service.append_feedback(self._record(1, FeedbackOutcome.ACCEPTED))
        self.service.append_feedback(self._record(2, FeedbackOutcome.CORRECTED))

        batch = self.service.freeze_feedback_batch("yolo11-seg-v0", batch_id="batch-001")
        self.assertEqual(len(batch.feedback_session_ids), 2)
        self.assertFalse(self.service.feedback_status("yolo11-seg-v0").ready)

    def test_cancelled_campaign_feedback_is_audit_only_and_cannot_be_frozen(self) -> None:
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=0))
        campaign_id = "campaign-cancelled"
        for index in (1, 2):
            self.service.feedback_store.append(
                replace(
                    self._record(index, FeedbackOutcome.ACCEPTED),
                    campaign_id=campaign_id,
                    dataset_id="dataset-a",
                )
            )

        before = self.service.feedback_status("yolo11-seg-v0")
        self.assertTrue(before.ready)
        self.assertEqual(before.eligible_records, 2)

        cancellation_dir = self.root / "campaign_cancellations"
        cancellation_dir.mkdir(parents=True)
        (cancellation_dir / f"{campaign_id}.json").write_text(
            json.dumps({"schema_version": 1, "campaign_id": campaign_id}) + "\n",
            encoding="utf-8",
        )

        after = self.service.feedback_status("yolo11-seg-v0")
        self.assertFalse(after.ready)
        self.assertEqual(after.available_records, 0)
        self.assertEqual(after.eligible_records, 0)
        self.assertEqual(len(self.service.feedback_store.records("yolo11-seg-v0")), 2)
        with self.assertRaisesRegex(ValueError, "Feedback threshold is not ready"):
            self.service.freeze_feedback_batch("yolo11-seg-v0", batch_id="cancelled-must-not-freeze")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

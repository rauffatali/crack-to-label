"""Unit tests for MIIRAG feedback-domain contracts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

from core.miirag import FeedbackOutcome, FeedbackRecord, HumanLoopConfig


class HumanLoopConfigTests(unittest.TestCase):
    """Validate threshold and outcome configuration semantics."""

    def test_default_configuration_matches_mvp_policy(self) -> None:
        config = HumanLoopConfig()
        self.assertFalse(config.enabled)
        self.assertEqual(config.threshold, 50)
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.ACCEPTED))
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.CORRECTED))
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.REDRAWN))
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.REJECTED))
        self.assertTrue(config.manual_promotion)

    def test_configuration_round_trip_preserves_values(self) -> None:
        source = HumanLoopConfig(
            enabled=True,
            threshold=75,
            eligible_outcomes=frozenset({FeedbackOutcome.CORRECTED, FeedbackOutcome.REDRAWN}),
            minimum_corrected=10,
            manual_promotion=False,
        )
        restored = HumanLoopConfig.from_dict(source.to_dict())
        self.assertEqual(restored, source)

    def test_invalid_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HumanLoopConfig(threshold=0)

    def test_minimum_corrected_cannot_exceed_threshold(self) -> None:
        with self.assertRaises(ValueError):
            HumanLoopConfig(threshold=5, minimum_corrected=6)


class FeedbackRecordTests(unittest.TestCase):
    """Validate completed feedback-session records and serialisation."""

    def _record(self, outcome: FeedbackOutcome = FeedbackOutcome.CORRECTED) -> FeedbackRecord:
        started = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)
        final = None if outcome is FeedbackOutcome.REJECTED else {"polygons": [[[1, 2], [3, 4], [5, 6]]]}
        return FeedbackRecord(
            feedback_session_id="session-001",
            proposal_id="proposal-001",
            image_id="images/road-001.jpg",
            model_version="yolo11-seg-v0",
            outcome=outcome,
            initial_proposal={"polygons": [[[0, 0], [3, 4], [5, 6]]], "score": 0.81},
            final_annotation=final,
            started_at=started,
            completed_at=started + timedelta(seconds=42.5),
            edit_count=3,
            interaction_rounds=2,
            annotator_id="annotator-01",
            metadata={"dataset": "feedback-batch-a"},
        )

    def test_duration_and_training_eligibility(self) -> None:
        record = self._record()
        self.assertEqual(record.duration_seconds, 42.5)
        self.assertTrue(record.is_training_eligible(HumanLoopConfig()))

    def test_rejected_record_can_have_no_final_annotation(self) -> None:
        record = self._record(FeedbackOutcome.REJECTED)
        self.assertIsNone(record.final_annotation)
        self.assertTrue(record.is_training_eligible(HumanLoopConfig()))
        self.assertEqual(record.training_annotation["polygons"], [])
        self.assertEqual(record.training_annotation["boxes"], [])
        self.assertNotEqual(record.training_annotation, record.initial_proposal)

    def test_rejected_is_mandatory_when_loading_legacy_settings(self) -> None:
        config = HumanLoopConfig.from_dict(
            {
                "enabled": True,
                "threshold": 2,
                "eligible_outcomes": ["accepted", "corrected", "redrawn"],
                "minimum_corrected": 0,
            }
        )
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.REJECTED))

    def test_rejected_preserves_retained_human_annotation_as_training_target(self) -> None:
        record = self._record(FeedbackOutcome.REJECTED)
        retained = {"boxes": [], "polygons": [[[20, 20], [30, 20], [25, 30]]]}
        record = FeedbackRecord.from_dict(
            {
                **record.to_dict(),
                "final_annotation": retained,
            }
        )
        self.assertEqual(record.training_annotation, retained)
        self.assertNotEqual(record.training_annotation, record.initial_proposal)

    def test_legacy_rejected_recovers_preexisting_annotation_from_metadata(self) -> None:
        record = self._record(FeedbackOutcome.REJECTED)
        retained = {"boxes": [], "polygons": [[[20, 20], [30, 20], [25, 30]]]}
        record = FeedbackRecord.from_dict(
            {
                **record.to_dict(),
                "metadata": {"before_annotation": retained},
            }
        )
        self.assertEqual(record.training_annotation, retained)

    def test_accepted_empty_prediction_is_valid_negative_training_example(self) -> None:
        started = datetime.now(timezone.utc)
        record = FeedbackRecord(
            feedback_session_id="negative-review",
            proposal_id="empty-proposal",
            image_id="images/negative.jpg",
            model_version="v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={"boxes": [], "polygons": []},
            final_annotation={"boxes": [], "polygons": []},
            started_at=started,
            completed_at=started,
        )
        self.assertTrue(record.is_training_eligible(HumanLoopConfig()))

    def test_box_only_review_is_recorded_but_not_segmentation_training_eligible(self) -> None:
        started = datetime.now(timezone.utc)
        record = FeedbackRecord(
            feedback_session_id="box-only-review",
            proposal_id="empty-proposal",
            image_id="images/missed.jpg",
            model_version="v0",
            outcome=FeedbackOutcome.REDRAWN,
            initial_proposal={"boxes": [], "polygons": []},
            final_annotation={"boxes": [[10, 10, 30, 30]], "polygons": []},
            started_at=started,
            completed_at=started,
        )
        self.assertFalse(record.is_training_eligible(HumanLoopConfig()))

    def test_non_rejected_record_requires_final_annotation(self) -> None:
        started = datetime.now(timezone.utc)
        with self.assertRaises(ValueError):
            FeedbackRecord(
                feedback_session_id="session",
                proposal_id="proposal",
                image_id="image.jpg",
                model_version="v0",
                outcome=FeedbackOutcome.ACCEPTED,
                initial_proposal={},
                final_annotation=None,
                started_at=started,
                completed_at=started,
            )

    def test_record_round_trip_preserves_semantics(self) -> None:
        source = self._record(FeedbackOutcome.REDRAWN)
        restored = FeedbackRecord.from_dict(source.to_dict())
        self.assertEqual(restored.feedback_session_id, source.feedback_session_id)
        self.assertEqual(restored.proposal_id, source.proposal_id)
        self.assertEqual(restored.outcome, source.outcome)
        self.assertEqual(restored.initial_proposal, source.initial_proposal)
        self.assertEqual(restored.final_annotation, source.final_annotation)
        self.assertEqual(restored.duration_seconds, source.duration_seconds)
        self.assertEqual(restored.metadata, source.metadata)

    def test_negative_edit_count_is_rejected(self) -> None:
        source = self._record()
        with self.assertRaises(ValueError):
            FeedbackRecord(
                feedback_session_id=source.feedback_session_id,
                proposal_id=source.proposal_id,
                image_id=source.image_id,
                model_version=source.model_version,
                outcome=source.outcome,
                initial_proposal=source.initial_proposal,
                final_annotation=source.final_annotation,
                started_at=source.started_at,
                completed_at=source.completed_at,
                edit_count=-1,
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

"""Unit tests for backend-only pending proposal capture and outcome inference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.domain import FeedbackOutcome
from core.miirag.proposals import (
    AnnotationSnapshot,
    PendingProposal,
    PendingProposalStore,
    infer_feedback_outcome,
)


class PendingProposalStoreTests(unittest.TestCase):
    """Verify unresolved proposal persistence without frontend identifiers."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.store = PendingProposalStore(self.root)
        self.now = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _proposal(self, proposal_id: str = "proposal-1") -> PendingProposal:
        return PendingProposal.create(
            image_id="images/road-001.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot.from_geometry(
                polygons=[[[10, 10], [20, 10], [20, 20], [10, 20]]],
                polygon_labels=["crack"],
            ),
            proposal_id=proposal_id,
            feedback_session_id=f"feedback-{proposal_id}",
        )

    def test_put_get_and_pop_round_trip(self) -> None:
        proposal = self._proposal()
        self.assertIsNone(self.store.put(proposal))
        self.assertEqual(self.store.get(proposal.image_id), proposal)
        self.assertEqual(self.store.pop(proposal.image_id), proposal)
        self.assertIsNone(self.store.get(proposal.image_id))

    def test_new_prediction_replaces_only_pending_proposal_for_image(self) -> None:
        first = self._proposal("proposal-1")
        second = self._proposal("proposal-2")
        self.store.put(first)
        replaced = self.store.put(second)
        self.assertEqual(replaced, first)
        self.assertEqual(self.store.get(first.image_id), second)

    def test_empty_prediction_is_a_valid_pending_review(self) -> None:
        proposal = PendingProposal.create(
            image_id="images/road-002.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot(),
        )
        self.store.put(proposal)
        self.assertTrue(self.store.get(proposal.image_id).initial_proposal.is_empty)

    def test_clear_removes_only_unresolved_proposals(self) -> None:
        self.store.put(self._proposal("proposal-1"))
        self.store.put(PendingProposal.create(
            image_id="images/road-002.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot(),
        ))
        self.assertEqual(self.store.clear(), 2)
        self.assertIsNone(self.store.get("images/road-001.jpg"))
        self.assertIsNone(self.store.get("images/road-002.jpg"))


class OutcomeInferenceTests(unittest.TestCase):
    """Verify conservative image-session outcome classification."""

    def setUp(self) -> None:
        self.now = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)
        self.before = AnnotationSnapshot.from_geometry(
            polygons=[[[0, 0], [5, 0], [5, 5], [0, 5]]],
            polygon_labels=["existing"],
        )
        self.proposal_geometry = [[[10, 10], [20, 10], [20, 20], [10, 20]]]
        self.pending = PendingProposal.create(
            image_id="images/road-001.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=self.before,
            initial_proposal=AnnotationSnapshot.from_geometry(
                polygons=self.proposal_geometry,
                polygon_labels=["crack"],
            ),
            proposal_id="proposal-1",
            feedback_session_id="feedback-1",
        )

    def test_accepted_when_final_equals_before_plus_proposal(self) -> None:
        final = AnnotationSnapshot.from_geometry(
            polygons=[
                [[0, 0], [5, 0], [5, 5], [0, 5]],
                *self.proposal_geometry,
            ],
            polygon_labels=["existing", "crack"],
        )
        result = infer_feedback_outcome(self.pending, final)
        self.assertEqual(result.outcome, FeedbackOutcome.ACCEPTED)

    def test_rejected_when_final_returns_to_before_state(self) -> None:
        result = infer_feedback_outcome(self.pending, self.before)
        self.assertEqual(result.outcome, FeedbackOutcome.REJECTED)

    def test_corrected_when_final_overlaps_but_changes_proposal(self) -> None:
        final = AnnotationSnapshot.from_geometry(
            polygons=[
                [[0, 0], [5, 0], [5, 5], [0, 5]],
                [[11, 10], [22, 10], [22, 20], [11, 20]],
            ],
            polygon_labels=["existing", "crack"],
        )
        result = infer_feedback_outcome(self.pending, final)
        self.assertEqual(result.outcome, FeedbackOutcome.CORRECTED)

    def test_redrawn_when_replacement_does_not_overlap_proposal(self) -> None:
        final = AnnotationSnapshot.from_geometry(
            polygons=[
                [[0, 0], [5, 0], [5, 5], [0, 5]],
                [[50, 50], [60, 50], [60, 60], [50, 60]],
            ],
            polygon_labels=["existing", "crack"],
        )
        result = infer_feedback_outcome(self.pending, final)
        self.assertEqual(result.outcome, FeedbackOutcome.REDRAWN)

    def test_coordinate_tolerance_keeps_small_rounding_changes_accepted(self) -> None:
        final = AnnotationSnapshot.from_geometry(
            polygons=[
                [[0, 0], [5, 0], [5, 5], [0, 5]],
                [[10.4, 10], [20, 10.3], [20.2, 20], [10, 20.2]],
            ],
            polygon_labels=["existing", "crack"],
        )
        result = infer_feedback_outcome(self.pending, final, coordinate_tolerance=0.5)
        self.assertEqual(result.outcome, FeedbackOutcome.ACCEPTED)

    def test_box_proposals_are_supported_when_no_polygons_exist(self) -> None:
        pending = PendingProposal.create(
            image_id="image.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot.from_geometry(
                boxes=[[10, 10, 20, 20]],
                box_labels=["pothole"],
            ),
            proposal_id="box-1",
            feedback_session_id="box-feedback-1",
        )
        corrected = AnnotationSnapshot.from_geometry(
            boxes=[[11, 10, 23, 20]],
            box_labels=["pothole"],
        )
        self.assertEqual(
            infer_feedback_outcome(pending, corrected).outcome,
            FeedbackOutcome.CORRECTED,
        )

    def test_empty_prediction_unchanged_is_accepted(self) -> None:
        pending = PendingProposal.create(
            image_id="negative.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot(),
        )
        result = infer_feedback_outcome(pending, AnnotationSnapshot())
        self.assertEqual(result.outcome, FeedbackOutcome.ACCEPTED)

    def test_empty_prediction_then_human_draws_missed_crack_is_redrawn(self) -> None:
        pending = PendingProposal.create(
            image_id="miss.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot(),
        )
        final = AnnotationSnapshot.from_geometry(
            polygons=[[[30, 30], [60, 30], [60, 42], [30, 42]]],
            polygon_labels=["crack"],
        )
        result = infer_feedback_outcome(pending, final)
        self.assertEqual(result.outcome, FeedbackOutcome.REDRAWN)
        self.assertIn("predicted no geometry", result.reason)

    def test_empty_prediction_then_human_draws_box_is_still_recorded_as_redrawn(self) -> None:
        pending = PendingProposal.create(
            image_id="miss-box.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot(),
        )
        final = AnnotationSnapshot.from_geometry(
            boxes=[[30, 30, 60, 42]],
            box_labels=["crack"],
        )
        self.assertEqual(infer_feedback_outcome(pending, final).outcome, FeedbackOutcome.REDRAWN)

    def test_segmentation_box_edit_is_not_hidden_by_unchanged_polygon(self) -> None:
        pending = PendingProposal.create(
            image_id="seg.jpg",
            model_version="v0",
            created_at=self.now,
            before_annotation=AnnotationSnapshot(),
            initial_proposal=AnnotationSnapshot.from_geometry(
                boxes=[[10, 10, 20, 20]],
                box_labels=["crack"],
                polygons=[[[10, 10], [20, 10], [20, 20], [10, 20]]],
                polygon_labels=["crack"],
            ),
        )
        final = AnnotationSnapshot.from_geometry(
            boxes=[[8, 8, 24, 24]],
            box_labels=["crack"],
            polygons=[[[10, 10], [20, 10], [20, 20], [10, 20]]],
            polygon_labels=["crack"],
        )
        result = infer_feedback_outcome(pending, final)
        self.assertEqual(result.outcome, FeedbackOutcome.CORRECTED)

    def test_invalid_overlap_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            infer_feedback_outcome(self.pending, self.before, overlap_threshold=1.1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

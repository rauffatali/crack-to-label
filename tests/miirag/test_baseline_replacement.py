"""Behavioral regression tests for replacing an active Human Loop baseline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import tempfile
import unittest

from core.miirag.campaigns import COMPLETED, ReviewCampaignStore
from core.miirag.domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.proposals import AnnotationSnapshot, PendingProposal, PendingProposalStore
from core.miirag.review_session import load_active_review_session, start_review_session
from core.miirag.service import HumanLoopService


class BaselineReplacementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        self.dataset.mkdir(parents=True)
        self.service = HumanLoopService(self.dataset / "output" / "miirag")
        self.service.save_config(HumanLoopConfig(enabled=True, threshold=10, minimum_corrected=0))
        self.old_checkpoint = self.dataset / "old.pt"
        self.new_checkpoint = self.dataset / "new.pt"
        self.old_checkpoint.write_bytes(b"old-checkpoint")
        self.new_checkpoint.write_bytes(b"new-checkpoint")
        self.now = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id="trainer-old-v0",
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(self.old_checkpoint),
                parent_version=None,
                created_at=self.now,
                status=ModelVersionStatus.ACTIVE,
                metadata={"baseline": True, "trainer_run_id": "train-run-old"},
            )
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _replacement(self) -> ModelVersionEntry:
        return ModelVersionEntry(
            version_id="trainer-new-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(self.new_checkpoint),
            parent_version=None,
            created_at=self.now + timedelta(minutes=5),
            status=ModelVersionStatus.CANDIDATE,
            metadata={
                "baseline": True,
                "role": "baseline",
                "trainer_run_id": "train-run-new",
                "replaces_baseline": "trainer-old-v0",
            },
        )

    def _start_review_context(self):
        campaign = ReviewCampaignStore(self.service.root).start(
            model_version="trainer-old-v0",
            model_family="yolo-segmentation",
            feedback_target=10,
            minimum_corrected=0,
            eligible_outcomes=("accepted", "corrected", "redrawn"),
            class_names=("crack",),
            dataset_path=self.dataset,
            annotation_format="polygon",
        )
        start_review_session(
            self.service.root,
            dataset_path=self.dataset,
            dataset_id=campaign.datasets[0].dataset_id,
            campaign_id=campaign.campaign_id,
            model_version="trainer-old-v0",
            feedback_target=10,
            starting_feedback_count=0,
        )
        return campaign

    def test_replacement_closes_review_archives_campaign_and_switches_active_model(self) -> None:
        campaign = self._start_review_context()
        pending_store = PendingProposalStore(self.service.root / "proposals")
        pending_store.put(
            PendingProposal.create(
                image_id="image-1.jpg",
                model_version="trainer-old-v0",
                created_at=self.now,
                before_annotation=AnnotationSnapshot(),
                initial_proposal=AnnotationSnapshot.from_geometry(
                    polygons=[[[1, 1], [5, 1], [5, 5], [1, 5]]],
                    polygon_labels=["crack"],
                ),
            )
        )

        started = self.now
        old_feedback = FeedbackRecord(
            feedback_session_id="feedback-old",
            proposal_id="proposal-old",
            image_id="image-old.jpg",
            model_version="trainer-old-v0",
            outcome=FeedbackOutcome.CORRECTED,
            initial_proposal={"polygons": [[[1, 1], [4, 1], [4, 4], [1, 4]]]},
            final_annotation={"polygons": [[[1, 1], [5, 1], [5, 5], [1, 5]]], "polygon_labels": ["crack"]},
            started_at=started,
            completed_at=started + timedelta(seconds=10),
        )
        self.service.feedback_store.append(old_feedback)

        replaced = self.service.replace_active_baseline(self._replacement())

        self.assertEqual(replaced.version_id, "trainer-new-v0")
        self.assertEqual(replaced.status, ModelVersionStatus.ACTIVE)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "trainer-new-v0")
        self.assertEqual(self.service.model_registry.get("trainer-old-v0").status, ModelVersionStatus.SUPERSEDED)
        event = self.service.model_registry.history()[-1]
        self.assertEqual(event.action, "promote")
        self.assertEqual(event.version_id, "trainer-new-v0")
        self.assertEqual(event.previous_active, "trainer-old-v0")

        self.assertIsNone(ReviewCampaignStore(self.service.root).active())
        archived = json.loads((self.service.root / "campaigns" / f"{campaign.campaign_id}.json").read_text(encoding="utf-8"))
        self.assertEqual(archived["status"], COMPLETED)
        self.assertIsNone(load_active_review_session(self.service.root))
        self.assertIsNone(pending_store.get("image-1.jpg"))
        self.assertEqual(len(self.service.feedback_store.records("trainer-old-v0")), 1)

    def test_replacement_refuses_campaign_already_bound_to_different_model(self) -> None:
        campaign = self._start_review_context()
        active_path = self.service.root / "campaigns" / "active.json"
        payload = json.loads(active_path.read_text(encoding="utf-8"))
        payload["model_version"] = "some-other-v0"
        active_path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "already inconsistent"):
            self.service.replace_active_baseline(self._replacement())

        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "trainer-old-v0")
        self.assertEqual(ReviewCampaignStore(self.service.root).active().campaign_id, campaign.campaign_id)

    def test_replacement_refuses_when_unresolved_candidate_exists(self) -> None:
        other = ModelVersionEntry(
            version_id="candidate-v1",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(self.new_checkpoint),
            parent_version="trainer-old-v0",
            created_at=self.now + timedelta(minutes=1),
            status=ModelVersionStatus.CANDIDATE,
        )
        self.service.model_registry.register(other)
        with self.assertRaisesRegex(ValueError, "Resolve the current candidate"):
            self.service.replace_active_baseline(self._replacement())
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "trainer-old-v0")


if __name__ == "__main__":
    unittest.main()

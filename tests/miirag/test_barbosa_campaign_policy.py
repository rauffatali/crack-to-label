from pathlib import Path
import json
import tempfile
import unittest

from core.miirag.campaigns import FEEDBACK_READY, ReviewCampaign, ReviewCampaignStore
from core.miirag.dataset_roles import (
    DatasetIdentity,
    DatasetRole,
    compatibility_errors,
)
from core.miirag.domain import FeedbackOutcome, HumanLoopConfig
from core.miirag.service import HumanLoopService


class BarbosaCampaignPolicyTests(unittest.TestCase):
    def test_dataset_compatibility_checks_annotation_representation(self) -> None:
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            reference = DatasetIdentity.for_path(
                left,
                role=DatasetRole.ANNOTATION,
                class_names=("crack",),
                annotation_format="polygon",
            )
            candidate = DatasetIdentity.for_path(
                right,
                role=DatasetRole.ANNOTATION,
                class_names=("crack",),
                annotation_format="binary-mask",
            )
            errors = compatibility_errors(reference, candidate)
            self.assertEqual(len(errors), 1)
            self.assertIn("Annotation representation mismatch", errors[0])

    def test_dataset_compatibility_checks_ordered_class_map(self) -> None:
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            reference = DatasetIdentity.for_path(left, class_names=("linear", "alligator"))
            candidate = DatasetIdentity.for_path(right, class_names=("alligator", "linear"))
            errors = compatibility_errors(reference, candidate)
            self.assertTrue(any("Class map mismatch" in item for item in errors))

    def test_campaign_persists_human_loop_gate_policy(self) -> None:
        with tempfile.TemporaryDirectory() as workspace, tempfile.TemporaryDirectory() as dataset:
            store = ReviewCampaignStore(workspace)
            campaign = store.start(
                model_version="v0",
                model_family="yolo-segmentation",
                feedback_target=12,
                minimum_corrected=3,
                eligible_outcomes=("accepted", "corrected"),
                class_names=("crack",),
                dataset_path=dataset,
                annotation_format="polygon",
            )
            restored = store.active()
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.feedback_target, 12)
            self.assertEqual(restored.minimum_corrected, 3)
            self.assertEqual(restored.eligible_outcomes, ("accepted", "corrected", "rejected"))
            self.assertEqual(restored.annotation_format, "polygon")
            self.assertEqual(campaign.to_dict(), restored.to_dict())

    def test_feedback_ready_remains_an_active_campaign_state(self) -> None:
        with tempfile.TemporaryDirectory() as workspace, tempfile.TemporaryDirectory() as dataset:
            store = ReviewCampaignStore(workspace)
            campaign = store.start(
                model_version="v0",
                model_family="yolo-segmentation",
                feedback_target=2,
                class_names=("crack",),
                dataset_path=dataset,
            )
            ready = store.mark_feedback_ready(campaign.campaign_id)
            self.assertEqual(ready.status, FEEDBACK_READY)
            self.assertEqual(store.active().status, FEEDBACK_READY)  # type: ignore[union-attr]

    def test_schema_v1_campaign_is_read_backward_compatibly(self) -> None:
        payload = {
            "schema_version": 1,
            "campaign_id": "legacy-campaign",
            "model_version": "v0",
            "model_family": "yolo-segmentation",
            "task": "segmentation",
            "feedback_target": 50,
            "class_names": ["crack"],
            "status": "active",
            "created_at": "2026-08-25T00:00:00+00:00",
            "datasets": [
                {
                    "dataset_id": "dataset-legacy",
                    "path": "/tmp/legacy",
                    "class_names": ["crack"],
                    "enrolled_at": "2026-08-25T00:00:00+00:00",
                }
            ],
        }
        restored = ReviewCampaign.from_dict(payload)
        self.assertEqual(restored.minimum_corrected, 0)
        self.assertEqual(restored.annotation_format, "polygon")
        self.assertEqual(restored.eligible_outcomes, ("accepted", "corrected", "rejected", "redrawn"))

    def test_service_uses_frozen_campaign_policy_after_settings_change(self) -> None:
        with tempfile.TemporaryDirectory() as workspace, tempfile.TemporaryDirectory() as dataset:
            root = Path(workspace)
            service = HumanLoopService(root)
            service.save_config(
                HumanLoopConfig(
                    enabled=True,
                    threshold=50,
                    minimum_corrected=1,
                )
            )
            campaign = ReviewCampaignStore(root).start(
                model_version="v0",
                model_family="yolo-segmentation",
                feedback_target=10,
                minimum_corrected=4,
                eligible_outcomes=("corrected", "redrawn"),
                class_names=("crack",),
                dataset_path=dataset,
            )
            # Settings are mutable for the next campaign; this one must not drift.
            service.save_config(
                HumanLoopConfig(
                    enabled=True,
                    threshold=99,
                    minimum_corrected=9,
                    eligible_outcomes=frozenset({FeedbackOutcome.ACCEPTED}),
                )
            )
            config = service._feedback_config(campaign.campaign_id)
            self.assertEqual(config.threshold, 10)
            self.assertEqual(config.minimum_corrected, 4)
            self.assertEqual(
                config.eligible_outcomes,
                frozenset(
                    {
                        FeedbackOutcome.CORRECTED,
                        FeedbackOutcome.REJECTED,
                        FeedbackOutcome.REDRAWN,
                    }
                ),
            )


if __name__ == "__main__":
    unittest.main()

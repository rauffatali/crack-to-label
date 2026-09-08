"""Integration tests for transparent MIIRAG prediction/save capture middleware."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.miirag import HumanLoopConfig, HumanLoopService
from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.dataset_roles import canonical_dataset_id, canonical_item_id
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.proposals import PendingProposalStore
from core.miirag.review_session import load_active_review_session, start_review_session
from gui.web.backend import miirag_capture
from gui.web.backend.api import miirag_session_control
from gui.web.backend.miirag_capture import MIIRAGCaptureMiddleware


class MIIRAGCaptureMiddlewareTests(unittest.TestCase):
    """Verify existing prediction/save HTTP routes can feed MIIRAG unchanged."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        self.image_rel = "images/road-001.jpg"
        self.second_image_rel = "images/road-002.jpg"
        (self.dataset / self.image_rel).write_bytes(b"not-used-by-test")
        (self.dataset / self.second_image_rel).write_bytes(b"not-used-by-test")
        self.app_state = SimpleNamespace(annotations={})
        self.session = SimpleNamespace(
            dataset_path=self.dataset,
            dataset_generation="dataset-generation-1",
            images=[self.image_rel, self.second_image_rel],
            app_state=self.app_state,
            ai_config={
                "category": "Instance Segmentation",
                "backend": "ultralytics",
                "model": "YOLO11 Segmentation",
                "size": "n",
                "weights": "pretrained",
            },
            _lock=threading.RLock(),
        )
        self.original_get_session = miirag_capture.get_session
        self.original_experiment_service = miirag_capture.experiment_service
        miirag_capture.get_session = lambda: self.session

        app = FastAPI()
        app.add_middleware(MIIRAGCaptureMiddleware)

        @app.post("/api/ai/predict")
        def predict(body: dict) -> dict:
            if body.get("empty"):
                return {"boxes": [], "labels": [], "scores": [], "polygons": []}
            # Echo a realistic existing PredictResponse shape: segmentation
            # proposals carry both a box and a polygon representation.
            return {
                "boxes": [[10, 10, 20, 20]],
                "labels": ["crack", "crack"],
                "scores": [0.9],
                "polygons": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
            }

        @app.put("/api/images/{image_id}/annotations")
        def save_annotations(image_id: int, body: dict) -> dict:
            if body.get("force_failure"):
                raise HTTPException(status_code=500, detail="simulated save failure")
            return {"success": True, "message": "Annotations saved."}

        self.client = TestClient(app)
        self.service = HumanLoopService(self.dataset / "output" / "miirag")

    def tearDown(self) -> None:
        miirag_capture.get_session = self.original_get_session
        miirag_capture.experiment_service = self.original_experiment_service
        self.tempdir.cleanup()

    def _enable(self, *, threshold: int = 1) -> None:
        """Enable Human Loop with the specified feedback threshold.
        
        Parameters:
        	threshold (int): Number of feedback records required to reach the configured target.
        """
        self.service.save_config(
            HumanLoopConfig(
                enabled=True,
                threshold=threshold,
                minimum_corrected=0,
            )
        )

    def _predict(self, *, empty: bool = False, image_id: int = 0):
        """
        Submit a prediction request for an image.
        
        Parameters:
        	empty (bool): Whether the prediction should contain no detections.
        	image_id (int): Identifier of the image to predict.
        """
        return self.client.post("/api/ai/predict", json={"image_id": image_id, "empty": empty})

    def _save(
        self,
        polygon="default",
        *,
        box="default",
        force_failure: bool = False,
        image_id: int = 0,
    ):
        """
        Submit polygon and bounding-box annotations for an image.
        
        Parameters:
            polygon: Polygon coordinates to submit, or ``None`` to omit the polygon.
            box: Bounding-box coordinates to submit, or ``None`` to omit the box.
            force_failure (bool): Whether to request a simulated downstream failure.
            image_id (int): Identifier of the image receiving the annotations.
        
        Returns:
            The response from the annotation-save request.
        """
        resolved_polygon = (
            [[10, 10], [20, 10], [20, 20], [10, 20]]
            if polygon == "default"
            else polygon
        )
        resolved_box = [10, 10, 20, 20] if box == "default" else box
        polygons = [] if resolved_polygon is None else [resolved_polygon]
        boxes = [] if resolved_box is None else [resolved_box]
        return self.client.put(
            f"/api/images/{image_id}/annotations",
            json={
                "boxes": boxes,
                "box_labels": ["crack"] * len(boxes),
                "polygons": polygons,
                "polygon_labels": ["crack"] * len(polygons),
                "force_failure": force_failure,
            },
        )

    def _start_clean_campaign(self, *, threshold: int) -> tuple[str, str]:
        """
        Configure a clean review campaign for controlled feedback tests.
        
        Parameters:
        	threshold (int): Number of eligible feedback records required to reach the campaign target.
        
        Returns:
        	tuple[str, str]: The campaign ID and canonical dataset ID.
        """
        self._enable(threshold=threshold)
        checkpoint = self.dataset / "active.pt"
        checkpoint.write_bytes(b"verified-test-checkpoint")
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id="trainer-clean-v0",
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(checkpoint.resolve()),
                parent_version=None,
                created_at=datetime.now(timezone.utc),
                status=ModelVersionStatus.ACTIVE,
                metadata={"baseline": True},
            )
        )
        self.session.ai_config = {
            "category": "Instance Segmentation",
            "backend": "ultralytics",
            "model": "YOLO11 Segmentation",
            "size": "n",
            "weights": "custom",
            "custom_path": str(checkpoint.resolve()),
        }
        campaign = ReviewCampaignStore(self.service.root).start(
            model_version="trainer-clean-v0",
            model_family="yolo-segmentation",
            feedback_target=threshold,
            minimum_corrected=0,
            eligible_outcomes=("accepted", "corrected", "redrawn"),
            class_names=("crack",),
            dataset_path=self.dataset,
            annotation_format="polygon",
        )
        dataset_id = canonical_dataset_id(self.dataset)
        start_review_session(
            self.service.root,
            dataset_path=self.dataset,
            dataset_id=dataset_id,
            campaign_id=campaign.campaign_id,
            model_version="trainer-clean-v0",
            feedback_target=threshold,
            starting_feedback_count=0,
        )
        miirag_capture.experiment_service = lambda: self.service
        return campaign.campaign_id, dataset_id

    def test_enabled_yolo_segmentation_prediction_then_save_creates_feedback(self) -> None:
        self._enable()
        prediction = self._predict()
        self.assertEqual(prediction.status_code, 200)

        pending_store = PendingProposalStore(self.service.root / "proposals")
        pending = pending_store.get(self.image_rel)
        self.assertIsNotNone(pending)
        self.assertEqual(pending.model_version, "yolo11-segmentation-n-v0")

        saved = self._save()
        self.assertEqual(saved.status_code, 200)
        self.assertIsNone(pending_store.get(self.image_rel))

        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].outcome.value, "accepted")
        self.assertEqual(records[0].metadata["model_family"], "yolo-segmentation")
        self.assertTrue(self.service.feedback_status("yolo11-segmentation-n-v0").ready)

    def test_corrected_geometry_is_recorded_after_successful_save(self) -> None:
        self._enable()
        self._predict()
        corrected = [[11, 10], [22, 10], [22, 20], [11, 20]]
        self.assertEqual(self._save(corrected).status_code, 200)
        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(records[0].outcome.value, "corrected")

    def test_no_detection_then_human_draws_missing_crack_is_redrawn_feedback(self) -> None:
        self._enable()
        self.assertEqual(self._predict(empty=True).status_code, 200)
        pending = PendingProposalStore(self.service.root / "proposals").get(self.image_rel)
        self.assertIsNotNone(pending)
        self.assertTrue(pending.initial_proposal.is_empty)

        drawn = [[30, 30], [60, 30], [60, 44], [30, 44]]
        self.assertEqual(self._save(drawn, box=[30, 30, 60, 44]).status_code, 200)
        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].outcome.value, "redrawn")
        self.assertTrue(records[0].metadata["empty_prediction"])

    def test_no_detection_confirmed_empty_is_accepted_feedback(self) -> None:
        self._enable()
        self._predict(empty=True)
        self.assertEqual(self._save(None, box=None).status_code, 200)
        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].outcome.value, "accepted")
        self.assertEqual(records[0].final_annotation["polygons"], [])

    def test_box_edit_on_segmentation_prediction_is_corrected_not_accepted(self) -> None:
        self._enable()
        self._predict()
        self.assertEqual(self._save(box=[8, 8, 24, 24]).status_code, 200)
        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].outcome.value, "corrected")

    def test_clean_campaign_unchanged_prediction_increments_accepted_feedback(self) -> None:
        campaign_id, _dataset_id = self._start_clean_campaign(threshold=1)

        self.assertEqual(self._predict().status_code, 200)
        self.assertEqual(self._save().status_code, 200)
        records = self.service.feedback_store.records("trainer-clean-v0")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].campaign_id, campaign_id)
        self.assertEqual(records[0].outcome.value, "accepted")
        self.assertTrue(
            self.service.feedback_status("trainer-clean-v0", campaign_id=campaign_id).ready
        )

    def test_in_flight_prediction_cannot_repopulate_cancelled_review(self) -> None:
        """A response started before cancellation must not recreate a pending proposal."""

        campaign_id, dataset_id = self._start_clean_campaign(threshold=2)
        context = miirag_capture._prepare_prediction_context({"image_id": 0})
        self.assertIsNotNone(context)
        assert context is not None
        self.assertEqual(context["campaign_id"], campaign_id)

        original_experiment_service = miirag_session_control.experiment_service
        miirag_session_control.experiment_service = lambda: self.service
        try:
            cancelled = miirag_session_control.cancel_human_loop_review(
                miirag_session_control.CancelReviewPayload(reason="cancel during inference")
            )
        finally:
            miirag_session_control.experiment_service = original_experiment_service

        self.assertTrue(cancelled["cancelled"])
        miirag_capture._capture_prediction(
            {
                "boxes": [[10, 10, 20, 20]],
                "labels": ["crack", "crack"],
                "scores": [0.9],
                "polygons": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
            },
            **context,
        )

        proposal_key = canonical_item_id(dataset_id, self.image_rel)
        self.assertIsNone(PendingProposalStore(self.service.root / "proposals").get(proposal_key))
        self.assertIsNone(ReviewCampaignStore(self.service.root).active())
        self.assertIsNone(load_active_review_session(self.service.root))

    def test_reaching_target_closes_review_session_and_later_saves_do_not_overrun(self) -> None:
        """
        Verify that reaching the campaign threshold closes the active review session and prevents later saves from adding feedback.
        """
        campaign_id, _dataset_id = self._start_clean_campaign(threshold=2)

        self.assertEqual(self._predict(image_id=0).status_code, 200)
        self.assertEqual(self._save(image_id=0).status_code, 200)
        after_first = self.service.feedback_status("trainer-clean-v0", campaign_id=campaign_id)
        self.assertEqual(after_first.eligible_records, 1)
        self.assertFalse(after_first.ready)
        self.assertIsNotNone(load_active_review_session(self.service.root))

        self.assertEqual(self._predict(image_id=1).status_code, 200)
        self.assertEqual(self._save(image_id=1).status_code, 200)
        at_target = self.service.feedback_status("trainer-clean-v0", campaign_id=campaign_id)
        self.assertEqual(at_target.eligible_records, 2)
        self.assertEqual(at_target.threshold, 2)
        self.assertTrue(at_target.ready)
        self.assertIsNone(load_active_review_session(self.service.root))

        # Once the target is reached, ordinary Annotator work may continue, but
        # the closed Human Loop campaign must not consume any additional save.
        self.assertEqual(self._predict(image_id=0).status_code, 200)
        self.assertEqual(self._save(image_id=0).status_code, 200)
        final = self.service.feedback_status("trainer-clean-v0", campaign_id=campaign_id)
        self.assertEqual(final.eligible_records, 2)
        self.assertEqual(len(self.service.feedback_store.records("trainer-clean-v0")), 2)

    def test_campaignless_in_flight_prediction_is_invalid_after_dataset_generation_changes(self) -> None:
        """Detach/reattach must invalidate a response captured by the previous dataset session."""

        self._enable(threshold=2)
        context = miirag_capture._prepare_prediction_context({"image_id": 0})
        self.assertIsNotNone(context)
        assert context is not None
        self.assertIsNone(context["campaign_id"])
        self.assertIsNone(context["review_session_id"])

        # Keep the same path to model a rapid detach and reattach. The generation,
        # rather than path equality, must reject the old inference response.
        self.session.dataset_generation = "dataset-generation-2"
        miirag_capture._capture_prediction(
            {
                "boxes": [[10, 10, 20, 20]],
                "labels": ["crack", "crack"],
                "scores": [0.9],
                "polygons": [[[10, 10], [20, 10], [20, 20], [10, 20]]],
            },
            **context,
        )

        self.assertIsNone(PendingProposalStore(self.service.root / "proposals").get(self.image_rel))

    def test_disabled_human_loop_skips_cleanly_without_warning(self) -> None:
        with self.assertNoLogs("gui.web.backend.miirag_capture", level="WARNING"):
            self.assertEqual(self._predict().status_code, 200)
        pending = PendingProposalStore(self.service.root / "proposals").get(self.image_rel)
        self.assertIsNone(pending)

    def test_object_detection_model_skips_cleanly_without_warning(self) -> None:
        self._enable()
        self.session.ai_config = {
            "category": "Object Detection",
            "backend": "ultralytics",
            "model": "YOLO11",
            "size": "n",
            "weights": "pretrained",
        }
        with self.assertNoLogs("gui.web.backend.miirag_capture", level="WARNING"):
            self.assertEqual(self._predict().status_code, 200)
        pending = PendingProposalStore(self.service.root / "proposals").get(self.image_rel)
        self.assertIsNone(pending)

    def test_failed_annotation_save_does_not_consume_pending_proposal(self) -> None:
        self._enable()
        self._predict()
        failed = self._save(force_failure=True)
        self.assertEqual(failed.status_code, 500)
        pending = PendingProposalStore(self.service.root / "proposals").get(self.image_rel)
        self.assertIsNotNone(pending)
        self.assertEqual(self.service.feedback_store.records("yolo11-segmentation-n-v0"), [])

    def test_request_body_is_replayed_to_existing_route(self) -> None:
        self._enable()
        self._predict()
        # `force_failure` proves the downstream endpoint received the body even
        # though the middleware inspected it first.
        response = self._save(force_failure=True)
        self.assertEqual(response.status_code, 500)
        self.assertIn("simulated save failure", response.text)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

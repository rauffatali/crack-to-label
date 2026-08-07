"""Integration tests for transparent MIIRAG prediction/save capture middleware."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from core.miirag import HumanLoopConfig, HumanLoopService
from core.miirag.proposals import PendingProposalStore
from gui.web.backend import miirag_capture
from gui.web.backend.miirag_capture import MIIRAGCaptureMiddleware


class MIIRAGCaptureMiddlewareTests(unittest.TestCase):
    """Verify existing prediction/save HTTP routes can feed MIIRAG unchanged."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        self.image_rel = "images/road-001.jpg"
        (self.dataset / self.image_rel).write_bytes(b"not-used-by-test")
        self.app_state = SimpleNamespace(annotations={})
        self.session = SimpleNamespace(
            dataset_path=self.dataset,
            images=[self.image_rel],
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
        miirag_capture.get_session = lambda: self.session

        app = FastAPI()
        app.add_middleware(MIIRAGCaptureMiddleware)

        @app.post("/api/ai/predict")
        def predict(body: dict) -> dict:
            # Echo a realistic existing PredictResponse shape.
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
        self.tempdir.cleanup()

    def _enable(self, *, threshold: int = 1) -> None:
        self.service.save_config(
            HumanLoopConfig(
                enabled=True,
                threshold=threshold,
                minimum_corrected=0,
            )
        )

    def _predict(self):
        return self.client.post("/api/ai/predict", json={"image_id": 0})

    def _save(self, polygon=None, *, force_failure: bool = False):
        polygon = polygon or [[10, 10], [20, 10], [20, 20], [10, 20]]
        return self.client.put(
            "/api/images/0/annotations",
            json={
                "boxes": [[10, 10, 20, 20]],
                "box_labels": ["crack"],
                "polygons": [polygon],
                "polygon_labels": ["crack"],
                "force_failure": force_failure,
            },
        )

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
        self.assertTrue(
            self.service.feedback_status("yolo11-segmentation-n-v0").ready
        )

    def test_corrected_geometry_is_recorded_after_successful_save(self) -> None:
        self._enable()
        self._predict()
        corrected = [[11, 10], [22, 10], [22, 20], [11, 20]]
        self.assertEqual(self._save(corrected).status_code, 200)
        records = self.service.feedback_store.records("yolo11-segmentation-n-v0")
        self.assertEqual(records[0].outcome.value, "corrected")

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
        self.assertEqual(
            self.service.feedback_store.records("yolo11-segmentation-n-v0"),
            [],
        )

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

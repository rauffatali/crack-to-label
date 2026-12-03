"""Exercise the actual Model Lake router and project admission."""

import unittest
from unittest.mock import patch

from gui.web.backend.api import model_lake
from tests.backend.api import test_trainer_training_submissions as trainer_tests


class ModelLakeAdmission(trainer_tests.ApplicationFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.client.app.include_router(model_lake.router)
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.params = {"project_scope": self.scope}

    def test_inventory_is_project_bound_and_does_not_create_storage(self):
        response = self.client.get("/api/model-lake", headers=self.headers, params=self.params)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["versions"], [])
        self.assertFalse((self.project_storage.root / "model-lake-v1").exists())
        self.assertEqual(self.client.get("/api/model-lake", params=self.params).status_code, 403)

    def test_path_and_client_supplied_identity_are_rejected(self):
        path = "/api/model-lake/versions"
        role = {"run_id": "00000000000040008000000000000001", "role": "best"}
        for injected in ({"checkpoint_path": "/model.pt"}, {"sha256": "a" * 64}, {"role": "checkpoint"}):
            response = self.client.post(path, headers=self.headers, params=self.params, json=role | injected)
            self.assertEqual(response.status_code, 422, response.text)

    def test_stale_project_token_cannot_preview_on_new_project(self):
        version = "a" * 64
        with patch.object(model_lake, "_trainer_scope", return_value="b" * 64):
            response = self.client.post(f"/api/model-lake/versions/{version}/preview",
                                        headers=self.headers, params=self.params,
                                        json={"revision": 0, "trust_acknowledged": True, "device": "cpu"})
        self.assertEqual(response.status_code, 404, response.text)

    def test_http_and_websocket_report_loaded_and_requested_generations(self):
        from types import SimpleNamespace
        from gui.web.backend.api import ai
        from gui.web.backend.session import SessionState

        self.client.app.include_router(ai.router)
        self.client.app.include_router(ai.ws_router)
        state = SessionState(dataset_path=self.dataset)
        loaded = state.begin_ai_attempt({"model": "YOLOv8", "size": "n", "category": "Object Detection",
                                         "model_version_id": "a" * 64, "model_lake_scope": self.scope})
        state.set_ai_runner(SimpleNamespace(device="cpu"), state.ai_config)
        pending = state.begin_ai_attempt({"model": "YOLO11 Segmentation", "size": "s", "requested_device": "cuda",
                                          "model_version_id": "b" * 64, "model_lake_scope": self.scope})
        with patch.object(ai, "get_session", return_value=state), patch.object(model_lake, "get_session", return_value=state):
            http = self.client.get("/api/ai/status")
            self.assertEqual(http.status_code, 200, http.text)
            status = http.json()
            with self.client.websocket_connect("ws://127.0.0.1:7878/ws/ai/progress",
                                               headers={"Origin": "http://127.0.0.1:7878"}) as ws:
                self.assertEqual(ws.receive_json(), status)
            lake = self.client.get("/api/model-lake", headers=self.headers, params=self.params).json()["runtime"]
        self.assertEqual(status["loaded_model"], lake["loaded_model"])
        self.assertEqual(status["requested_model"], lake["requested_model"])
        self.assertEqual(status["loaded_model"]["generation"], loaded)
        self.assertEqual(status["requested_model"]["generation"], pending)
        self.assertEqual(status["model"], "YOLOv8 (n)")

    def test_prediction_response_captures_the_runner_and_discards_stale_results(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from types import SimpleNamespace
        from PIL import Image
        from gui.web.backend.api import ai
        from gui.web.backend.session import SessionState
        from gui.web.backend.services import model_lake_inference

        self.client.app.include_router(ai.router)
        filename = "inference.png"
        Image.new("RGB", (32, 32)).save(self.dataset / filename)
        for operation in ("ordinary", "registered_preview", "replacement", "project_switch", "unload"):
            with self.subTest(operation=operation), ThreadPoolExecutor(max_workers=2) as executor:
                entered, release = Event(), Event()

                class Runner:
                    device = "cpu"

                    def predict(self, _):
                        entered.set()
                        if not release.wait(8):
                            raise TimeoutError("prediction test barrier")
                        return SimpleNamespace(boxes=[[0, 0, 5, 5]], labels=["crack"], scores=[.9], mask=None)

                state = SessionState(dataset_path=self.dataset, images=[filename], app_state=object())
                config = {"model": "YOLOv8", "size": "n"}
                if operation != "ordinary":
                    config.update(model_version_id="c" * 64, checkpoint_sha256="d" * 64,
                                  model_lake_scope=self.scope, model_lake_preview=True, model_task="detect")
                attempt = state.begin_ai_attempt(config)
                state.set_ai_runner(Runner(), config)
                with (patch.object(ai, "get_session", return_value=state),
                      patch.object(ai, "_dispose_runner") as disposed):
                    prediction = executor.submit(self.client.post, "/api/ai/predict", json={"image_id": 0})
                    try:
                        self.assertTrue(entered.wait(5))
                        if operation == "replacement":
                            state.begin_ai_attempt({"model": "YOLO11 Segmentation"})
                        elif operation == "project_switch":
                            with state._lock:
                                state._reset_dataset_resources_locked()
                        elif operation == "unload":
                            unload = executor.submit(model_lake_inference.unload, state, self.scope)
                            from time import monotonic, sleep
                            deadline = monotonic() + 3
                            while state.ai_runner is not None and monotonic() < deadline:
                                sleep(.005)
                            self.assertIsNone(state.ai_runner)
                    finally:
                        release.set()
                    result = prediction.result(timeout=8)
                    if operation == "unload":
                        unload.result(timeout=2)
                        disposed.assert_called_once()
                if operation in ("ordinary", "registered_preview"):
                    self.assertEqual(result.status_code, 200, result.text)
                    provenance = result.json()["provenance"]
                    self.assertEqual(provenance["version_id"], config.get("model_version_id"))
                    self.assertEqual(provenance["generation"], attempt)
                    self.assertEqual(provenance["preview"], operation == "registered_preview")
                else:
                    self.assertEqual(result.status_code, 409, result.text)
                    self.assertEqual(result.json()["detail"]["code"], "AI_PREDICTION_STALE")

    def test_empty_registry_refuses_promotion_with_controlled_error(self):
        from core.trainer.model_lake import ModelLake
        lake = ModelLake(self.project_storage)
        with lake._locked(create=True) as directory:
            lake._write_registry(directory, lake._empty())
        response = self.client.post("/api/model-lake/versions/" + "a" * 64 + "/promote",
                                    headers=self.headers, params=self.params,
                                    json={"revision": 0, "assessment_id": "b" * 64, "reason": "Review"})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"]["code"], "stale_assessment")

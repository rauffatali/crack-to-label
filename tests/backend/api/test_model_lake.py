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

    def test_first_use_inventory_before_storage_exists(self):
        import os
        from core.storage import ApplicationStorage
        from gui.web.backend.api import ai

        # The real application imports AI before serving requests. Do the same
        # while the fixture-owned app root is active: optional model imports
        # can initialize resource storage during application startup.
        self.client.app.include_router(ai.router)

        # A new annotation project has a scope but no Trainer publications.
        # Cover both a fresh app root and an existing app without this project.
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                root = self.workspace / f"first-use-{initialized}"
                with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
                    if initialized:
                        ApplicationStorage.initialize(root_override=root)
                    project = root / "projects" / "v1" / self.scope
                    response = self.client.get("/api/model-lake", headers=self.headers, params=self.params)
                    self.assertEqual(response.status_code, 200, response.text)
                    state = response.json()
                    self.assertEqual(state["scope"], self.scope)
                    self.assertEqual(state["revision"], 0)
                    self.assertEqual(state["versions"], [])
                    for field in ("active", "baseline", "policy", "assessment", "comparison"):
                        self.assertIsNone(state[field])
                    self.assertEqual(state["capacity"]["artifact_bytes"], 0)
                    self.assertEqual(state["capacity"]["artifact_count"], 0)
                    self.assertEqual(state["capacity"]["limit_bytes"], 2 << 30)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    self.assertFalse(project.exists())
                    self.assertEqual(root.exists(), initialized)

    def test_storage_inventory_before_project_registration(self):
        import os
        from core.storage import ApplicationStorage

        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                root = self.workspace / f"storage-first-use-{initialized}"
                with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
                    if initialized:
                        ApplicationStorage.initialize(root_override=root)
                    response = self.client.get("/api/trainer/storage", headers=self.headers, params=self.params)
                    self.assertEqual(response.status_code, 200, response.text)
                    state = response.json()
                    self.assertEqual(state["project_scope"], self.scope)
                    self.assertEqual(state["items"], [])
                    self.assertGreaterEqual(state["limits"]["local_available_bytes"], 0)
                    self.assertEqual(state["limits"]["model_artifact_bytes"], 2 << 30)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    self.assertFalse((root / "projects" / "v1" / self.scope).exists())
                    self.assertEqual(root.exists(), initialized)

    def test_registered_project_without_trainer_directory_has_empty_storage(self):
        import os
        from core.storage import ApplicationStorage

        root = self.workspace / "marker-only-app"
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            project = ApplicationStorage.initialize(root_override=root).register_project(self.dataset)
            self.assertFalse(project.trainer_root.exists())
            response = self.client.get("/api/trainer/storage", headers=self.headers, params=self.params)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["items"], [])
            self.assertFalse(project.trainer_root.exists())

    def test_first_use_does_not_mask_incomplete_storage_or_bypass_admission(self):
        import os
        from core.storage import ApplicationStorage

        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                root = self.workspace / f"incomplete-{initialized}"
                with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
                    if initialized:
                        app = ApplicationStorage.initialize(root_override=root)
                        (app.root / "projects" / "v1" / self.scope).mkdir(parents=True)
                    else:
                        root.mkdir()
                    for endpoint in ("/api/model-lake", "/api/trainer/storage"):
                        self.assertEqual(self.client.get(endpoint, params=self.params).status_code, 403)
                        foreign = "a" * 64
                        self.assertEqual(self.client.get(endpoint, params={"project_scope": foreign},
                            headers={"X-Trainer-Control": self.jobs.token(foreign)}).status_code, 404)
                        response = self.client.get(endpoint, params=self.params, headers=self.headers)
                        self.assertEqual(response.status_code, 503, response.text)
                        self.assertEqual(response.json()["detail"]["code"], "storage_unavailable")


    def test_unregister_and_reregister_http_lifecycle_with_verified_source_fixture(self):
        import hashlib
        from types import SimpleNamespace
        from core.trainer.model_lake import ModelLake
        from core.trainer.training_run_store import TrainingRunStore
        from core.trainer.training_workspace import _write
        from gui.web.backend.session import SessionState
        from tests.core.trainer.test_model_lake import ModelLakeTests

        TrainingRunStore.initialize(project=self.project_storage)
        data = b"checkpoint"
        fixture = SimpleNamespace(project=self.project_storage, data=data,
                                  digest=hashlib.sha256(data).hexdigest(),
                                  assertEqual=self.assertEqual,
                                  write=lambda directory, name: _write(directory, name, data))
        def capture(project, run_id, role):
            return ModelLakeTests.capture(fixture, project, run_id, role)

        state = SessionState(dataset_path=self.dataset)
        base = "/api/model-lake/versions"
        body = {"run_id": "00000000000040008000000000000001", "role": "best"}
        kwargs = {"headers": self.headers, "params": self.params}
        lake = ModelLake(self.project_storage)
        with (patch("core.trainer.model_lake.capture_training", capture),
              patch.object(model_lake, "get_session", return_value=state)):
            registered = self.client.post(base, json=body, **kwargs)
            self.assertEqual(registered.status_code, 201, registered.text)
            version_id = registered.json()["id"]
            route = f"{base}/{version_id}/unregister"
            prior = lake.snapshot()
            revision = prior["revision"]
            self.assertEqual(self.client.post(route, params=self.params,
                                              json={"revision": revision}).status_code, 403)
            stale = self.client.post(route, json={"revision": revision - 1}, **kwargs)
            self.assertEqual(stale.status_code, 409, stale.text)
            self.assertEqual(stale.json()["detail"]["code"], "stale_revision")
            config = {"model_lake_scope": self.scope, "model_version_id": version_id}
            for pending in (False, True):
                with (patch.object(state, "ai_active_config", None if pending else config),
                      patch.object(state, "ai_loading", pending),
                      patch.object(state, "ai_config", config)):
                    blocked = self.client.post(route, json={"revision": revision}, **kwargs)
                    self.assertEqual(blocked.status_code, 409, blocked.text)
                    self.assertEqual(blocked.json()["detail"]["code"], "unregister_loaded")
            removed = self.client.post(route, json={"revision": revision}, **kwargs)
            self.assertEqual(removed.status_code, 200, removed.text)
            self.assertEqual(removed.json()["status"], "unregistered")
            retained = lake.snapshot()
            self.assertEqual(retained["capacity"]["artifact_bytes"], prior["capacity"]["artifact_bytes"])
            self.assertEqual(retained["versions"][version_id]["source"], prior["versions"][version_id]["source"])
            inventory = self.client.get("/api/model-lake", **kwargs)
            self.assertEqual(inventory.status_code, 200, inventory.text)
            self.assertEqual(inventory.json()["versions"], [])
            self.assertEqual(self.client.get(f"{base}/{version_id}", **kwargs).status_code, 404)
            restored = self.client.post(base, json=body, **kwargs)
            self.assertEqual(restored.status_code, 201, restored.text)
            self.assertEqual(restored.json()["id"], version_id)
            self.assertEqual(restored.json()["status"], "candidate")
            self.assertEqual(lake.snapshot()["revision"], revision + 2)
            with lake.checkpoint(version_id) as stream:
                self.assertEqual(stream.read(), data)

    def test_registered_summary_retains_checkpoint_epoch_validation(self):
        item = {"id": "a" * 64, "name": "retained", "status": "candidate",
                "created_at": "2026-12-03T00:00:00Z", "evaluations": {},
                "source": {"run_id": "b" * 32, "role": "best", "bytes": 1024, "sha256": "c" * 64,
                           "epoch": 2, "metrics": {"epoch": 2, "metrics/mAP50-95(B)": 0.4,
                                                   "metrics/mAP50(M)": 0.0},
                           "plan": {"model_identity": {"model_family": "yolov8", "model_scale": "n"},
                                    "task_identity": {"task_kind": "instance_segmentation"}}}}
        with (patch.object(model_lake.inference, "descriptor_for"),
              patch.object(model_lake.inference, "_check_framework")):
            summary = model_lake._summary(item)
        self.assertEqual(summary["epoch"], 2)
        self.assertEqual(summary["recorded_validation"]["box"]["map50_95"], 0.4)
        self.assertEqual(summary["recorded_validation"]["mask"]["map50"], 0.0)
        self.assertIsNone(summary["recorded_validation"]["mask"]["recall"])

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

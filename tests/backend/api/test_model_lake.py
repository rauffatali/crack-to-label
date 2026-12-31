"""Exercise the actual Model Lake router and project admission."""

import unittest
from unittest.mock import patch

from gui.web.backend.api import model_lake
from tests.backend.api import test_trainer_training_submissions as trainer_tests


class UploadLifetime(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_request_keeps_slot_until_publication_finishes(self):
        import asyncio
        import threading

        class Upload:
            headers = {"content-type": "application/octet-stream", "content-length": "1"}

            async def stream(self):
                yield b"x"

        loop = asyncio.get_running_loop()
        publication = loop.create_future()
        slots = threading.BoundedSemaphore(1)
        with (patch.object(model_lake, "_transfer_slots", slots),
              patch.object(model_lake, "_submission_control"),
              patch.object(model_lake, "_trainer_scope", return_value="a"*64),
              patch.object(loop, "run_in_executor", return_value=publication) as submit):
            task = asyncio.create_task(model_lake.stage_weights(Upload(), "a"*64, "b"*64, 0, "test"))
            await asyncio.sleep(0)
            submit.assert_called_once()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(slots.acquire(blocking=False))
            publication.set_result(None)
            await asyncio.sleep(0)
            self.assertTrue(slots.acquire(blocking=False))


class ModelLakeAdmission(trainer_tests.ApplicationFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.client.app.include_router(model_lake.router)
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.params = {"project_scope": self.scope}

    def test_stage_is_token_bound_and_never_activates(self):
        from tests.core.trainer.test_model_intake import sha, tensor_file
        data = tensor_file()
        url = "/api/model-lake/weights"
        params = dict(self.params, revision=0, sha256=sha(data), name="Road")
        self.assertEqual(self.client.post(url, params=params, content=data).status_code, 403)
        headers = {**self.headers, "Content-Type": "application/octet-stream"}
        for _ in range(2):
            response = self.client.post(url, params=params, content=data, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
        state = self.client.get("/api/model-lake", headers=self.headers, params=self.params).json()
        self.assertEqual(state["revision"], 1)
        self.assertEqual(state["intake"][0]["id"], response.json()["id"])
        self.assertEqual(state["versions"], [])
        self.assertIsNone(state["active"])
        self.assertIsNone(state["baseline"])
        verify = f"{url}/{response.json()['id']}/verify"
        for revision, expected in ((0, 409), (1, 200)):
            proof = self.client.post(verify, params=self.params, json={"revision": revision}, headers=self.headers)
            self.assertEqual(proof.status_code, expected, proof.text)
        self.assertEqual(proof.json(), state["intake"][0])
        bad = b"PK\x03"
        response = self.client.post(url, params=dict(params, sha256=sha(bad)), content=bad, headers=headers)
        self.assertEqual(response.json()["detail"]["code"], "unsupported_weights_format")

    def test_object_conversion_requires_explicit_mapping_and_authority(self):
        from tests.models.ultralytics.train.test_checkpoint_tensors import archive, dictionary, tensor
        from tests.core.trainer.test_model_intake import sha
        raw=archive(dictionary(("model.0.weight",tensor())))
        headers={**self.headers,"Content-Type":"application/octet-stream"}
        response=self.client.post("/api/model-lake/weights",params=dict(self.params,revision=0,sha256=sha(raw),name="Raw",format="pt"),
                                  content=raw,headers=headers)
        self.assertEqual(response.status_code,200,response.text)
        original=response.json()
        self.assertEqual(original["kind"],"object_import")
        self.assertFalse(original["tensor_training"])
        url="/api/model-lake/weights/"+original["id"]+"/convert"
        body={"revision":1,"model":"yolo11n-seg.pt","labels":["crack"],"mapping_acknowledged":True}
        self.assertEqual(self.client.post(url,params=self.params,json=body).status_code,403)
        for override in ({"mapping_acknowledged":False},{"labels":["crack","crack"]},{"model":"unknown.pt"},{"sha256":"0"*64}):
            self.assertEqual(self.client.post(url,params=self.params,json={**body,**override},headers=self.headers).status_code,422)
        response=self.client.post(url,params=self.params,json=body,headers=self.headers)
        self.assertEqual(response.status_code,200,response.text)
        converted=response.json()
        self.assertEqual(converted["kind"],"converted_tensor")
        self.assertEqual(converted["resource"],body["model"])
        self.assertTrue(converted["graph_candidate"])
        self.assertEqual(converted["ancestry"],[original["id"]])
        state=self.client.get("/api/model-lake",params=self.params,headers=self.headers).json()
        self.assertEqual(state["revision"],2)
        self.assertIsNone(state["active"])
        self.assertIsNone(state["baseline"])
        self.assertEqual({row["id"] for row in state["intake"]},{original["id"],converted["id"]})

    def test_intake_evidence_and_assessment_routes_require_authority(self):
        from tests.core.trainer.test_model_intake import sha, tensor_file
        data = tensor_file()
        headers = {**self.headers, "Content-Type": "application/octet-stream"}
        response = self.client.post("/api/model-lake/weights", params=dict(self.params,revision=0,sha256=sha(data),name="A"),
                                    content=data,headers=headers)
        self.assertEqual(response.status_code,200,response.text)
        key = response.json()["id"]
        url = f"/api/model-lake/weights/{key}/evidence"
        body = {"revision":1,"run_id":"00000000000040008000000000000001"}
        self.assertEqual(self.client.get(url,params=self.params).status_code,403)
        self.assertEqual(self.client.post(url,params=self.params,json=body).status_code,403)
        response = self.client.get(url,params=self.params,headers=self.headers)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json(),{"evaluations":{}})
        self.assertEqual(response.headers["cache-control"],"no-store")
        with patch.object(model_lake.ModelLake,"attach_intake",return_value="a"*64) as attach:
            bad = self.client.post(url,params=self.params,json={**body,"eligible":True},headers=self.headers)
            self.assertEqual(bad.status_code,422,bad.text)
            attach.assert_not_called()
            response = self.client.post(url,params=self.params,json=body,headers=self.headers)
            self.assertEqual(response.json(),{"evaluation_id":"a"*64})
            attach.assert_called_once_with(key,body["run_id"],revision=1)
        candidate = "b"*64
        url = f"/api/model-lake/versions/{candidate}/imported-assessment"
        intent = {"revision":1,"intake_id":key,"intake_evaluation_id":"a"*64,"evaluation_id":"c"*64}
        self.assertEqual(self.client.post(url,params=self.params,json=intent).status_code,403)
        with patch.object(model_lake.ModelLake,"imported_assessment",return_value={"eligible":False}) as assess:
            bad = self.client.post(url,params=self.params,json={**intent,"trusted_commitment":"d"*64},headers=self.headers)
            self.assertEqual(bad.status_code,422,bad.text)
            assess.assert_not_called()
            response = self.client.post(url,params=self.params,json=intent,headers=self.headers)
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json(),{"eligible":False})
            self.assertEqual(response.headers["cache-control"],"no-store")
            assess.assert_called_once_with(key,"a"*64,candidate,"c"*64,revision=1)
        state=self.client.get("/api/model-lake",params=self.params,headers=self.headers).json()
        self.assertEqual(state["revision"],1)
        self.assertIsNone(state["active"])
        self.assertIsNone(state["baseline"])

    def test_operational_routes_require_authority_and_server_evidence(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS
        version="b"*64
        declaration={"revision":0,"reason":"synthetic reservation","intake_id":"a"*64,
                     "partition_id":"c"*64,"preparation_id":"00000000000040008000000000000001",
                     "criteria":{"min_images":2,"min_groups":1,"min_instances_per_class":1,"min_ap_ppm":100000},
                     "settings":dict(DEFAULT_SETTINGS,max_detections=32,inference_profile="square_letterbox_v1"),
                     "reviewed":True,"independence_attested":True}
        assessment={"revision":0,"campaign_id":"d"*64,"intake_evaluation_id":"e"*64,"evaluation_id":"f"*64}
        adoption={**assessment,"assessment_id":"1"*64,"reason":"synthetic adoption","limitations_acknowledged":True}
        cases=[("/operational/campaigns",declaration,"begin_operational_campaign"),
               (f"/versions/{version}/operational-assessment",assessment,"operational_assessment"),
               (f"/versions/{version}/operational-adopt",adoption,"adopt_operational"),
               ("/operational/rollback",{"revision":0,"reason":"restore anchor"},"rollback_operational")]
        for path,body,method in cases:
            with self.subTest(path=path),patch.object(model_lake.ModelLake,method) as action:
                url="/api/model-lake"+path
                reply=self.client.post(url,params=self.params,json=body)
                self.assertEqual(reply.status_code,403,reply.text)
                reply=self.client.post(url,params=self.params,json={**body,"observations":{"box.map50_95":1.0}},headers=self.headers)
                self.assertEqual(reply.status_code,422,reply.text)
                action.assert_not_called()
        from core.trainer.model_lake import ModelLakeError
        with patch.object(model_lake.ModelLake,"adopt_operational",side_effect=ModelLakeError("operational_adoption_ineligible")) as action:
            reply=self.client.post("/api/model-lake/versions/"+version+"/operational-adopt",params=self.params,
                                   json=adoption,headers=self.headers)
            self.assertEqual(reply.status_code,409,reply.text)
            action.assert_called_once_with(assessment["campaign_id"],assessment["intake_evaluation_id"],version,
                assessment["evaluation_id"],adoption["assessment_id"],revision=0,reason=adoption["reason"],
                limitations_acknowledged=True)

    def test_operational_preconditions_are_authorized_and_read_only(self):
        path="/api/model-lake/operational/preconditions"
        self.assertEqual(self.client.get(path,params=self.params).status_code,403)
        result=self.client.get(path,params=self.params,headers=self.headers)
        self.assertEqual(result.status_code,200,result.text)
        self.assertFalse(result.json()["can_declare"])
        self.assertEqual(result.json()["run_count"],0)
        self.assertTrue(result.json()["reasons"])
        self.assertFalse((self.project_storage.root/"model-lake-v1").exists())

    def test_bound_operational_runner_ignores_later_model_params_and_extras(self):
        from contextlib import nullcontext
        from importlib.util import find_spec, module_from_spec
        import sys
        from types import ModuleType
        from unittest.mock import Mock

        from PIL import Image

        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.operational_campaign import inference_parameters

        # Load the real runner in a temporary module scope. The mocked prediction
        # call does not need framework imports or Ultralytics storage.
        base = module_from_spec(find_spec("models.base"))
        yolo = module_from_spec(find_spec("models.yolo"))
        settings={**DEFAULT_SETTINGS,"image_size":192,"confidence_ppm":125000,"iou_ppm":350000,"max_detections":12,
                  "inference_profile":"square_letterbox_v1"}
        with (patch("core.models.yolo.configure_ultralytics", return_value=None),
              patch.dict(sys.modules, {"torch": ModuleType("torch"), "ultralytics": None,
                                       "models.base": base, "models.yolo": yolo})):
            base.__spec__.loader.exec_module(base)
            yolo.__spec__.loader.exec_module(yolo)
            runner = object.__new__(yolo.YOLOModelRunner)
            runner._model = Mock()
            runner.device = "cpu"
            runner.model_params = {"imgsz": 640, "conf": 0.95}
            runner._weights_cwd = nullcontext
            runner.bind_operational_settings(settings)
            runner.model_params.update(conf=0.9, iou=0.9)
            runner._run_predict(Image.new("RGB", (32, 32)), {"imgsz": 320, "conf": 0.8, "max_det": 99})
        observed=runner._model.predict.call_args.kwargs
        self.assertEqual({key:observed[key] for key in inference_parameters(settings)},inference_parameters(settings))
        self.assertEqual(observed["device"],"cpu")

    def test_registered_load_logs_failure_without_exposing_exception_to_session(self):
        from contextlib import ExitStack
        from threading import BoundedSemaphore
        from gui.web.backend.services import model_lake_inference as inference
        from gui.web.backend.session import SessionState
        session=SessionState()
        attempt=session.begin_ai_attempt({})
        slot=BoundedSemaphore(1)
        slot.acquire()
        with patch.object(inference,"LOAD_SLOT",slot), patch.object(
                inference.devices,"resolve",return_value="cpu"), patch.object(
                inference,"_runner",side_effect=RuntimeError("synthetic-loader-diagnostic")), patch(
                "gui.web.backend.api.ai._dispose_runner") as dispose, self.assertLogs(
                inference.__name__,level="WARNING") as logged:
            inference._load(session,None,{},None,None,"cpu",{}, {},attempt,0,None,ExitStack())
        dispose.assert_called_once_with(None)
        self.assertIn("synthetic-loader-diagnostic"," ".join(logged.output))
        self.assertEqual(session.ai_error_code,"annotation_load_failed")
        self.assertNotIn("synthetic-loader-diagnostic",session.ai_loading_message)
        self.assertFalse(session.ai_loading)
        self.assertTrue(slot.acquire(blocking=False))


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

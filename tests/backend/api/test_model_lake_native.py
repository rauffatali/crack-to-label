"""Native Model Lake qualification using disposable Trainer projects."""

import os
import sys
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import uuid

from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.api import ai, model_lake
from gui.web.backend.session import SessionState
from tests.backend.api import test_trainer_training_submissions as trainer_tests


@unittest.skipUnless(os.environ.get("CTL_QUALIFY_REAL_TRAINING") == "1", "explicit native application qualification")
class NativeModelLake(trainer_tests.ApplicationFixture, unittest.TestCase):
    exercise = trainer_tests.ApplicationNativeAcceptance.exercise
    _cancel_evaluation = trainer_tests.ApplicationNativeAcceptance._cancel_evaluation

    def check_live_application(self, *, baseline, candidate):
        pass

    def exercise_parent(self, model):
        body, trained, store, children = self.exercise(model=model, train_only=True)
        app = self.client.app
        app.include_router(model_lake.router)
        app.include_router(ai.router)
        session = SessionState(dataset_path=self.dataset, labels=["crack"], images=self.session.images,
                               app_state=SimpleNamespace(dataset_path=self.dataset))
        session.settings["ai"]["confidence"] = 0.001
        self.enterContext(patch.object(model_lake, "get_session", return_value=session))
        self.enterContext(patch.object(trainer_tests.trainer, "get_session", return_value=session))
        self.enterContext(patch.object(ai, "get_session", return_value=session))
        headers = {"X-Trainer-Control": self.client.get("/api/trainer/capabilities").json()["control_token"]}
        params = {"project_scope": self.scope}
        root = "/api/model-lake"

        def lake_post(path, payload, status):
            response = self.client.post(root + path, json=payload, params=params, headers=headers)
            self.assertEqual(response.status_code, status, response.text)
            return response.json()

        parent = lake_post("/versions", {"run_id": trained["run_id"], "role": "best"}, 201)
        cleanup_path = f"/api/trainer/storage/workspaces/{trained['run_id']}/reclaim"
        preview = self.client.get(cleanup_path, params=params, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertGreater(preview.json()["reclaimable_bytes"], parent["source"]["bytes"])
        confirmed = self.client.post(cleanup_path, headers=headers, json={**params,
            "preview_token": preview.json()["preview_token"]})
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        self.assertEqual(confirmed.json()["state"], "reclaimed")
        self.assertFalse((store._root / "work" / trained["run_id"] / "artifacts" / "best.pt").exists())
        historical = self.client.get(f"/api/trainer/runs/{trained['run_id']}/results", params=params)
        self.assertEqual(historical.status_code, 200, historical.text)
        self.assertEqual(historical.json()["workspace_state"], "reclaimed")
        self.assertEqual(historical.json()["checkpoints"]["best"]["availability"], "reclaimed")
        (self.weights / ("a" * 32 + ".pt")).unlink()
        body.pop("checkpoint_reference")
        body.update(submission_id=uuid.uuid4().hex, training_seed=9,
                    registered_parent={"version_id": parent["id"], "role": "best"})
        response = self.client.post("/api/trainer/submissions", json=body, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for job in self.poll(body, headers):
            if job["status"] in ("failed", "cancelled", "finished"):
                self.assertEqual(job["status"], "finished",
                                 (job, [child.diagnostic.decode(errors="replace") for child in children]))
                break

        child_run = TrainingRunStore.open(project=self.project_storage).get(job["run_id"]).to_dict()
        self.assertNotEqual(child_run["plan"]["plan_digest"], trained["plan"]["plan_digest"])
        self.assertEqual(child_run["plan"]["initialization"]["version_id"], parent["id"])
        response = self.client.get(f"/api/trainer/runs/{job['run_id']}/results", params=params)
        self.assertEqual(response.status_code, 200, response.text)
        evidence = response.json()["provenance"]["parent_checkpoint"]
        self.assertEqual((evidence["sha256"], evidence["version_id"]), (parent["source"]["sha256"], parent["id"]))
        self.assertGreater(evidence["parameters_changed"], 0)
        child = lake_post("/versions", {"run_id": job["run_id"], "role": "best"}, 201)
        self.assertNotEqual(child["source"]["sha256"], parent["source"]["sha256"])
        from core.trainer.model_lake import ModelLake

        reopened = ModelLake(self.project_storage)
        self.assertEqual(reopened.details(child["id"])["parent"], parent["id"])
        self.assertIsNone(reopened.snapshot()["active"])
        self.assertIsNone(reopened.snapshot()["baseline"])
        lake_post(f"/versions/{child['id']}/preview", {"revision": 2, "device": "cpu",
                                                    "trust_acknowledged": True}, 202)
        for _ in range(150):
            response = self.client.get(root, params=params, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            runtime = response.json()["runtime"]
            if not runtime["loading"]:
                break
            time.sleep(.2)
        self.assertIsNone(runtime["error"], runtime)
        self.assertEqual((runtime["version_id"], runtime["sha256"]), (child["id"], child["source"]["sha256"]))
        predicted = self.client.post("/api/ai/predict", json={"image_id": 0})
        self.assertEqual(predicted.status_code, 200, predicted.text)
        prediction = predicted.json()
        self.assertEqual(prediction["provenance"]["version_id"], child["id"])
        self.assertEqual(prediction["provenance"]["task"], "segment" if model.endswith("-seg.pt") else "detect")
        print("APP_REGISTERED_PARENT", {"model": model, "parent": parent["id"], "child": child["id"],
                                       "plan": child_run["plan"]["plan_digest"], "proof": evidence}, flush=True)

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU")
    def test_registered_parent_detection(self):
        self.exercise_parent("yolo11n.pt")

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU")
    def test_registered_parent_segmentation(self):
        self.exercise_parent("yolov8n-seg.pt")

    def exercise_model_lake(self, model, profile, device):
        self.exercise(model=model, profile=profile)
        store = TrainingRunStore.open(project=self.project_storage)
        records = [row.to_dict() for row in store.list_runs(limit=10)]
        trained, = [row for row in records if "evaluation" not in row]
        evaluated, = [row for row in records if "evaluation" in row]
        app = self.client.app
        app.include_router(model_lake.router)
        app.include_router(ai.router)
        app.include_router(ai.ws_router)
        session = SessionState(dataset_path=self.dataset, labels=["crack"], images=self.session.images,
                               app_state=SimpleNamespace(dataset_path=self.dataset))
        session.settings["ai"]["confidence"] = 0.001
        self.enterContext(patch.object(model_lake, "get_session", return_value=session))
        self.enterContext(patch.object(ai, "get_session", return_value=session))
        capabilities = self.client.get("/api/trainer/capabilities").json()
        headers = {"X-Trainer-Control": capabilities["control_token"]}
        params = {"project_scope": self.scope}
        root = "/api/model-lake"

        def post(path, body, status=200):
            response = self.client.post(root + path, json=body, params=params, headers=headers)
            self.assertEqual(response.status_code, status, response.text)
            return response.json()

        def inventory():
            response = self.client.get(root, params=params, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()

        baseline, candidate = [post("/versions", {"run_id": trained["run_id"], "role": role}, 201)["id"]
                               for role in ("best", "last")]
        self.assertIsNone(inventory()["active"])
        self.assertNotEqual(baseline, candidate)
        baseline_path, candidate_path = (f"/versions/{item}" for item in (baseline, candidate))
        first = post(baseline_path + "/evidence", {"run_id": evaluated["run_id"], "revision": 2})
        work = store._root / "work" / trained["run_id"]
        work.rename(self.workspace / "disposable-training-unavailable")
        evaluation = {"submission_id": uuid.uuid4().hex, "project_scope": self.scope,
                      "source_run_id": trained["run_id"], "model_version_id": candidate,
                      "checkpoint_role": "last", "dataset": "training_validation", "profile": profile,
                      "device": "cpu", "settings": {"image_size": 96}}
        response = self.client.post("/api/trainer/evaluations", json=evaluation, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for job in self.poll(evaluation, headers):
            if job["status"] in ("failed", "cancelled", "finished"):
                self.assertEqual(job["status"], "finished", job)
                break
        second = post(candidate_path + "/evidence", {"run_id": job["run_id"], "revision": 3})
        for name, run in (("baseline", evaluated["run_id"]), ("candidate", job["run_id"])):
            (store._root / "work" / run).rename(self.workspace / f"disposable-{name}-evaluation-unavailable")
        post(baseline_path + "/baseline", {**first, "revision": 4, "replace": False, "reason": "Initial reference"})
        post(baseline_path + "/select", {"revision": 5, "reason": "Initial annotation model"})
        post("/policy", {"revision": 6, "rules": [
            {"metric": "box.map50", "direction": "maximize", "minimum": 1.0, "required": True},
            {"metric": "box.map50_95", "direction": "minimize", "minimum": 1.0, "required": True}]})
        refused = post(candidate_path + "/assessment", {**second, "revision": 7})
        self.assertFalse(refused["eligible"], refused)
        error = post(candidate_path + "/promote",
                     {"revision": 8, "assessment_id": refused["id"], "reason": "Verify the policy gate"}, 409)
        self.assertEqual(error["detail"]["code"], "promotion_ineligible")
        post("/policy", {"revision": 8, "rules": [
            {"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}]})
        assessment = post(candidate_path + "/assessment", {**second, "revision": 9})
        self.assertTrue(assessment["eligible"], assessment)

        def loaded(path, version, revision, preview):
            import psutil
            from gui.web.backend.services.annotation_loading import registered_budget

            process = psutil.Process()
            resident_before = process.memory_info().rss
            peak_resident = resident_before
            post(path, {"revision": revision, "device": device, "trust_acknowledged": True}, 202)
            for _ in range(150):
                peak_resident = max(peak_resident, process.memory_info().rss)
                runtime = inventory()["runtime"]
                if not runtime["loading"]:
                    break
                time.sleep(0.2)
            self.assertIsNone(runtime["error"], runtime)
            self.assertEqual((runtime["version_id"], runtime["preview"]), (version, preview))
            self.assertEqual(runtime["device"], device)
            self.assertEqual(runtime["sha256"], next(item["sha256"] for item in inventory()["versions"]
                                                     if item["id"] == version))
            status = self.client.get("/api/ai/status").json()
            self.assertEqual(status["loaded_model"], runtime["loaded_model"])
            with self.client.websocket_connect("ws://127.0.0.1:7878/ws/ai/progress", headers={"Origin": "http://127.0.0.1:7878"}) as ws:
                self.assertEqual(ws.receive_json()["loaded_model"], status["loaded_model"])
            prediction = self.client.post("/api/ai/predict", json={"image_id": 0})
            self.assertEqual(prediction.status_code, 200, prediction.text)
            result = prediction.json()
            self.assertEqual(result["provenance"], status["loaded_model"])
            self.assertEqual(result["provenance"]["version_id"], version)
            self.assertEqual(result["provenance"]["project_scope"], self.scope)
            from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS
            identity = result["provenance"]
            expected_family = model.split("-")[0].removesuffix(".pt")[:-1]
            self.assertIn(model, CHECKPOINTS)
            self.assertEqual((identity["family"], identity["scale"], identity["task"]),
                             (expected_family, model.split("-")[0].removesuffix(".pt")[-1],
                              "segment" if model.endswith("-seg.pt") else "detect"))
            size = next(item["bytes"] for item in inventory()["versions"] if item["id"] == version)
            print("MODEL_LAKE_RESOURCE", {"resident_before": resident_before,
                  "sampled_peak": max(peak_resident, process.memory_info().rss),
                  "additional_budget": registered_budget(size), "device": device}, flush=True)
            self.assertTrue(result["boxes"])
            self.assertEqual(set(result["labels"]), {"crack"})
            self.assertEqual(bool(result["polygons"]), model.endswith("-seg.pt"))
            print("MODEL_LAKE_PREDICTION", runtime, {key: len(value) for key, value in result.items()
                                                   if isinstance(value, list)}, flush=True)
            return result

        post("/load", {"revision": 10, "device": device, "trust_acknowledged": False}, 422)
        loaded("/load", baseline, 10, False)
        loaded(candidate_path + "/preview", candidate, 10, True)
        self.assertEqual(inventory()["active"], baseline)
        loaded("/load", baseline, 10, False)
        self.check_live_application(baseline=baseline, candidate=candidate)
        post(candidate_path + "/promote", {"revision": 10, "assessment_id": assessment["id"], "reason": "Policy passed"})
        self.assertEqual(inventory()["runtime"]["version_id"], baseline)
        loaded("/load", candidate, 11, False)
        post("/rollback", {"revision": 11, "reason": "Restore previous annotation model"})
        loaded("/load", baseline, 12, False)
        self.assertEqual(inventory()["baseline"]["version_id"], baseline)
        self.assertEqual(inventory()["runtime"]["version_id"], baseline)

        if model.startswith("yolo26"):
            from core.trainer.model_lake import ModelLake
            lake = ModelLake(self.project_storage)
            artifact = lake.root / (inventory()["runtime"]["sha256"] + ".pt")
            intact = self.workspace / "intact-checkpoint.pt"
            artifact.rename(intact)
            try:
                artifact.write_bytes(b"corrupted")
                post("/load", {"revision": 12, "device": device, "trust_acknowledged": True}, 202)
                for _ in range(100):
                    failed = inventory()["runtime"]
                    if not failed["loading"]:
                        break
                    time.sleep(.1)
                self.assertEqual(failed["error"], "artifact_invalid", failed)
                self.assertEqual(failed["version_id"], baseline)
            finally:
                artifact.unlink(missing_ok=True)
                intact.rename(artifact)
            self._cancel_evaluation(evaluation, headers, during_publication=False)
            cancelled, = [row.to_dict() for row in store.list_runs(limit=10) if row.to_dict()["state"] == "CANCELLED"]
            post(candidate_path + "/evidence", {"run_id": cancelled["run_id"], "revision": 12}, 404)

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU")
    def test_windows_detection(self):
        self.exercise_model_lake("yolo11n.pt", "trusted-local-v1", "cpu")

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU")
    def test_windows_yolo26_segmentation(self):
        self.exercise_model_lake("yolo26s-seg.pt", "trusted-local-v1", "cpu")

    @unittest.skipUnless(sys.platform == "win32", "Windows CUDA")
    def test_windows_segmentation_cuda(self):
        self.exercise_model_lake("yolov8n-seg.pt", "trusted-local-v1", "cuda")

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_small_detection(self):
        self.exercise_model_lake("yolo11s.pt", "strict-linux-cpu-v1", "cpu")

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_yolo26_segmentation(self):
        self.exercise_model_lake("yolo26s-seg.pt", "strict-linux-cpu-v1", "cpu")

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_cross_run_independent_comparison(self):
        from PIL import Image, ImageDraw

        profile = "strict-linux-cpu-v1"
        model = "yolo11s.pt"
        self.exercise(model=model, profile=profile)
        store = TrainingRunStore.open(project=self.project_storage)
        first, = [run.to_dict() for run in store.list_runs(limit=10) if "evaluation" not in run.to_dict()]
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}

        def complete(endpoint, request):
            result = self.client.post("/api/trainer/" + endpoint, json=request, headers=headers)
            self.assertEqual(result.status_code, 202, result.text)
            for job in self.poll(request, headers):
                if job["status"] in ("failed", "cancelled", "finished"):
                    self.assertEqual(job["status"], "finished", job)
                    return job["run_id"]
            self.fail("Native job did not finish")

        other = self.proposal(self.session.images, profile=profile)
        other["model"] = model
        second = complete("submissions", other)
        self.assertNotEqual(first["run_id"], second)
        independent = []
        for index in range(3):
            name = f"images/model-lake-independent-{index}.png"
            image = Image.new("RGB", (96, 96), (12 + index, 40, 100))
            ImageDraw.Draw(image).rectangle((30, 30, 65, 65), fill=(195, 220, 247))
            image.save(self.dataset / name)
            self.write_annotation(name, "0 0.5 0.5 0.375 0.375\n")
            self.session.images.append(name)
            self.approve(name)
            independent.append(name)
        snapshot = self.proposal(independent, profile=profile)["snapshot_id"]
        from core.trainer.model_lake import ModelLake
        lake = ModelLake(self.project_storage)
        evidence = []
        for run_id in (first["run_id"], second):
            version = lake.register(run_id, "best")["id"]
            evaluated = complete("evaluations", {"submission_id": uuid.uuid4().hex,
                "project_scope": self.scope, "source_run_id": run_id, "model_version_id": version,
                "checkpoint_role": "best", "dataset": "independent_test", "snapshot_id": snapshot,
                "device": "cpu", "profile": profile, "settings": {"image_size": 96}})
            evidence.append((version, lake.attach(version, evaluated, revision=lake.snapshot()["revision"])))
        (baseline, baseline_eval), (candidate, candidate_eval) = evidence
        lake.set_baseline(baseline, baseline_eval, revision=4, replace=False, reason="Reference on the held-out snapshot")
        lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}], revision=5)
        assessment = lake.assess(candidate, candidate_eval, revision=6)
        self.assertEqual(assessment["comparability"], {"classification": "strict", "differences": []})
        outcome, = assessment["outcomes"]
        self.assertIsNotNone(outcome["improvement"])
        self.assertEqual(assessment["eligible"], outcome["candidate"] >= outcome["baseline"])
        if assessment["eligible"]:
            lake.promote(candidate, assessment["id"], revision=7, reason="Passed held-out no-regression policy")
            self.assertEqual(lake.snapshot()["active"], candidate)
        else:
            from core.trainer.model_lake import ModelLakeError
            with self.assertRaises(ModelLakeError) as error:
                lake.promote(candidate, assessment["id"], revision=7, reason="Verify measured regression is blocked")
            self.assertEqual(error.exception.code, "promotion_ineligible")
            self.assertIsNone(lake.snapshot()["active"])
        print("MODEL_LAKE_CROSS_RUN", {"baseline_run": first["run_id"], "candidate_run": second,
              "snapshot": snapshot, "assessed": assessment}, flush=True)

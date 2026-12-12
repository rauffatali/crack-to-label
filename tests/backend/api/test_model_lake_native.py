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

    def _check_linked_test_reads(self, trained, evaluated, headers):
        from core.trainer import training_result_manifest as manifests, training_workspace as workspace
        self.wait_for_job()
        params = {"project_scope": self.scope}
        source = trained["run_id"]
        evaluation = evaluated["run_id"]
        intent = evaluated["evaluation"]
        route = "/api/trainer/test-evaluations"
        linked_params = {**params, "source_run_id": source, "limit": 1}
        full = self.client.get(f"/api/trainer/runs/{evaluation}/results", params=params)
        self.assertEqual(full.status_code, 200, full.text)
        instance_classes = full.json()["metrics"]["classes"]
        self.assertTrue(instance_classes)
        # Only the advisory index, not execution artifacts, may be absent.
        # Both display readers still hash the retained scientific metadata.
        with patch.object(workspace, "inventory", side_effect=AssertionError("indexed read must not hash workspace")):
            library = self.client.get("/api/trainer/model-library", params={**params, "summary": True}, headers=headers)
            self.assertEqual(library.status_code, 200, library.text)
            catalog = library.json()
            self.assertEqual(catalog["unavailable_tests"], [])
            row, = catalog["test_results"]
            self.assertEqual(row["evaluation_run_id"], evaluation)
            self.assertEqual(row["source_output_sha256"], trained["result"]["output_sha256"])
            self.assertEqual(row["checkpoint_sha256"], intent["checkpoint_sha256"])
            self.assertEqual(row["checkpoint_role"], intent["checkpoint_role"])
            self.assertEqual(row["verification"], "recorded")
            self.assertFalse(catalog["evaluation_pending"])
            linked = self.client.get(route, params=linked_params, headers=headers)
            self.assertEqual(linked.status_code, 200, linked.text)
            self.assertNotIn("instance_classes", row)
            self.assertEqual(linked.json()["items"], [{**row, "instance_classes": instance_classes}])
            self.assertEqual(linked.json()["unavailable"], [])
            self.assertIsNone(linked.json()["next_after_run_id"])
            self.assertFalse(linked.json()["evaluation_pending"])
        self.assertEqual(self.client.get(route, params={**linked_params, "after_run_id": source},
                                         headers=headers).status_code, 409)
        self.assertEqual(self.client.get(route, params={**linked_params, "source_run_id": evaluation},
                                         headers=headers).status_code, 404)
        history = self.client.get("/api/trainer/history", headers=headers, params={
            **params, "run_limit": 1, "submission_limit": 1})
        self.assertEqual(history.status_code, 200, history.text)
        value = history.json()
        self.assertEqual({item["run_id"] for item in value["runs"]}, {source, evaluation})
        item = next(item for item in value["submissions"] if item["run_id"] == evaluation)
        self.assertEqual(item["evaluation_source_run_id"], source)
        self.assertEqual(item["evaluation_dataset"], "independent_test")
        self.assertEqual(item["evaluation_checkpoint_role"], intent["checkpoint_role"])
        self.assertEqual(value["next_after_run_id"], evaluation)
        index = self.project_storage.root / manifests.NAME / (evaluation + ".json")
        self.assertTrue(index.is_file())
        index.unlink()
        pending = self.client.get(route, params=linked_params, headers=headers)
        self.assertEqual(pending.status_code, 200, pending.text)
        self.assertEqual(pending.json()["items"], [])
        self.assertEqual(pending.json()["pending_summaries"], 1)
        recovered = self.client.get(route, params={**linked_params, "backfill": True}, headers=headers)
        self.assertEqual(recovered.status_code, 200, recovered.text)
        self.assertEqual(recovered.json()["items"], [{**row, "verification": "verified",
                                                      "instance_classes": instance_classes}])
        self.assertTrue(index.is_file())
        self.assertEqual(recovered.json()["pending_summaries"], 0)

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU qualification")
    def test_yolo11n_linked_test_results(self):
        self._exercise_linked_test_results()

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU qualification")
    def test_local_shared_preparation_and_evaluation_after_artifact_cleanup(self):
        self._exercise_linked_test_results(local=True)

    def _exercise_linked_test_results(self, *, local=False):
        import json
        from PIL import Image, ImageDraw

        training_body, trained, store, children = self.exercise(model="yolo11n.pt", train_only=True,
            research=local, local_epochs=1 if local else None)
        self.wait_for_job()
        if local:
            from core.trainer import training_submission_store as receipts, provider_dataset_publication as publication
            record, _ = receipts.get(store, training_body["submission_id"])
            entry = {"kind": "submission", "id": record["submission_id"], "revision": record["revision"],
                     "run_id": trained["run_id"], "run_revision": trained["revision"]}
            request = {"project_scope": self.scope, "expected_revision": 0, "entries": [entry]}
            headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
            home = store._root / "work" / trained["run_id"]
            weights = {role: (home / "artifacts" / (role + ".pt")).read_bytes() for role in ("best", "last")}
            preview = self.client.post("/api/trainer/artifact-cleanup/preview", json=request, headers=headers)
            self.assertEqual(preview.status_code, 200, preview.text)
            self.assertGreater(preview.json()["reclaimable_bytes"], 0)
            cleaned = self.client.post("/api/trainer/artifact-cleanup/confirm",
                json={**request, "preview_token": preview.json()["preview_token"]}, headers=headers)
            self.assertEqual(cleaned.status_code, 200, cleaned.text)
            self.assertEqual(list((home / "inputs").iterdir()), [])
            for role, raw in weights.items():
                self.assertEqual((home / "artifacts" / (role + ".pt")).read_bytes(), raw)
            from core.trainer import training_workspace as workspace
            with patch.object(workspace, "inventory", side_effect=AssertionError("indexed read must not hash workspace")):
                recorded = self.client.get("/api/trainer/model-library",
                    params={"project_scope": self.scope, "summary": True}, headers=headers)
                self.assertEqual(recorded.status_code, 200, recorded.text)
                row, = recorded.json()["items"]
                self.assertEqual(row["artifact_cleanup_state"], "cleared")
                self.assertNotIn("workspace_state", row)
            full = self.client.get("/api/trainer/runs/" + trained["run_id"] + "/results",
                params={"project_scope": self.scope})
            self.assertEqual(full.status_code, 200, full.text)
            self.assertEqual(full.json()["artifact_cleanup_state"], "cleared")
            destination = self.project_storage.provider_dataset_destination()
            dataset = publication.read_publication(destination, record["publication_id"], include_assets=False)
            self.assertEqual(json.loads(dataset.manifest)["provenance"]["preparation_contract"],
                             "ultralytics-shared-png-vectors-v2")
        members = []
        annotations = []
        for index in range(3):
            relative = f"test/images/held-out-{index}.png"
            path = self.dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (96, 96), (75 + index, 25, 30))
            ImageDraw.Draw(image).rectangle((28, 28, 65, 67), fill=(230, 231, 232))
            image.save(path)
            self.write_annotation(relative, "0 0.5 0.5 0.375 0.375\n")
            polygon = self.annotation_path(relative).parents[2] / "mask" / "yolo" / self.annotation_path(relative).name
            polygon.parent.mkdir(parents=True, exist_ok=True)
            polygon.write_text("0 0.3125 0.3125 0.6875 0.3125 0.6875 0.6875 0.3125 0.6875\n", encoding="ascii")
            for kind, geometry in (
                ("bbox", {"bbox_xyxy": [30, 30, 66, 66]}),
                ("polygon", {"polygon": [[30, 30], [66, 30], [66, 66], [30, 66]]}),
            ):
                annotations.append({"image_id": relative, "annotation_format": kind, "canonical_label": "crack",
                                    "instance_id": 1, "geometry": geometry, "needs_review": False,
                                    "review_status": "reviewed",
                                    "provenance": {"origin": "manual", "human_modified": True}})
            self.session.images.append(relative)
            members.append(relative)
        (polygon.parents[2] / "METADATA.json").write_text(json.dumps({"annotations": annotations}), encoding="utf-8")
        for relative in members:
            self.approve(relative)
        held_out = self.client.get("/api/trainer/held-out-candidates", params={"project_scope": self.scope})
        self.assertEqual(held_out.status_code, 200, held_out.text)
        rows = held_out.json()["items"]
        self.assertEqual(len(rows), len(members))
        self.assertTrue(all(row["eligible"] for row in rows))
        spec = self.client.post("/api/trainer/selected-snapshot-specifications", json={
            "project_scope": self.scope, "dataset_binding": held_out.json()["dataset_binding"],
            "members": [{"stable_image_id": row["stable_image_id"], "current_raw_identity": row["current_raw_identity"],
                         "approval_state": row["approval_state"]} for row in rows]})
        self.assertEqual(spec.status_code, 200, spec.text)
        frozen = self.client.post("/api/trainer/snapshots", json={"spec": spec.json()})
        self.assertIn(frozen.status_code, (200, 201), frozen.text)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        body = {"submission_id": uuid.uuid4().hex, "project_scope": self.scope,
                "source_run_id": trained["run_id"], "checkpoint_role": "last", "dataset": "independent_test",
                "snapshot_id": frozen.json()["snapshot_id"], "profile": "trusted-local-v1", "device": "cpu",
                "settings": {"image_size": 96}}
        geometry_params = {"project_scope": self.scope, "source_run_id": trained["run_id"],
                           "snapshot_id": frozen.json()["snapshot_id"]}
        self.assertEqual(self.client.get("/api/trainer/evaluation-geometry", params=geometry_params).status_code, 403)
        diagnostics = self.client.get("/api/trainer/evaluation-geometry", params=geometry_params, headers=headers)
        self.assertEqual(diagnostics.status_code, 200, diagnostics.text)
        self.assertEqual(diagnostics.json()["issues"], [])
        self.assertEqual(diagnostics.json()["images"], 3)
        response = self.client.post("/api/trainer/evaluations", json=body, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["evaluation_dataset"], "independent_test")
        for job in self.poll(body, headers):
            if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertEqual(job["status"], "finished", job)
                break
        evaluated = store.get(job["run_id"]).to_dict()
        self.assertEqual(evaluated["state"], "SUCCEEDED")
        self._check_linked_test_reads(trained, evaluated, headers)
        validation_body = {**body, "submission_id": uuid.uuid4().hex, "dataset": "training_validation"}
        validation_body.pop("snapshot_id")
        response = self.client.post("/api/trainer/evaluations", json=validation_body, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for validation_job in self.poll(validation_body, headers):
            if validation_job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertEqual(validation_job["status"], "finished", validation_job)
                break
        self.wait_for_job()
        from core.trainer import training_workspace as workspace
        params = {"project_scope": self.scope}
        def retained_classes(run_id):
            full = self.client.get(f"/api/trainer/runs/{run_id}/results", params=params)
            self.assertEqual(full.status_code, 200, full.text)
            return full.json()["metrics"]["classes"]
        validation_classes = retained_classes(validation_job["run_id"])
        test_classes = retained_classes(evaluated["run_id"])
        self.assertTrue(validation_classes)
        self.assertTrue(test_classes)
        with patch.object(workspace, "inventory", side_effect=AssertionError("indexed read must not hash workspace")):
            library = self.client.get("/api/trainer/model-library", params={**params, "summary": True}, headers=headers)
            self.assertEqual(library.status_code, 200, library.text)
            catalog = library.json()
            self.assertEqual(catalog["unavailable_tests"], [])
            self.assertEqual([row["evaluation_run_id"] for row in catalog["test_results"]], [evaluated["run_id"]])
            row, = catalog["validation_results"]
            self.assertEqual(row["dataset"], "training_validation")
            self.assertEqual(row["evaluation_run_id"], validation_job["run_id"])
            self.assertEqual(row["source_output_sha256"], trained["result"]["output_sha256"])
            linked = self.client.get("/api/trainer/test-evaluations", params={
                **params, "source_run_id": trained["run_id"], "include_validation": True}, headers=headers)
            self.assertEqual(linked.status_code, 200, linked.text)
            self.assertNotIn("instance_classes", row)
            self.assertEqual(linked.json()["validation_items"], [{**row, "instance_classes": validation_classes}])
            self.assertEqual(linked.json()["items"], [{**catalog["test_results"][0], "instance_classes": test_classes}])
        comparison = self.client.get("/api/trainer/test-evaluations", params=params)
        self.assertEqual(comparison.status_code, 200, comparison.text)
        self.assertEqual([row["evaluation_run_id"] for row in comparison.json()["items"]], [evaluated["run_id"]])
        if local:
            self.assertEqual(publication.diagnose(destination)["reservations"], 2)
            # Clear artifacts must not prevent subsequent registration or attachment
            # of a genuine held-out evaluation for the retained checkpoint.
            import hashlib
            self.client.app.include_router(model_lake.router)
            session = SessionState(dataset_path=self.dataset, labels=["crack"], images=self.session.images,
                                   app_state=SimpleNamespace(dataset_path=self.dataset))
            self.enterContext(patch.object(model_lake, "get_session", return_value=session))
            registered = self.client.post("/api/model-lake/versions", params=params, headers=headers,
                                          json={"run_id": trained["run_id"], "role": "last"})
            self.assertEqual(registered.status_code, 201, registered.text)
            version = registered.json()
            self.assertEqual(version["source"]["classes"], ["crack"])
            self.assertEqual(version["source"]["sha256"], hashlib.sha256(weights["last"]).hexdigest())
            attached = self.client.post(f"/api/model-lake/versions/{version['id']}/evidence", params=params,
                                       headers=headers, json={"run_id": evaluated["run_id"], "revision": 1})
            self.assertEqual(attached.status_code, 200, attached.text)
            best = self.client.post("/api/model-lake/versions", params=params, headers=headers,
                                    json={"run_id": trained["run_id"], "role": "best"})
            self.assertEqual(best.status_code, 201, best.text)
            self.assertEqual(best.json()["source"]["sha256"], hashlib.sha256(weights["best"]).hexdigest())
            from core.trainer.model_lake import ModelLake
            lake = ModelLake(self.project_storage)
            self.assertIsNone(lake.snapshot()["active"])
            self.assertTrue(lake.details(version["id"])["evaluations"])
            # Unregistration removes eligibility, not provenance or custody.
            version_id = version["id"]
            route = f"/api/model-lake/versions/{version_id}/unregister"
            prior = lake.snapshot()
            revision = prior["revision"]
            self.assertEqual(self.client.post(route, params=params, json={"revision": revision}).status_code, 403)
            stale = self.client.post(route, params=params, headers=headers, json={"revision": revision - 1})
            self.assertEqual(stale.status_code, 409, stale.text)
            self.assertEqual(stale.json()["detail"]["code"], "stale_revision")
            config = {"model_lake_scope": self.scope, "model_version_id": version_id}
            with patch.object(session, "ai_active_config", config):
                blocked = self.client.post(route, params=params, headers=headers, json={"revision": revision})
                self.assertEqual(blocked.status_code, 409, blocked.text)
                self.assertEqual(blocked.json()["detail"]["code"], "unregister_loaded")
            with patch.object(session, "ai_loading", True), patch.object(session, "ai_config", config):
                blocked = self.client.post(route, params=params, headers=headers, json={"revision": revision})
                self.assertEqual(blocked.status_code, 409, blocked.text)
                self.assertEqual(blocked.json()["detail"]["code"], "unregister_loaded")
            removed = self.client.post(route, params=params, headers=headers, json={"revision": revision})
            self.assertEqual(removed.status_code, 200, removed.text)
            self.assertEqual(removed.json()["status"], "unregistered")
            retained = ModelLake(self.project_storage).snapshot()
            self.assertEqual(retained["versions"][version_id]["source"], prior["versions"][version_id]["source"])
            self.assertEqual(retained["versions"][version_id]["evaluations"], prior["versions"][version_id]["evaluations"])
            self.assertEqual(retained["capacity"]["artifact_bytes"], prior["capacity"]["artifact_bytes"])
            inventory = self.client.get("/api/model-lake", params=params, headers=headers)
            self.assertEqual(inventory.status_code, 200, inventory.text)
            self.assertEqual([item["id"] for item in inventory.json()["versions"]], [best.json()["id"]])
            unavailable = self.client.get(f"/api/model-lake/versions/{version_id}", params=params, headers=headers)
            self.assertEqual(unavailable.status_code, 404, unavailable.text)
            restored = self.client.post("/api/model-lake/versions", params=params, headers=headers,
                                        json={"run_id": trained["run_id"], "role": "last"})
            self.assertEqual(restored.status_code, 201, restored.text)
            self.assertEqual(restored.json()["id"], version_id)
            self.assertEqual(restored.json()["status"], "candidate")
            self.assertEqual(restored.json()["evaluations"], prior["versions"][version_id]["evaluations"])
            self.assertEqual(lake.snapshot()["events"][-1]["action"], "reregister")
            self.assertEqual(lake.snapshot()["capacity"]["artifact_bytes"], prior["capacity"]["artifact_bytes"])
            self.assertEqual(list((home / "inputs").iterdir()), [])
            for role, raw in weights.items():
                self.assertEqual((home / "artifacts" / (role + ".pt")).read_bytes(), raw)

    @unittest.skipUnless(sys.platform == "win32", "Windows CPU qualification")
    def test_held_out_crack_shape_pipeline(self):
        import json
        from csv import DictReader
        from PIL import Image, ImageDraw

        _, trained, store, children = self.exercise(model="yolov8n-seg.pt", train_only=True)
        annotations = []
        members = []
        for index in range(3):
            relative = f"test/images/crack-{index}.png"
            path = self.dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (96, 96), (70+index, 20, 30))
            ImageDraw.Draw(image).rectangle((30,30,65,65),fill=(240,240,240))
            image.save(path)
            self.write_annotation(relative, "0 0.5 0.5 0.375 0.375\n")
            polygon = self.annotation_path(relative).parents[2] / "mask" / "yolo" / self.annotation_path(relative).name
            polygon.parent.mkdir(parents=True, exist_ok=True)
            polygon.write_text("0 0.3125 0.3125 0.6875 0.3125 0.6875 0.6875 0.3125 0.6875\n",encoding="ascii")
            for kind, geometry in (
                ("bbox", {"bbox_xyxy": [30, 30, 66, 66]}),
                ("polygon", {"polygon": [[30, 30], [66, 30], [66, 66], [30, 66]]}),
            ):
                annotations.append({"image_id": relative, "annotation_format": kind, "canonical_label": "crack",
                                    "instance_id": 1, "geometry": geometry, "needs_review": False,
                                    "review_status": "reviewed",
                                    "provenance": {"origin": "manual", "human_modified": True}})
            self.session.images.append(relative)
            members.append(relative)
        (polygon.parents[2] / "METADATA.json").write_text(json.dumps({"annotations": annotations}), encoding="utf-8")
        for relative in members:
            self.approve(relative)
        held_out = self.client.get("/api/trainer/held-out-candidates",params={"project_scope":self.scope})
        self.assertEqual(held_out.status_code,200,held_out.text)
        self.assertEqual(held_out.json()["total_test_images"],3)
        members = held_out.json()["items"]
        self.assertTrue(all(row["eligible"] for row in members))
        spec = self.client.post("/api/trainer/selected-snapshot-specifications", json={
            "project_scope": self.scope, "dataset_binding": held_out.json()["dataset_binding"],
            "members":[{"stable_image_id":r["stable_image_id"],"current_raw_identity":r["current_raw_identity"],
                        "approval_state":r["approval_state"]} for r in members]})
        self.assertEqual(spec.status_code,200,spec.text)
        frozen = self.client.post("/api/trainer/snapshots",json={"spec":spec.json()})
        self.assertIn(frozen.status_code,(200,201),frozen.text)
        snapshot = frozen.json()["snapshot_id"]
        profile = {"schema_version":1,"boundary_tolerance_pixels":1,"cldice_labels":["crack"]}
        cap = self.client.get("/api/trainer/capabilities").json()
        headers={"X-Trainer-Control":cap["control_token"]}
        body={"submission_id":uuid.uuid4().hex,"project_scope":self.scope,"source_run_id":trained["run_id"],
              "checkpoint_role":"best","dataset":"independent_test","snapshot_id":snapshot,
              "profile":"trusted-local-v1","device":"cpu",
              "settings":{"image_size":96,"max_detections":32,"shape_metrics":profile}}
        reply=self.client.post("/api/trainer/evaluations",json=body,headers=headers)
        self.assertEqual(reply.status_code,202,reply.text)
        for job in self.poll(body,headers):
            if job["status"] in ("failed","cancelled","finished","requires_intervention"):
                self.assertEqual(job["status"],"finished",
                    (job,[child.diagnostic.decode(errors="replace") for child in children]))
                break
        params={"project_scope":self.scope}
        url=f"/api/trainer/runs/{job['run_id']}/results"
        reply=self.client.get(url,params=params)
        self.assertEqual(reply.status_code,200,reply.text)
        result=reply.json()
        self.assertEqual(result["evaluation"]["selection"]["snapshot_id"],snapshot)
        self.assertEqual(result["metrics"]["schema_version"],3)
        pixels=result["pixel_metrics"]
        self.assertEqual(pixels["shape_profile"],profile)
        cls=pixels["classes"][0]
        self.assertEqual(len(cls["per_image"]),3)
        self.assertEqual(cls["shape_metrics"]["foreground_positive"]["cldice"]["image_count"],3)
        self.assertTrue(all(row["shape_preview"]["width"]==96 for row in cls["per_image"]))
        csv=self.client.get(url,params={**params,"format":"csv"})
        self.assertEqual(csv.status_code,200,csv.text)
        rows=list(DictReader(csv.text.splitlines()))
        self.assertTrue(any(row["shape_metric"]=="cldice" for row in rows))
        comparison=self.client.get("/api/trainer/test-evaluations",params=params)
        self.assertEqual(comparison.status_code,200,comparison.text)
        projected=comparison.json()["items"]
        self.assertEqual(len(projected),1)
        self.assertEqual(projected[0]["evaluation_run_id"],job["run_id"])
        self.assertEqual(projected[0]["classes"][0]["shape"],cls["shape_metrics"]["foreground_positive"])
        library = self.client.get("/api/trainer/model-library", params=params)
        self.assertEqual(library.status_code, 200, library.text)
        catalog = library.json()
        completed, = catalog["items"]
        self.assertEqual(completed["run_id"], trained["run_id"])
        self.assertEqual(completed["result_kind"], "training")
        best = next(row for row in completed["checkpoints"] if row["role"] == "best")
        self.assertEqual(best["sha256"], result["evaluation"]["checkpoint_sha256"])
        self.assertIsNotNone(best["validation"]["mask"])
        self.assertEqual(catalog["test_results"], projected)
        self.assertEqual(catalog["unavailable_tests"], [])
        self.assertIsNone(catalog["next_after_run_id"])
        self._check_linked_test_reads(trained, store.get(job["run_id"]).to_dict(), headers)
        app=self.client.app
        app.include_router(model_lake.router)
        session=SessionState(dataset_path=self.dataset,labels=["crack"],images=self.session.images,
                             app_state=SimpleNamespace(dataset_path=self.dataset))
        self.enterContext(patch.object(model_lake,"get_session",return_value=session))
        registered=self.client.post("/api/model-lake/versions",params=params,headers=headers,
                                    json={"run_id":trained["run_id"],"role":"best"})
        self.assertEqual(registered.status_code,201,registered.text)
        version=registered.json()["id"]
        attached=self.client.post(f"/api/model-lake/versions/{version}/evidence",params=params,headers=headers,
                                  json={"run_id":job["run_id"],"revision":1})
        self.assertEqual(attached.status_code,200,attached.text)
        from core.trainer.model_lake import ModelLake
        detail=ModelLake(self.project_storage).details(version)
        self.assertTrue(detail["evaluations"])
        self.assertIsNone(ModelLake(self.project_storage).snapshot()["active"])
        print("HELD_OUT_SHAPE_NATIVE_VERIFIED",json.dumps({"images":3,"metrics":cls["shape_metrics"]["foreground_positive"],
              "comparison":projected[0]["comparison_group"],"registered":version}),flush=True)

    def check_live_application(self, *, baseline, candidate):
        pass

    def exercise_parent(self, model):
        body, trained, store, children = self.exercise(model=model, train_only=True)
        app = self.client.app
        app.include_router(model_lake.router)
        app.include_router(ai.router)
        session = SessionState(dataset_path=self.dataset, labels=["crack"], images=self.session.images,
                               app_state=SimpleNamespace(dataset_path=self.dataset))
        self.addCleanup(session.reset)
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
        self.addCleanup(session.reset)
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

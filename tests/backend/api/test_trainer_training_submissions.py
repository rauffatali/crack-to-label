"""HTTP admission and opt-in native training on disposable registered projects."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from csv import DictReader
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from core.trainer.training_run_store import TrainingRunStore
from core.trainer import provider_dataset_publication as publications
from core.trainer import training_plan, training_run as domain, training_submission_store as receipts
from gui.web.backend.api import trainer
from gui.web.backend.local_security import install_local_security
from gui.web.backend.schemas import TrainerStartRequest
from gui.web.backend.services import training_submissions
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_capacity import extended_workload, mock_virtual_memory


class ApplicationFixture(SnapshotFixture):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        self.scope = self.project_storage.scope_id
        self.weights = self.workspace / "managed"
        self.weights.mkdir()
        self.reference = "managed:" + "a" * 32 + ".pt"
        self.enterContext(patch.object(trainer, "get_session", return_value=self.session))
        self.enterContext(patch.object(training_submissions, "managed_weights_root", return_value=self.weights))
        self.jobs = training_submissions.TrainingSubmissions()
        self.addCleanup(self.jobs.close)
        self.client = self.client_for(self.jobs)

    def client_for(self, jobs, peer="127.0.0.1"):
        app = FastAPI()
        app.include_router(trainer.router)
        install_local_security(app)
        app.state.training_submissions = jobs
        return self.enterContext(TestClient(app, base_url="http://127.0.0.1:7878", client=(peer, 45000)))

    def proposal(self, members, *, device="cpu", profile="trusted-local-v1", epochs=1, research=False):
        inventory = self.client.get("/api/trainer/inventory", params={"eligible": True, "page_size": 112}).json()
        ids = [item["stable_image_id"] for item in inventory["items"] if item["normalized_rel_path"] in members]
        self.assertEqual(len(ids), len(members))
        spec = self.client.post("/api/trainer/snapshot-specifications",
                                json={"inventory_token": inventory["inventory_token"], "stable_image_ids": ids})
        self.assertEqual(spec.status_code, 200, spec.text)
        snapshot = self.client.post("/api/trainer/snapshots", json={"spec": spec.json()})
        self.assertIn(snapshot.status_code, (200, 201), snapshot.text)
        return {"submission_id": uuid.uuid4().hex, "project_scope": self.scope,
                "snapshot_id": snapshot.json()["snapshot_id"], "model": "yolov8n.pt", "profile": profile,
                "workload": "research" if research else "smoke", "device": device,
                "checkpoint_reference": self.reference, "epochs": epochs, "batch_size": 2, "training_seed": 7,
                "split": {"kind": "explicit", "policy_version": 1, "train_member_ids": ids[:-2],
                          "validation_member_ids": ids[-2:]}}

    def poll(self, body, headers, *, attempts=300):
        for _ in range(attempts):
            response = self.client.get("/api/trainer/submissions/" + body["submission_id"],
                                       params={"project_scope": self.scope}, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            yield response.json()
            time.sleep(.6)
        self.fail("Training exceeded the bounded qualification window")

    def wait_for_job(self, owner=None):
        thread = (owner or self.jobs)._thread
        self.assertIsNotNone(thread)
        thread.join(timeout=240)
        self.assertFalse(thread.is_alive())

    def prepare_and_reclaim(self, body, headers):
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training",
                                       intent=TrainerStartRequest.model_validate(body).model_dump(mode="json"))
        url = f"/api/trainer/submissions/{body['submission_id']}"
        action = {"project_scope": self.scope, "expected_revision": record["revision"]}
        reply = self.client.post(url + "/resume-preparation", json=action, headers=headers)
        self.assertEqual(reply.status_code, 202, reply.text)
        self.wait_for_job()
        state = self.client.get(url, params={"project_scope": self.scope}, headers=headers).json()
        self.assertEqual(state["status"], "preparation_ready", state)
        publication_id = state["preparation"]["publication_id"]
        destination = self.project_storage.provider_dataset_destination()
        committed = publications.read_publication(destination, publication_id, include_assets=False)
        reclamation = f"/api/trainer/storage/publications/{publication_id}/reclaim"
        preview = self.client.get(reclamation, params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertIsNone(preview.json()["preview_token"])
        self.assertIn("pending_preparation", preview.json()["blocking_reasons"])
        action["expected_revision"] = state["revision"]
        reply = self.client.post(url + "/abandon", json=action, headers=headers)
        self.assertEqual(reply.status_code, 200, reply.text)
        preview = self.client.get(reclamation, params={"project_scope": self.scope}, headers=headers)
        token = preview.json()["preview_token"]
        reply = self.client.post(reclamation, json={"project_scope": self.scope, "preview_token": token},
                                 headers=headers)
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json()["state"], "reclaimed")
        self.assertIsNone(publications.read_publication(destination, publication_id))
        return committed, token


def association_fixture(scope, submission_id=None, *, epochs=1):
    """A pinned plan and matching structural request for store transaction tests."""
    from core.trainer.checkpoint_identity import checkpoint_identity_from_dict
    from core.trainer.training_workspace import ExecutionRequest
    from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values, wire_from_values

    model = "yolov8n.pt"
    pin = training_submissions.CHECKPOINTS[model]
    values = intent_values(epochs=epochs)
    values["checkpoint_identity"] = checkpoint_identity_from_dict(checkpoint_wire(pin.byte_count, pin.sha256))
    wire = wire_from_values(values)
    plan = training_plan.training_plan_from_dict(wire)
    split = wire["split_plan"]
    body = {"project_scope": scope, "submission_id": submission_id or uuid.uuid4().hex,
            "snapshot_id": wire["snapshot_id"], "model": model, "profile": "strict-linux-cpu-v1",
            "device": "cpu", "workload": "smoke", "checkpoint_reference": "managed:" + "a" * 32 + ".pt",
            "epochs": epochs, "batch_size": 2, "training_seed": 7,
            "split": {**split["split_policy"], "train_member_ids": split["train_member_ids"],
                      "validation_member_ids": split["validation_member_ids"]}}
    execution = ExecutionRequest(domain._canonical({
        "schema_version": 1, "kind": domain.PROVIDER_KIND, "plan": wire, "publication_id": "b" * 64,
        "manifest_sha256": "c" * 64, "model": {"resource_name": model, "checkpoint_input": model},
        "recipe": wire["training_config"], "files": [],
    }), ())
    return body, plan, {"execution_request": execution, "request_sha256": execution.sha256, "publication_id": "b" * 64}


class ApplicationAdmissionTests(ApplicationFixture, unittest.TestCase):
    def test_unused_snapshot_cleanup_http_requires_review_and_preserves_source(self):
        frozen = self.materialize()
        identifier = frozen.manifest.snapshot_id
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        params = {"project_scope": self.scope}
        endpoint = f"/api/trainer/storage/snapshots/{identifier}/reclaim"
        before = [(self.dataset / name, (self.dataset / name).read_bytes()) for name in self.images]
        response = self.client.get(endpoint, params=params, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        proposal = response.json()
        self.assertEqual(proposal["kind"], "snapshot")
        self.assertGreater(proposal["reclaimable_bytes"], 0)
        rejected = self.client.post(endpoint, json={**params, "preview_token": "a"*64}, headers=headers)
        self.assertEqual(rejected.status_code, 409, rejected.text)
        result = self.client.post(endpoint, json={**params, "preview_token": proposal["preview_token"]}, headers=headers)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["state"], "reclaimed")
        storage = self.client.get("/api/trainer/storage", params=params, headers=headers)
        self.assertEqual(storage.status_code, 200, storage.text)
        row = next(item for item in storage.json()["items"] if item["id"] == identifier)
        self.assertFalse(row["reclaimable"])
        self.assertEqual(row["state"], "reclaimed")
        unavailable = self.client.get(f"/api/trainer/snapshot-library/{identifier}", params=params, headers=headers)
        self.assertEqual(unavailable.status_code, 409, unavailable.text)
        self.assertTrue(all(path.read_bytes() == data for path, data in before))

    def test_evaluation_status_read_does_not_open_storage_or_discover_compute(self):
        from gui.web.backend.schemas import TrainerEvaluationRequest
        intent = TrainerEvaluationRequest.model_validate({
            "project_scope": self.scope, "submission_id": uuid.uuid4().hex,
            "source_run_id": uuid.uuid4().hex, "checkpoint_role": "best",
            "dataset": "training_validation", "device": "cpu", "profile": "trusted-local-v1",
        })
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        route = "/api/trainer/evaluation-status"
        params = {"project_scope": self.scope}
        with patch.object(trainer, "_submission_project", side_effect=AssertionError("storage not needed")), \
                patch.object(trainer, "capabilities", side_effect=AssertionError("compute not needed")):
            self.assertEqual(self.client.get(route, params=params).status_code, 403)
            idle = self.client.get(route, params=params, headers=headers)
            self.assertEqual(idle.status_code, 200, idle.text)
            self.assertFalse(idle.json()["evaluation_pending"])
            with patch.object(self.jobs, "_active", SimpleNamespace(body=intent)):
                active = self.client.get(route, params=params, headers=headers).json()
                self.assertTrue(active["evaluation_pending"])
                self.assertEqual(active["evaluation"]["source_run_id"], intent.source_run_id)
                self.assertEqual(active["evaluation"]["dataset"], "training_validation")
                self.assertFalse(self.client.get(route, params={**params, "source_run_id": uuid.uuid4().hex},
                                                 headers=headers).json()["evaluation_pending"])
            self.assertEqual(self.client.get(route, params={**params, "project_scope": "0"*64},
                                             headers=headers).status_code, 403)
    def test_fast_context_and_combined_history_share_validated_run(self):
        from core.trainer import training_run_store as registry
        root = self.workspace / "uninitialized-fast-context"
        with patch.object(trainer, "capabilities", side_effect=AssertionError("compute not needed")):
            with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
                context = self.client.get("/api/trainer/context")
                self.assertEqual(context.status_code, 200, context.text)
                self.assertFalse(root.exists())
                self.assertEqual(context.json()["project_scope"], self.scope)
                headers = {"X-Trainer-Control": context.json()["control_token"]}
                endpoint = "/api/trainer/history"
                params = {"project_scope": self.scope}
                self.assertEqual(self.client.get(endpoint, params=params).status_code, 403)
                empty = self.client.get(endpoint, params=params, headers=headers)
                self.assertEqual(empty.status_code, 200, empty.text)
                self.assertEqual(empty.json()["runs"], [])
                self.assertEqual(empty.json()["submissions"], [])
                self.assertFalse(root.exists())
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        run = store._create(plan, **execution, submission_id=body["submission_id"])
        with patch.object(registry, "_load_uncached", wraps=registry._load_uncached) as replay:
            response = self.client.get(endpoint, params=params, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertEqual(len(value["runs"]), 1)
        self.assertEqual(value["runs"][0], value["submissions"][0]["associated_run"])
        self.assertEqual(value["runs"][0]["run_id"], run.run_id)
        self.assertEqual(value["submissions"][0]["experiment_id"], body["submission_id"])
        self.assertEqual(replay.call_count, 1)
        self.assertEqual(value["archive"]["revision"], 0)
        self.assertIn("no-store", response.headers["cache-control"])
        self.assertEqual(self.client.get(endpoint, params={**params, "run_limit": "101"}, headers=headers).status_code, 422)
        self.assertEqual(self.client.get(endpoint, params={**params, "project_scope": "0"*64}, headers=headers).status_code, 403)


    def test_history_includes_exact_source_of_evaluation_outside_page(self):
        from gui.web.backend.schemas import TrainerEvaluationRequest
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        source = store._create(plan, **execution, submission_id=body["submission_id"])
        # A newer, unrelated run and receipt must not be used as the parent.
        unrelated, other_plan, other_execution = association_fixture(self.scope)
        record, _, _ = receipts.accept(store, kind="training", intent=unrelated)
        receipts.transition(store, unrelated["submission_id"], record["revision"], "preparing")
        other = store._create(other_plan, **other_execution, submission_id=unrelated["submission_id"])
        intent = TrainerEvaluationRequest.model_validate({
            "project_scope": self.scope, "submission_id": uuid.uuid4().hex,
            "source_run_id": source.run_id, "checkpoint_role": "last",
            "dataset": "independent_test", "snapshot_id": "f" * 64,
            "device": "cpu", "profile": "trusted-local-v1",
        }).model_dump(mode="json")
        receipts.accept(store, kind="evaluation", intent=intent)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        response = self.client.get("/api/trainer/history", headers=headers, params={
            "project_scope": self.scope, "run_limit": "1", "submission_limit": "1"})
        self.assertEqual(response.status_code, 200, response.text)
        value = response.json()
        self.assertEqual({row["run_id"] for row in value["runs"]}, {source.run_id, other.run_id})
        projected = {row["submission_id"]: row for row in value["submissions"]}
        self.assertEqual(set(projected), {body["submission_id"], intent["submission_id"]})
        evaluation = projected[intent["submission_id"]]
        self.assertEqual(evaluation["evaluation_source_run_id"], source.run_id)
        self.assertEqual(evaluation["evaluation_dataset"], "independent_test")
        self.assertEqual(evaluation["evaluation_checkpoint_role"], "last")
        self.assertEqual(projected[body["submission_id"]]["associated_run"]["run_id"], source.run_id)
        self.assertEqual(value["next_after_run_id"], other.run_id)
        self.assertEqual(value["next_after_submission_id"], intent["submission_id"])

    def test_source_evaluation_query_requires_authority_and_completed_training(self):
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        source = store._create(plan, **execution, submission_id=body["submission_id"])
        route = "/api/trainer/test-evaluations"
        params = {"project_scope": self.scope, "source_run_id": source.run_id}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.assertEqual(self.client.get(route, params=params).status_code, 403)
        self.assertEqual(self.client.get(route, params=params, headers=headers).status_code, 404)
        self.assertEqual(self.client.get(route, params={**params, "source_run_id": "not-a-run"},
                                         headers=headers).status_code, 422)
        self.assertEqual(self.client.get(route, params={**params, "project_scope": "0"*64},
                                         headers=headers).status_code, 403)

    def test_recorded_result_index_is_commitment_bound_and_not_checkpoint_authority(self):
        import hashlib
        from core.trainer import training_runtime as native, training_workspace as workspace
        from core.trainer import training_result_manifest as manifests
        from tests.core.trainer.test_training_run import NONCE, CONTROLLER, IDENTITY, WORKER

        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        run = store._create(plan, **execution, submission_id=body["submission_id"])
        run = store._claim_launch(run.run_id, expected_revision=run.revision, nonce=NONCE, controller_id=CONTROLLER)
        identity = {**IDENTITY, "platform": self.project_storage.to_dict()["platform"]}
        worker = WORKER if identity["platform"] == "windows" else {
            "platform": "linux", "pid": 17, "start_ticks": "123",
            "boot_id": "11111111-1111-4111-8111-111111111111"}
        run = store._register_runtime(run.run_id, expected_revision=run.revision, nonce=NONCE,
                                      controller_id=CONTROLLER, runtime_identity=identity)
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER, worker_identity=worker)
        run = store._worker_ready(run.run_id, expected_revision=run.revision, **credentials)
        run = store._admit_worker(run.run_id, expected_revision=run.revision, **credentials)
        with native._pin(store._root) as root, root.child("work", create=True) as work, work.child(run.run_id, create=True) as directory:
            wire = run.to_dict()
            owner = domain._canonical({"schema_version": 1, "store_id": wire["store_id"],
                "scope_id": self.scope, "run_id": run.run_id, "launch_nonce": NONCE,
                "controller_id": CONTROLLER, "identity": directory.identity,
                "request_sha256": execution["request_sha256"], "charge": workspace.MAX_BYTES})
            workspace._write(directory, "owner.json", owner)
            with directory.child("artifacts", create=True) as artifacts:
                workspace._write(artifacts, "best.pt", b"checkpoint")
                workspace._write(artifacts, "metrics.jsonl", b"metrics")
            rows = workspace.inventory(directory)
            digest = hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()
        epochs = run.to_dict()["progress"]["total"]
        run = store._progress(run.run_id, expected_revision=run.revision,
                              progress=domain.ProviderProgress(epochs, epochs), **credentials)
        run = store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=0, **credentials)
        run = store._terminal(run.run_id, expected_revision=run.revision, state="SUCCEEDED",
                              result={"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2,
                                      "completed_epochs": epochs, "request_sha256": execution["request_sha256"],
                                      "output_sha256": digest}, error=None, **credentials)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        params = {"project_scope": self.scope}
        library = "/api/trainer/model-library"
        result = "/api/trainer/runs/" + run.run_id + "/result-view"
        pending = self.client.get(library, params={**params, "summary": True}, headers=headers)
        self.assertEqual(pending.status_code, 200, pending.text)
        self.assertEqual(pending.json()["items"][0]["result_kind"], "pending")
        self.assertEqual(pending.json()["pending_summaries"], 1)
        self.assertFalse((self.project_storage.root / manifests.NAME).exists())
        full = self.client.get(result, params={**params, "full": True}, headers=headers)
        self.assertEqual(full.status_code, 200, full.text)
        self.assertEqual(full.json()["verification"], "verified")
        index = self.project_storage.root / manifests.NAME / (run.run_id + ".json")
        self.assertTrue(index.is_file())
        with patch.object(workspace, "inventory", side_effect=AssertionError("summary must not hash workspace")):
            recorded = self.client.get(result, params=params, headers=headers)
            self.assertEqual(recorded.status_code, 200, recorded.text)
            self.assertEqual(recorded.json()["verification"], "recorded")
            self.assertEqual(recorded.json()["result"], {**full.json()["result"], "verification": "recorded"})
            from core.trainer import training_history_archive as archive
            with patch.object(archive, "snapshot", wraps=archive.snapshot) as read_archive:
                summary = self.client.get(library, params={**params, "summary": True}, headers=headers)
                self.assertEqual(read_archive.call_count, 1)
            self.assertEqual(summary.status_code, 200, summary.text)
            self.assertEqual(summary.json()["items"][0]["verification"], "recorded")
            # A tombstone appearing after the initial page snapshot cannot
            # allow the page to publish a now-deleted model.
            removed = {"project_scope": self.scope, "revision": 1, "entries": [],
                       "deleted": [{"kind": "run", "id": run.run_id, "revision": run.revision,
                                    "run_id": None, "run_revision": None}]}
            with patch.object(archive, "snapshot", return_value=removed):
                changed = self.client.get(library, params={**params, "summary": True}, headers=headers)
            self.assertEqual(changed.status_code, 409, changed.text)
        metadata = store._root / "work" / run.run_id / "artifacts" / "metrics.jsonl"
        with manifests.open_recorded_output(store, run.to_dict()) as output:
            self.assertEqual(output.read("artifacts", "metrics.jsonl", limit=1024), b"metrics")
        metadata.write_bytes(b"tamper!")
        with manifests.open_recorded_output(store, run.to_dict()) as output:
            with self.assertRaises(domain.TrainingRunError):
                output.read("artifacts", "metrics.jsonl", limit=1024)
        metadata.write_bytes(b"metrics")
        checkpoint = store._root / "work" / run.run_id / "artifacts" / "best.pt"
        checkpoint.write_bytes(b"bad-output")
        recorded = self.client.get(result, params=params, headers=headers)
        self.assertEqual(recorded.json()["verification"], "recorded")
        strict = self.client.get(result, params={**params, "full": True}, headers=headers)
        self.assertEqual(strict.status_code, 409, strict.text)
        strict = self.client.get("/api/trainer/runs/" + run.run_id + "/results", params=params)
        self.assertEqual(strict.status_code, 409, strict.text)
        index.write_bytes(b"[]")
        missing = self.client.get(result, params=params, headers=headers)
        self.assertEqual(missing.status_code, 200, missing.text)
        self.assertIsNone(missing.json()["result"])
        self.assertEqual(missing.json()["verification"], "pending")
        blocked = self.client.get(library, params={**params, "summary": True, "backfill": True}, headers=headers)
        self.assertEqual(blocked.json()["items"][0]["result_kind"], "unavailable")
        self.assertEqual(store.get(run.run_id), run)

    def test_catalog_acquisition_requires_current_scope_and_control(self):
        path = "/api/trainer/checkpoints/acquire"
        params = {"project_scope": self.scope, "model": "yolov8n.pt"}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        with patch("gui.web.backend.services.training_checkpoint_acquisition.acquire",
                   return_value="managed:" + "a" * 32 + ".pt") as acquire:
            self.assertEqual(self.client.post(path, params=params).status_code, 403)
            foreign = "a" * 64
            self.assertEqual(self.client.post(path, params={**params, "project_scope": foreign},
                headers={"X-Trainer-Control": self.jobs.token(foreign)}).status_code, 404)
            acquire.assert_not_called()
            response = self.client.post(path, params=params, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["reference"], "managed:" + "a" * 32 + ".pt")
            acquire.assert_called_once()

    def test_submission_history_before_application_storage_exists(self):
        root = self.workspace / "uninitialized-app"
        path = "/api/trainer/submissions"
        params = {"project_scope": self.scope}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            self.assertEqual(self.client.get(path, params=params).status_code, 403)
            foreign = "a" * 64
            self.assertEqual(self.client.get(path, params={"project_scope": foreign},
                                             headers={"X-Trainer-Control": self.jobs.token(foreign)}).status_code, 404)
            response = self.client.get(path, params=params, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), {"project_scope": self.scope, "items": [],
                                               "next_after_submission_id": None})
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertFalse(root.exists())

    def test_submission_history_before_project_registration(self):
        from core.storage import ApplicationStorage

        root = self.workspace / "unregistered-app"
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            app = ApplicationStorage.initialize(root_override=root)
            project = app.root / "projects" / "v1" / self.scope
            response = self.client.get("/api/trainer/submissions", params={"project_scope": self.scope},
                                       headers={"X-Trainer-Control": self.jobs.token(self.scope)})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), {"project_scope": self.scope, "items": [],
                                               "next_after_submission_id": None})
            self.assertFalse(project.exists())

    def test_submission_history_does_not_hide_incomplete_storage(self):
        from core.storage import ApplicationStorage

        root = self.workspace / "incomplete-app"
        root.mkdir()
        path = "/api/trainer/submissions"
        params = {"project_scope": self.scope}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            response = self.client.get(path, params=params, headers=headers)
            self.assertEqual(response.status_code, 503, response.text)
            self.assertEqual(response.json()["detail"]["code"], "storage_unavailable")
        root = self.workspace / "incomplete-project-app"
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            app = ApplicationStorage.initialize(root_override=root)
            project = app.root / "projects" / "v1" / self.scope
            project.mkdir(parents=True)
            response = self.client.get(path, params=params, headers=headers)
            self.assertEqual(response.status_code, 503, response.text)
            self.assertEqual(response.json()["detail"]["code"], "storage_unavailable")
            self.assertFalse((project / "project.json").exists())

    def test_http_and_durable_admission_reject_oversized_extended_work_before_preparation(self):
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        url = "/api/trainer/submissions"
        store = TrainingRunStore.initialize(project=self.project_storage)
        with patch.object(self.jobs, "_schedule") as schedule:
            for images, epochs in ((104, 1), (8, 24), (104, 4), (112, 4)):
                with self.subTest(images=images, epochs=epochs):
                    body, _ = extended_workload(self.scope, images, epochs)
                    reply = self.client.post(url, json=body, headers=headers)
                    self.assertEqual(reply.status_code, 202, reply.text)
                    self.assertEqual(receipts.get(store, body["submission_id"])[0]["intent"], body)
            self.assertEqual(schedule.call_count, 4)
            schedule.reset_mock()
            for images, epochs, changes, status in (
                (90, 5, {}, 409), (104, 24, {}, 409), (113, 1, {}, 422), (8, 25, {}, 422),
                (8, 1, {"profile": "strict-linux-cpu-v1"}, 422),
                (8, 1, {"device": "GPU-00000000-0000-0000-0000-000000000000"}, 422),
            ):
                with self.subTest(images=images, epochs=epochs, changes=changes):
                    body, _ = extended_workload(self.scope, images, epochs, **changes)
                    reply = self.client.post(url, json=body, headers=headers)
                    self.assertEqual(reply.status_code, status, reply.text)
                    if status == 409:
                        self.assertEqual(reply.json()["detail"], {"code": "provider_quota_exceeded"})
                    with self.assertRaises(domain.TrainingRunError):
                        receipts.accept(store, kind="training", intent=body)
                    self.assertEqual(receipts.get(store, body["submission_id"]), (None, None))
            schedule.assert_not_called()
        self.assertEqual(store.list_runs(), ())

    def test_historical_extended_receipt_remains_readable_and_cannot_launch(self):
        body, _ = extended_workload(self.scope, 104, 4)
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        old_intent = {**body, "epochs": 24}
        record.update(intent=old_intent, intent_sha256=receipts._digest({"kind": "training", "intent": old_intent}))
        encoded = domain._canonical(record)
        with store._session(write=True) as connection:
            connection.execute("UPDATE submissions SET record=?, record_sha256=? WHERE submission_id=?",
                               (encoded, hashlib.sha256(encoded).hexdigest(), body["submission_id"]))
            connection.commit()
        reopened = TrainingRunStore.open(project=self.project_storage, writable=True)
        self.assertEqual(receipts.get(reopened, body["submission_id"]), (record, None))
        self.assertEqual(receipts.accept(reopened, kind="training", intent=old_intent), (record, None, False))
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        action = {"project_scope": self.scope, "expected_revision": record["revision"]}
        with patch.object(self.jobs, "_schedule") as schedule:
            reply = self.client.post(f"/api/trainer/submissions/{body['submission_id']}/resume-preparation",
                                     json=action, headers=headers)
            self.assertEqual(reply.status_code, 409, reply.text)
            self.assertEqual(reply.json()["detail"], {"code": "provider_quota_exceeded"})
            schedule.assert_not_called()
        self.assertEqual(receipts.get(reopened, body["submission_id"]), (record, None))

    def reclaimed_fixture(self):
        from models.ultralytics.train import checkpoint_catalog

        model = "yolov8n.pt"
        payload = b"opaque provider checkpoint fixture"
        catalog = {model: checkpoint_catalog.CheckpointAsset(1, len(payload), hashlib.sha256(payload).hexdigest())}
        self.enterContext(patch.object(checkpoint_catalog, "CHECKPOINTS", catalog))
        self.enterContext(patch.object(training_submissions, "CHECKPOINTS", catalog))
        self.enterContext(patch.object(training_submissions, "capabilities",
                                       return_value={"profiles": {"trusted-local-v1": ["cpu"]}}))
        self.weights.joinpath(self.reference.removeprefix("managed:")).write_bytes(payload)
        original = self.proposal(self.images)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        reclaimed, token = self.prepare_and_reclaim(original, headers)
        fresh = {**original, "submission_id": uuid.uuid4().hex}
        destination = self.project_storage.provider_dataset_destination()
        return original, fresh, reclaimed, token, destination, headers

    def test_new_submission_after_reclamation_associates_a_distinct_publication(self):
        original, fresh, reclaimed, token, destination, headers = self.reclaimed_fixture()
        stage = self.storage / "provider_datasets" / "v1" / "ultralytics" / reclaimed.publication_id
        tombstone = {name: (stage / name).read_bytes() for name in
                     ("owner.json", "manifest.json", "reservation.json", publications.RECLAMATION, publications.RECLAIMED)}
        store = TrainingRunStore.open(project=self.project_storage)
        previous, _ = receipts.get(store, original["submission_id"])
        with patch.object(training_submissions.TrainingRunSupervisor, "start", side_effect=AssertionError) as launch:
            response = self.client.post("/api/trainer/submissions", json=fresh, headers=headers)
            self.assertEqual(response.status_code, 202, response.text)
            self.wait_for_job()
            launch.assert_called_once()
            execution = launch.call_args.kwargs["request"].to_dict()
        receipt, run = receipts.get(store, fresh["submission_id"])
        self.assertEqual(receipt["run_id"], run.run_id)
        self.assertEqual(run.to_dict()["submission"]["submission_id"], fresh["submission_id"])
        self.assertEqual(receipt["publication_id"], execution["publication_id"])
        self.assertNotEqual(receipt["publication_id"], reclaimed.publication_id)
        replacement = publications.read_publication(destination, receipt["publication_id"], include_assets=False)
        previous_manifest, new_manifest = json.loads(reclaimed.manifest), json.loads(replacement.manifest)
        self.assertEqual(new_manifest, {**previous_manifest, "publication_id": receipt["publication_id"]})
        self.assertEqual(execution["manifest_sha256"], publications.digest(replacement.manifest))
        self.assertEqual(receipts.get(store, original["submission_id"]), (previous, None))
        self.assertEqual(tombstone, {name: (stage / name).read_bytes() for name in tombstone})
        self.assertIsNone(publications.read_publication(destination, reclaimed.publication_id))
        stale = self.client.post(f"/api/trainer/storage/publications/{reclaimed.publication_id}/reclaim",
                                 json={"project_scope": self.scope, "preview_token": token}, headers=headers)
        self.assertEqual((stale.status_code, stale.json()["detail"]["code"]), (409, "reclamation_preview_stale"))
        budget = publications.diagnose(destination)
        self.assertEqual((budget["reservations"], budget["reclaimed"], budget["charged_bytes"]),
                         (1, 1, publications.MAX_BYTES + 1))

    def test_interrupted_successor_preparation_reopens_bound_id(self):
        _, fresh, reclaimed, _, destination, headers = self.reclaimed_fixture()
        store = TrainingRunStore.open(project=self.project_storage)
        write = publications._write

        def persist_then_interrupt(directory, name, data, owned):
            written = write(directory, name, data, owned)
            if name == publications._ASSET_PENDING and data.startswith(b"\x89PNG"):
                raise SystemExit
            return written

        with patch.object(publications, "_write", side_effect=persist_then_interrupt):
            response = self.client.post("/api/trainer/submissions", json=fresh, headers=headers)
            self.assertEqual(response.status_code, 202, response.text)
            self.wait_for_job()
        record, linked = receipts.get(store, fresh["submission_id"])
        self.assertEqual(record["phase"], "preparing", record)
        self.assertIsNone(linked)
        successor = record["preparation"]["publication_id"]
        self.assertNotEqual(successor, reclaimed.publication_id)
        self.assertEqual(record["preparation"]["phase"], "publishing")
        budget = publications.diagnose(destination)
        self.assertEqual((budget["uncommitted"], budget["reservations"], budget["reclaimed"]), (1, 1, 1))
        self.assertIsNone(publications.read_publication(destination, successor))
        self.jobs.close()
        owner = training_submissions.TrainingSubmissions()
        self.addCleanup(owner.close)
        client = self.client_for(owner)
        headers = {"X-Trainer-Control": owner.token(self.scope)}
        url = f"/api/trainer/submissions/{fresh['submission_id']}"
        action = {"project_scope": self.scope, "expected_revision": record["revision"]}
        with patch.object(training_submissions.TrainingRunSupervisor, "start") as launch:
            view = client.get(url, params={"project_scope": self.scope}, headers=headers).json()
            self.assertEqual(view["status"], "preparation_unverified", view)
            reply = client.post(url + "/resume-preparation", json=action, headers=headers)
            self.assertEqual(reply.status_code, 202, reply.text)
            self.wait_for_job(owner)
            launch.assert_not_called()
        view = client.get(url, params={"project_scope": self.scope}, headers=headers).json()
        self.assertEqual(view["status"], "preparation_ready", view)
        self.assertEqual(view["preparation"]["publication_id"], successor)
        self.assertEqual(view["preparation"]["completed"], view["preparation"]["total"])
        guard = client.get(f"/api/trainer/storage/publications/{successor}/reclaim",
                           params={"project_scope": self.scope}, headers=headers).json()
        self.assertIsNone(guard["preview_token"])
        self.assertIn("pending_preparation", guard["blocking_reasons"])
        self.assertIsNotNone(publications.read_publication(destination, successor))
        self.assertIsNone(publications.read_publication(destination, reclaimed.publication_id))
        budget = publications.diagnose(destination)
        self.assertEqual((budget["uncommitted"], budget["reservations"], budget["reclaimed"]), (0, 1, 1))
        self.assertEqual(store.list_runs(), ())
        action["expected_revision"] = view["revision"]
        with patch.object(training_submissions.TrainingRunSupervisor, "start", side_effect=AssertionError) as launch:
            reply = client.post(url + "/launch-prepared", json=action, headers=headers)
            self.assertEqual(reply.status_code, 202, reply.text)
            self.wait_for_job(owner)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.kwargs["request"].to_dict()["publication_id"], successor)
        association, run = receipts.get(store, fresh["submission_id"])
        self.assertEqual((association["run_id"], association["publication_id"]), (run.run_id, successor))
        self.assertEqual(publications.diagnose(destination), budget)

    def test_changed_sealed_source_after_reclamation_never_reserves_or_launches(self):
        _, fresh, reclaimed, _, destination, headers = self.reclaimed_fixture()
        member = fresh["split"]["train_member_ids"][0]
        source = self.storage / "snapshots" / "v1" / fresh["snapshot_id"] / "m" / member / "image.bin"
        data = source.read_bytes()
        source.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        before = publications.diagnose(destination)
        with patch.object(training_submissions.TrainingRunSupervisor, "start") as launch:
            reply = self.client.post("/api/trainer/submissions", json=fresh, headers=headers)
            self.assertEqual(reply.status_code, 202, reply.text)
            self.wait_for_job()
            launch.assert_not_called()
        view = self.jobs.get(self.project_storage, fresh["submission_id"])
        self.assertEqual(view["status"], "failed", view)
        self.assertIsNone(view["preparation"])
        self.assertIsNone(view["run_id"])
        self.assertEqual(publications.diagnose(destination), before)
        self.assertIsNone(publications.read_publication(destination, reclaimed.publication_id))

    def test_reclamation_http_requires_local_control_and_excludes_model_loading(self):
        from core.trainer import provider_dataset_publication
        from gui.web.backend.services.annotation_loading import LOAD_SLOT

        TrainingRunStore.initialize(project=self.project_storage)
        destination = self.project_storage.provider_dataset_destination()
        publication_id = "c" * 64
        provider_dataset_publication.publish(destination, publication_id, provenance={}, assets=(("a.png", b"proof"),))
        url = f"/api/trainer/storage/publications/{publication_id}/reclaim"
        params = {"project_scope": self.scope}
        self.assertEqual(self.client.get(url, params=params).status_code, 403)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        response = self.client.get(url, params=params, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        body = {**params, "preview_token": response.json()["preview_token"]}
        with LOAD_SLOT:
            refused = self.client.post(url, json=body, headers=headers)
        self.assertEqual(refused.status_code, 409, refused.text)
        self.assertEqual(refused.json()["detail"]["code"], "model_loading")
        self.assertIsNotNone(provider_dataset_publication.read_publication(destination, publication_id))
        finished = self.client.post(url, json=body, headers=headers)
        self.assertEqual(finished.status_code, 200, finished.text)
        self.assertEqual(finished.json()["state"], "reclaimed")

    def test_explicit_reopened_preparation_does_not_launch_training(self):
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        accepted, _, _ = receipts.accept(store, kind="training", intent=body)
        preparing = receipts.transition(store, body["submission_id"], accepted["revision"], "preparing")
        publication = execution["publication_id"]
        receipts.record_preparation(store, body["submission_id"], publication, 8, 12)
        owner = training_submissions.TrainingSubmissions()
        self.addCleanup(owner.close)
        client = self.client_for(owner)
        token = client.get("/api/trainer/capabilities").json()["control_token"]
        headers = {"X-Trainer-Control": token}
        url = "/api/trainer/submissions/" + body["submission_id"]
        action = {"project_scope": self.scope, "expected_revision": preparing["revision"]}

        def verify_preparation(project, request, *, preparation, recorded_publication, mode, stage_progress=None):
            self.assertEqual(request.submission_id, body["submission_id"])
            self.assertEqual(recorded_publication, publication)
            preparation(publication, 0, 12)
            preparation(publication, 12, 12, ready=True)
            return plan, None if mode == "resume" else execution["execution_request"]

        with patch.object(training_submissions, "_plan_and_request", side_effect=verify_preparation), patch.object(
                training_submissions, "create_provider_training_run",
                side_effect=training_submissions.SubmissionError("test_launch_boundary")) as launch:
            response = client.get(url, params={"project_scope": self.scope}, headers=headers)
            self.assertEqual(response.json()["status"], "preparation_unverified")
            self.assertEqual(response.json()["preparation"]["completed"], 8)
            self.assertEqual(client.post(url + "/launch-prepared", json=action, headers=headers).status_code, 409)
            self.assertEqual(client.post(url + "/resume-preparation", json=action, headers=headers).status_code, 202)
            owner._thread.join(timeout=10)
            self.assertFalse(owner._thread.is_alive())
            ready = client.get(url, params={"project_scope": self.scope}, headers=headers).json()
            self.assertEqual(ready["status"], "preparation_ready", ready)
            self.assertEqual(ready["preparation"]["completed"], 12)
            self.assertIsNone(ready["run_id"])
            launch.assert_not_called()
            self.assertEqual(client.post(url + "/launch-prepared", json=action, headers=headers).status_code, 202)
            owner._thread.join(timeout=10)
            self.assertFalse(owner._thread.is_alive())
            launch.assert_called_once()
            self.assertEqual(store.list_runs(), ())

    def test_existing_v1_run_survives_submission_migration_unchanged(self):
        body, plan, _ = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        historical = store._create(plan)
        with store._session() as connection:
            self.assertEqual(receipts._version(connection), 1)
            before = connection.execute("SELECT * FROM runs").fetchall()
        self.assertEqual(TrainingRunStore.open(project=self.project_storage).get(historical.run_id), historical)
        receipts.accept(store, kind="training", intent=body)
        with store._session() as connection:
            self.assertEqual(receipts._version(connection), 2)
            self.assertEqual(connection.execute("SELECT * FROM runs").fetchall(), before)
        self.assertEqual(TrainingRunStore.open(project=self.project_storage).get(historical.run_id), historical)

    def test_typed_intent_rejects_extra_fields_invalid_types_and_overlapping_splits(self):
        body, _, _ = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        for changes in ({"unused": 1}, {"epochs": True}, {"device": []},
                        {"split": {**body["split"], "validation_member_ids": body["split"]["train_member_ids"]}}):
            with self.subTest(changes=changes), self.assertRaises(domain.TrainingRunError):
                receipts.accept(store, kind="training", intent={**body, **changes})
        self.assertEqual(receipts.list_recent(store), ((), None))

    def test_run_admission_refuses_a_different_execution_profile(self):
        body, plan, execution = association_fixture(self.scope)
        body["profile"] = "trusted-local-v1"
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        with self.assertRaisesRegex(domain.TrainingRunError, "submission_corrupt"):
            store._create(plan, **execution, submission_id=body["submission_id"])
        self.assertEqual(store.list_runs(), ())

    def test_scientifically_mismatched_submission_cannot_create_a_run(self):
        body, plan, execution = association_fixture(self.scope, epochs=10)
        body.update(snapshot_id="f" * 64, epochs=20, workload="research")
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        self.assertNotEqual(plan.to_dict()["snapshot_id"], body["snapshot_id"])
        self.assertNotEqual(plan.to_dict()["training_config"]["epochs"], body["epochs"])
        with self.assertRaises(domain.TrainingRunError):
            store._create(plan, **execution, submission_id=body["submission_id"])
        self.assertEqual(store.list_runs(), ())

    def test_missing_receipt_cannot_make_a_committed_submission_id_reusable(self):
        import sqlite3
        from contextlib import closing
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        original = store._create(plan, **execution, submission_id=body["submission_id"])
        with closing(sqlite3.connect(store._root / "runs.sqlite3")) as connection, connection:
            connection.execute("DELETE FROM submissions WHERE submission_id=?", (body["submission_id"],))
        with self.assertRaises(domain.TrainingRunError):
            TrainingRunStore.open(project=self.project_storage)
        with self.assertRaises(domain.TrainingRunError):
            receipts.accept(store, kind="training", intent=body)
        with closing(sqlite3.connect(store._root / "runs.sqlite3")) as connection:
            self.assertEqual(connection.execute("SELECT run_id FROM runs").fetchall(), [(original.run_id,)])

    def test_run_creation_and_receipt_association_commit_together(self):
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, created = receipts.accept(store, kind="training", intent=body)
        self.assertTrue(created)
        preparing = receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        arguments = {**execution, "submission_id": body["submission_id"]}
        with patch.object(receipts, "_transition", side_effect=RuntimeError("crash after run insertion")):
            with self.assertRaisesRegex(RuntimeError, "crash after run insertion"):
                store._create(plan, **arguments)
        reopened = TrainingRunStore.open(project=self.project_storage, writable=True)
        self.assertEqual(reopened.list_runs(), ())
        self.assertEqual(receipts.get(reopened, body["submission_id"]), (preparing, None))
        created_run = reopened._create(plan, **arguments)
        receipt, run = receipts.get(reopened, body["submission_id"])
        self.assertEqual(created_run, run)
        self.assertEqual(receipt["run_id"], run.run_id)
        self.assertEqual(run.to_dict()["submission"], receipts.binding(receipt))
        with self.assertRaises(domain.TrainingRunError):
            reopened._create(plan, **arguments)
        self.assertEqual(reopened.list_runs(), (run,))

    def test_admission_is_idempotent_under_concurrent_store_writers_and_bounded(self):
        body = self.proposal(self.images)
        store = TrainingRunStore.initialize(project=self.project_storage)
        with patch.object(receipts, "MAX_RECORDS", 2), ThreadPoolExecutor(max_workers=2) as threads:
            results = list(threads.map(lambda _: receipts.accept(store, kind="training", intent=body), range(2)))
            self.assertEqual(sorted(result[2] for result in results), [False, True])
            self.assertEqual(results[0][:2], results[1][:2])
            distinct = {**body, "submission_id": uuid.uuid4().hex}
            self.assertTrue(receipts.accept(store, kind="training", intent=distinct)[2])
            with self.assertRaises(domain.TrainingRunError) as refusal:
                receipts.accept(store, kind="training", intent={**body, "submission_id": uuid.uuid4().hex})
            self.assertEqual(refusal.exception.code, "submission_capacity_exhausted")
            page, cursor = receipts.list_recent(store, limit=1)
            self.assertEqual(page[0][0]["submission_id"], distinct["submission_id"])
            older, end = receipts.list_recent(store, after=cursor, limit=1)
            self.assertEqual(older[0][0]["submission_id"], body["submission_id"])
            self.assertIsNone(end)

    def test_committed_receipt_in_wal_reopens_without_checkpointing(self):
        body = self.proposal(self.images)
        store = TrainingRunStore.initialize(project=self.project_storage)
        child = """
import json, os, sys
from core.storage import ApplicationStorage
from core.trainer import training_run_store as runs, training_submission_store as receipts
body = json.loads(sys.argv[1])
project = ApplicationStorage.open().open_project(body["project_scope"])
store = runs.TrainingRunStore.open(project=project, writable=True)
runs._checkpoint = lambda *_: os._exit(17)
receipts.accept(store, kind="training", intent=body)
"""
        crashed = subprocess.run([sys.executable, "-B", "-c", child, json.dumps(body)],
                                 capture_output=True, timeout=40)
        self.assertEqual(crashed.returncode, 17, crashed.stderr)
        files = [store._root / name for name in ("runs.sqlite3", "runs.sqlite3-wal")]
        before = [file.read_bytes() for file in files]
        self.assertTrue(before[1])
        reopened = TrainingRunStore.open(project=self.project_storage, inspect_pending=True)
        receipt, run = receipts.get(reopened, body["submission_id"])
        self.assertEqual(receipt["phase"], "accepted")
        self.assertIsNone(run)
        self.assertEqual([file.read_bytes() for file in files], before)
        self.assertEqual(receipts.get(TrainingRunStore.initialize(project=self.project_storage),
                                    body["submission_id"]), (receipt, None))

    def test_committed_association_in_wal_reopens_through_run_history(self):
        body, _, _ = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        child = """
import os, sys
from core.storage import ApplicationStorage
from core.trainer import training_run_store as runs
from tests.backend.api.test_trainer_training_submissions import association_fixture
project = ApplicationStorage.open().open_project(sys.argv[1])
store = runs.TrainingRunStore.open(project=project, writable=True)
_, plan, execution = association_fixture(sys.argv[1], sys.argv[2])
runs._checkpoint = lambda *_: os._exit(17)
store._create(plan, **execution, submission_id=sys.argv[2])
"""
        crashed = subprocess.run([sys.executable, "-B", "-c", child, self.scope, body["submission_id"]],
                                 capture_output=True, timeout=40)
        self.assertEqual(crashed.returncode, 17, crashed.stderr)
        files = [store._root / name for name in ("runs.sqlite3", "runs.sqlite3-wal")]
        before = [file.read_bytes() for file in files]
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        response = self.client.get(f"/api/trainer/submissions/{body['submission_id']}",
                                   params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        receipt = response.json()
        self.assertEqual(receipt["status"], "run_associated")
        run = self.client.get(f"/api/trainer/runs/{receipt['run_id']}", params={"project_scope": self.scope})
        self.assertEqual(run.status_code, 200, run.text)
        self.assertEqual(run.json()["run"]["submission_id"], body["submission_id"])
        self.assertEqual([file.read_bytes() for file in files], before)

    def test_reopened_unowned_launch_cannot_be_abandoned_or_retried(self):
        from tests.core.trainer.test_training_run import CONTROLLER, NONCE

        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        run = store._create(plan, **execution, submission_id=body["submission_id"])
        run = store._claim_launch(run.run_id, expected_revision=run.revision, nonce=NONCE, controller_id=CONTROLLER)
        reopened = training_submissions.TrainingSubmissions()
        self.addCleanup(reopened.close)
        client = self.client_for(reopened)
        headers = {"X-Trainer-Control": reopened.token(self.scope)}
        path = f"/api/trainer/submissions/{body['submission_id']}"
        response = client.get(path, headers=headers, params={"project_scope": self.scope})
        self.assertEqual(response.status_code, 200, response.text)
        record = response.json()
        self.assertEqual(record["status"], "requires_intervention")
        response = client.post(path + "/abandon", headers=headers, json={
            "project_scope": self.scope, "expected_revision": record["revision"],
            "expected_run_revision": run.revision})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"]["code"], "recovery_requires_intervention")
        response = client.post(f"/api/trainer/runs/{run.run_id}/retry", headers=headers, json={
            "project_scope": self.scope, "source_run_id": run.run_id, "expected_revision": run.revision,
            "submission_id": uuid.uuid4().hex})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(store.list_runs(), (run,))

    def test_retry_association_refuses_changed_execution_and_preserves_original(self):
        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        original = store._create(plan, **execution, submission_id=body["submission_id"])
        original = store.request_cancel(original.run_id, expected_revision=original.revision)
        retry = {"project_scope": self.scope, "submission_id": uuid.uuid4().hex,
                 "source_run_id": original.run_id, "expected_revision": original.revision}
        receipt, _, _ = receipts.accept(store, kind="retry", intent=retry, retry_of=original.run_id)
        receipts.transition(store, retry["submission_id"], receipt["revision"], "preparing")
        for request_digest, publication in (("c" * 64, "b" * 64), (execution["request_sha256"], "c" * 64)):
            with self.subTest(request_digest=request_digest, publication=publication):
                with self.assertRaises(domain.TrainingRunError) as refusal:
                    store._create(plan, execution_request=execution["execution_request"],
                                  request_sha256=request_digest, publication_id=publication,
                                  submission_id=retry["submission_id"])
                self.assertEqual(refusal.exception.code, "submission_conflict")
        self.assertEqual(store.list_runs(), (original,))
        linked = store._create(plan, **execution, submission_id=retry["submission_id"])
        self.assertNotEqual(linked.run_id, original.run_id)
        self.assertEqual(linked.to_dict()["submission"]["retry_of"], original.run_id)
        self.assertEqual(receipts.get(store, retry["submission_id"])[1], linked)
        self.assertEqual(store.get(original.run_id), original)

    def test_recovery_requires_current_revision_and_does_not_override_active_owner(self):
        body = self.proposal(self.images)
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        path = f"/api/trainer/submissions/{body['submission_id']}/abandon"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        payload = {"project_scope": self.scope, "expected_revision": record["revision"]}
        with receipts.lease(store):
            response = self.client.post(path, headers=headers, json=payload)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"]["code"], "submission_busy")
        self.assertEqual(receipts.get(store, body["submission_id"])[0], record)
        response = self.client.post(path, headers=headers, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "interrupted")
        self.assertEqual(self.client.post(path, headers=headers, json=payload).status_code, 409)
        self.assertEqual(store.list_runs(), ())

    def test_legacy_unbound_run_prevents_automatic_publication_reclamation(self):
        from core.trainer import training_history_deletion as deletion
        from types import SimpleNamespace
        identifier = "b" * 64
        selected = uuid.uuid4().hex
        retained = {"run_id": uuid.uuid4().hex, "execution_kind": domain.PROVIDER_KIND,
                    "state": "SUCCEEDED"}
        receipt = {"submission_id": selected, "run_id": None, "publication_id": identifier}
        entry = {"kind": "submission", "id": selected, "revision": 1,
                 "run_id": None, "run_revision": None}
        with patch.object(deletion, "_references", return_value=({}, False)):
            # An unknown retained dependency must stop before any access to
            # the physical publication namespace.
            project = SimpleNamespace(provider_dataset_destination=lambda: self.fail("unsafe reclaim"))
            self.assertEqual(deletion._publication_plans(project, [retained], [receipt],
                {}, [entry], {"revision": 0, "entries": [], "deleted": [], "pending": None}), [])

    def test_deletion_reclaims_publication_only_after_last_retained_reference(self):
        from core.trainer import provider_dataset_publication as publication
        store = TrainingRunStore.initialize(project=self.project_storage)
        destination = self.project_storage.provider_dataset_destination()
        identifier = "b" * 64
        publication.publish(destination, identifier, provenance={},
                            assets=(("data.txt", b"prepared"),), research="local")
        entries = []
        for _ in range(2):
            body, _, _ = association_fixture(self.scope)
            record, _, _ = receipts.accept(store, kind="training", intent=body)
            record = receipts.transition(store, body["submission_id"], record["revision"], "preparing")
            receipts.record_preparation(store, body["submission_id"], identifier, 1, 1, ready=True)
            record, _ = receipts.get(store, body["submission_id"])
            record = receipts.transition(store, body["submission_id"], record["revision"], "failed",
                                         error="provider_preflight_failed")
            entries.append({"kind": "submission", "id": body["submission_id"], "revision": record["revision"],
                            "run_id": None, "run_revision": None})
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        revision = 0
        for index, entry in enumerate(entries):
            body = {"project_scope": self.scope, "expected_revision": revision, "entries": [entry]}
            preview = self.client.post("/api/trainer/history-deletion/preview", headers=headers, json=body)
            self.assertEqual(preview.status_code, 200, preview.text)
            self.assertEqual(preview.json()["reclaimable_bytes"], 0 if index == 0 else len(b"prepared"))
            self.assertEqual(len(preview.json()["publications"]), index)
            confirmed = self.client.post("/api/trainer/history-deletion/confirm", headers=headers,
                json={**body, "preview_token": preview.json()["preview_token"]})
            self.assertEqual(confirmed.status_code, 200, confirmed.text)
            revision = confirmed.json()["archive"]["revision"]
            self.assertEqual(publication.read_publication(destination, identifier) is None, index == 1)
        self.assertEqual(publication.diagnose(destination)["reservations"], 0)


    def test_clear_artifacts_preserves_verified_run_and_weights(self):
        import hashlib
        from core.trainer import training_runtime as native, training_workspace as workspace
        from core.trainer import storage_reclamation as reclamation
        from tests.core.trainer.test_training_run import NONCE, CONTROLLER, IDENTITY, WORKER

        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        run = store._create(plan, **execution, submission_id=body["submission_id"])
        run = store._claim_launch(run.run_id, expected_revision=run.revision, nonce=NONCE, controller_id=CONTROLLER)
        identity = {**IDENTITY, "platform": self.project_storage.to_dict()["platform"]}
        worker = WORKER if identity["platform"] == "windows" else {
            "platform": "linux", "pid": 17, "start_ticks": "123",
            "boot_id": "11111111-1111-4111-8111-111111111111"}
        run = store._register_runtime(run.run_id, expected_revision=run.revision, nonce=NONCE,
                                      controller_id=CONTROLLER, runtime_identity=identity)
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER, worker_identity=worker)
        run = store._worker_ready(run.run_id, expected_revision=run.revision, **credentials)
        run = store._admit_worker(run.run_id, expected_revision=run.revision, **credentials)
        with native._pin(store._root) as root, root.child("work", create=True) as work, work.child(run.run_id, create=True) as directory:
            wire = run.to_dict()
            owner = domain._canonical({"schema_version": 1, "store_id": wire["store_id"],
                "scope_id": self.scope, "run_id": run.run_id, "launch_nonce": NONCE,
                "controller_id": CONTROLLER, "identity": directory.identity,
                "request_sha256": execution["request_sha256"], "charge": workspace.MAX_BYTES})
            workspace._write(directory, "owner.json", owner)
            with directory.child("artifacts", create=True) as artifacts:
                workspace._write(artifacts, "best.pt", b"checkpoint")
                workspace._write(artifacts, "metrics.jsonl", b"metrics")
            with directory.child("inputs", create=True) as inputs:
                workspace._write(inputs, "data.txt", b"redundant inputs")
            digest = hashlib.sha256(domain._canonical([list(row) for row in workspace.inventory(directory)])).hexdigest()
        epochs = run.to_dict()["progress"]["total"]
        run = store._progress(run.run_id, expected_revision=run.revision,
                              progress=domain.ProviderProgress(epochs, epochs), **credentials)
        run = store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=0, **credentials)
        run = store._terminal(run.run_id, expected_revision=run.revision, state="SUCCEEDED",
                              result={"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2,
                                      "completed_epochs": epochs, "request_sha256": execution["request_sha256"],
                                      "output_sha256": digest}, error=None, **credentials)
        home = store._root / "work" / run.run_id
        associated, _ = receipts.get(store, body["submission_id"])
        entry = {"kind": "submission", "id": body["submission_id"], "revision": associated["revision"],
                 "run_id": run.run_id, "run_revision": run.revision}
        request = {"project_scope": self.scope, "expected_revision": 0, "entries": [entry]}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        endpoint = "/api/trainer/artifact-cleanup"
        self.assertEqual(self.client.post(endpoint + "/preview", json=request).status_code, 403)
        preview = self.client.post(endpoint + "/preview", json=request, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["reclaimable_bytes"], len(b"redundant inputs"))
        self.assertTrue((home / "inputs" / "data.txt").exists())
        bad = self.client.post(endpoint + "/confirm", json={**request, "preview_token": "0"*64}, headers=headers)
        self.assertEqual(bad.status_code, 409, bad.text)
        confirmed = self.client.post(endpoint + "/confirm",
            json={**request, "preview_token": preview.json()["preview_token"]}, headers=headers)
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        self.assertFalse((home / "inputs" / "data.txt").exists())
        self.assertEqual((home / "artifacts" / "best.pt").read_bytes(), b"checkpoint")
        self.assertEqual((home / "artifacts" / "metrics.jsonl").read_bytes(), b"metrics")
        self.assertEqual(store.get(run.run_id), run)
        self.assertEqual(receipts.get(store, body["submission_id"])[0], associated)
        from core.trainer.training_verified_output import open_verified_output
        with open_verified_output(store, run.to_dict()) as output:
            self.assertEqual(output.read("artifacts", "best.pt", limit=1024), b"checkpoint")
        again = self.client.post(endpoint + "/preview", json=request, headers=headers)
        self.assertEqual(again.status_code, 200, again.text)
        self.assertEqual(again.json()["reclaimable_bytes"], 0)
        self.assertIsNone(again.json()["preview_token"])

    def test_completed_run_deletion_preview_and_restart_preserve_commitments(self):
        import hashlib
        from core.trainer import training_runtime as native, training_workspace as workspace
        from core.trainer import storage_reclamation as reclamation
        from tests.core.trainer.test_training_run import NONCE, CONTROLLER, IDENTITY, WORKER

        body, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        run = store._create(plan, **execution, submission_id=body["submission_id"])
        run = store._claim_launch(run.run_id, expected_revision=run.revision, nonce=NONCE, controller_id=CONTROLLER)
        identity = {**IDENTITY, "platform": self.project_storage.to_dict()["platform"]}
        worker = WORKER if identity["platform"] == "windows" else {
            "platform": "linux", "pid": 17, "start_ticks": "123",
            "boot_id": "11111111-1111-4111-8111-111111111111"}
        run = store._register_runtime(run.run_id, expected_revision=run.revision, nonce=NONCE,
                                      controller_id=CONTROLLER, runtime_identity=identity)
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER, worker_identity=worker)
        run = store._worker_ready(run.run_id, expected_revision=run.revision, **credentials)
        run = store._admit_worker(run.run_id, expected_revision=run.revision, **credentials)
        with native._pin(store._root) as root, root.child("work", create=True) as work, work.child(run.run_id, create=True) as directory:
            wire = run.to_dict()
            owner = domain._canonical({"schema_version": 1, "store_id": wire["store_id"],
                "scope_id": self.scope, "run_id": run.run_id, "launch_nonce": NONCE,
                "controller_id": CONTROLLER, "identity": directory.identity,
                "request_sha256": execution["request_sha256"], "charge": workspace.MAX_BYTES})
            workspace._write(directory, "owner.json", owner)
            with directory.child("artifacts", create=True) as artifacts:
                workspace._write(artifacts, "best.pt", b"checkpoint")
                workspace._write(artifacts, "metrics.jsonl", b"metrics")
            digest = hashlib.sha256(domain._canonical([list(row) for row in workspace.inventory(directory)])).hexdigest()
        epochs = run.to_dict()["progress"]["total"]
        run = store._progress(run.run_id, expected_revision=run.revision,
                              progress=domain.ProviderProgress(epochs, epochs), **credentials)
        run = store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=0, **credentials)
        run = store._terminal(run.run_id, expected_revision=run.revision, state="SUCCEEDED",
                              result={"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2,
                                      "completed_epochs": epochs, "request_sha256": execution["request_sha256"],
                                      "output_sha256": digest}, error=None, **credentials)
        home = store._root / "work" / run.run_id
        endpoint = "/api/trainer/history-deletion"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        result_view = "/api/trainer/runs/" + run.run_id + "/result-view"
        params = {"project_scope": self.scope}
        indexed = self.client.get(result_view, params={**params, "full": True}, headers=headers)
        self.assertEqual(indexed.status_code, 200, indexed.text)
        self.assertEqual(indexed.json()["verification"], "verified")
        associated, _ = receipts.get(store, body["submission_id"])
        entry = {"kind": "submission", "id": body["submission_id"], "revision": associated["revision"],
                 "run_id": run.run_id, "run_revision": run.revision}
        request = {"project_scope": self.scope, "expected_revision": 0, "entries": [entry]}
        archive = self.client.post("/api/trainer/history-archive", headers=headers,
                                   json={**request, "operation": "archive"})
        self.assertEqual(archive.status_code, 200, archive.text)
        self.assertTrue((home / "artifacts" / "best.pt").exists())
        restored = self.client.post("/api/trainer/history-archive", headers=headers,
            json={**request, "expected_revision": 1, "operation": "restore"})
        self.assertEqual(restored.status_code, 200, restored.text)
        request["expected_revision"] = 2
        self.assertEqual(self.client.post(endpoint + "/preview", json=request).status_code, 403)
        preview = self.client.post(endpoint + "/preview", json=request, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        value = preview.json()
        self.assertEqual(value["reclaimable_bytes"], len(b"checkpointmetrics"))
        self.assertEqual(value["blockers"], [])
        self.assertTrue((home / "artifacts" / "best.pt").exists())
        from core.trainer.model_lake import ModelLake
        version_id = "d" * 64
        registered = {**ModelLake(self.project_storage)._empty(), "revision": 1, "versions": {version_id: {
            "status": "candidate", "source": {"run_id": run.run_id, "sha256": "e"*64,
                "publication_id": None}, "parent": None, "evaluations": {}}}}
        with patch.object(ModelLake, "_read", return_value=registered):
            blocked = self.client.post(endpoint + "/preview", headers=headers, json=request)
            self.assertEqual(blocked.status_code, 200, blocked.text)
            self.assertEqual(blocked.json()["blockers"], [{"code": "registered_checkpoint", "id": version_id}])
            self.assertIsNone(blocked.json()["preview_token"])
            stale = self.client.post(endpoint + "/confirm", headers=headers,
                json={**request, "preview_token": value["preview_token"]})
            self.assertEqual(stale.status_code, 409, stale.text)
        # The real registry replay and audit retention are exercised by ModelLakeTests.
        # Here the deletion API receives a withdrawn version from the validated reader.
        withdrawn = {**registered, "revision": 2, "versions": {version_id: {
            **registered["versions"][version_id], "status": "unregistered"}}}
        self.enterContext(patch.object(ModelLake, "_read", return_value=withdrawn))
        self.assertEqual(self.client.post(endpoint + "/confirm", headers=headers,
            json={**request, "preview_token": value["preview_token"]}).status_code, 409)
        preview = self.client.post(endpoint + "/preview", json=request, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["blockers"], [])
        self.assertEqual(preview.json()["reclaimable_bytes"], value["reclaimable_bytes"])
        self.assertIsNotNone(preview.json()["preview_token"])
        value = preview.json()
        with patch.object(ModelLake, "_read", return_value={**registered, "revision": 3}):
            # Re-registering after preview must restore protection before unlink.
            self.assertEqual(self.client.post(endpoint + "/confirm", headers=headers,
                json={**request, "preview_token": value["preview_token"]}).status_code, 409)
        self.assertEqual((home / "artifacts" / "best.pt").read_bytes(), b"checkpoint")
        self.assertEqual(self.client.post(endpoint + "/confirm", headers=headers,
            json={**request, "preview_token": "0"*64}).status_code, 409)
        before = store.get(run.run_id)
        original_remove = reclamation._remove_asset
        count = 0

        def interrupted(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("fixture interruption")
            return original_remove(*args)

        with patch.object(reclamation, "_remove_asset", side_effect=interrupted):
            response = self.client.post(endpoint + "/confirm", headers=headers,
                json={**request, "preview_token": value["preview_token"]})
        self.assertEqual(response.status_code, 409, response.text)
        state = self.client.get("/api/trainer/history-archive", params={"project_scope": self.scope}, headers=headers).json()
        self.assertEqual(state["pending_deletion"], [entry])
        self.assertEqual(self.client.get(result_view, params=params, headers=headers).status_code, 404)
        request["expected_revision"] = state["revision"]
        reopened = training_submissions.TrainingSubmissions()
        self.addCleanup(reopened.close)
        other = self.client_for(reopened)
        other_headers = {"X-Trainer-Control": reopened.token(self.scope)}
        resumed = other.post(endpoint + "/preview", headers=other_headers, json=request)
        self.assertEqual(resumed.status_code, 200, resumed.text)
        self.assertLess(resumed.json()["reclaimable_bytes"], value["reclaimable_bytes"])
        response = other.post(endpoint + "/confirm", headers=other_headers,
            json={**request, "preview_token": resumed.json()["preview_token"]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["archive"]["deleted"], [entry])
        self.assertFalse((home / "artifacts" / "best.pt").exists())
        self.assertFalse((home / "artifacts" / "metrics.jsonl").exists())
        self.assertEqual((home / "owner.json").read_bytes(), owner)
        self.assertEqual(store.get(run.run_id), before)
        self.assertEqual(receipts.get(store, body["submission_id"])[0], associated)
        hidden = other.get("/api/trainer/submissions", headers=other_headers, params={"project_scope": self.scope})
        self.assertEqual(hidden.status_code, 200, hidden.text)
        self.assertEqual(hidden.json()["items"], [])
        summary = other.get("/api/trainer/model-library", params={**params, "summary": True}, headers=other_headers)
        self.assertEqual(summary.status_code, 200, summary.text)
        self.assertEqual(summary.json()["items"], [])
        self.assertEqual(other.get(result_view, params=params, headers=other_headers).status_code, 404)
        combined = other.get("/api/trainer/history", params=params, headers=other_headers)
        self.assertEqual(combined.status_code, 200, combined.text)
        self.assertEqual(combined.json()["runs"], [])
        self.assertEqual(combined.json()["submissions"], [])
        self.assertEqual(self.client.get("/api/trainer/model-library", params={"project_scope": self.scope}).json()["items"], [])
        self.assertEqual(self.client.get("/api/trainer/runs/" + run.run_id + "/results",
            params={"project_scope": self.scope}).status_code, 404)
        self.assertEqual(self.client.post("/api/trainer/history-archive", headers=headers,
            json={**request, "expected_revision": response.json()["archive"]["revision"], "operation": "restore"}).status_code, 409)

    def test_permanent_deletion_of_failed_setup_preserves_anti_replay_identity(self):
        body, _, _ = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipt = receipts.transition(store, body["submission_id"], receipt["revision"], "failed",
                                      error="unsupported_preparation_geometry")
        entry = {"kind": "submission", "id": body["submission_id"], "revision": receipt["revision"],
                 "run_id": None, "run_revision": None}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        request = {"project_scope": self.scope, "expected_revision": 0, "entries": [entry]}
        endpoint = "/api/trainer/history-deletion"
        preview = self.client.post(endpoint + "/preview", headers=headers, json=request)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["reclaimable_bytes"], 0)
        self.assertEqual(preview.json()["blockers"], [])
        result = self.client.post(endpoint + "/confirm", headers=headers,
            json={**request, "preview_token": preview.json()["preview_token"]})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["archive"]["deleted"], [entry])
        self.assertEqual(receipts.get(store, body["submission_id"])[0], receipt)
        params = {"project_scope": self.scope}
        self.assertEqual(self.client.get("/api/trainer/submissions", headers=headers, params=params).json()["items"], [])
        with patch.object(self.jobs, "_schedule") as schedule:
            duplicate = self.client.post("/api/trainer/submissions", headers=headers, json=body)
            self.assertIn(duplicate.status_code, (404, 409), duplicate.text)
            retry = self.client.post("/api/trainer/submissions/" + body["submission_id"] + "/retry-preparation",
                headers=headers, json={**params, "expected_revision": receipt["revision"]})
            self.assertIn(retry.status_code, (404, 409), retry.text)
            schedule.assert_not_called()

    def test_batch_archive_preserves_receipts_and_runs_and_is_revision_bound(self):
        body, plan, execution = association_fixture(self.scope)
        body["experiment_name"] = "Road trial"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        params = {"project_scope": self.scope}
        endpoint = "/api/trainer/history-archive"
        directory = self.project_storage.root / "history-archive-v1"
        empty = self.client.get(endpoint, headers=headers, params=params)
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json(), {"project_scope": self.scope, "revision": 0, "entries": []})
        self.assertFalse(directory.exists())
        self.assertEqual(self.client.get(endpoint, params=params).status_code, 403)
        store = TrainingRunStore.initialize(project=self.project_storage)
        receipt, _, _ = receipts.accept(store, kind="training", intent=body)
        receipts.transition(store, body["submission_id"], receipt["revision"], "preparing")
        original = store._create(plan, **execution, submission_id=body["submission_id"])
        original = store.request_cancel(original.run_id, expected_revision=original.revision)
        retry = {"project_scope": self.scope, "submission_id": uuid.uuid4().hex,
                 "source_run_id": original.run_id, "expected_revision": original.revision}
        pending, _, _ = receipts.accept(store, kind="retry", intent=retry, retry_of=original.run_id)
        receipts.transition(store, retry["submission_id"], pending["revision"], "preparing")
        active = store._create(plan, **execution, submission_id=retry["submission_id"])
        failed_body, _, _ = association_fixture(self.scope)
        failed, _, _ = receipts.accept(store, kind="training", intent=failed_body)
        failed = receipts.transition(store, failed_body["submission_id"], failed["revision"], "failed",
                                     error="unsupported_preparation_geometry")
        associated, _ = receipts.get(store, body["submission_id"])
        first = {"kind": "submission", "id": body["submission_id"], "revision": associated["revision"],
                 "run_id": original.run_id, "run_revision": original.revision}
        second = {"kind": "submission", "id": failed_body["submission_id"], "revision": failed["revision"],
                  "run_id": None, "run_revision": None}
        blocked = {"kind": "submission", "id": retry["submission_id"], "revision": 3,
                   "run_id": active.run_id, "run_revision": active.revision}
        request = {"project_scope": self.scope, "expected_revision": 0, "operation": "archive",
                   "entries": [first, second]}
        before = store.list_runs()
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**request, "entries": [first, blocked]}).status_code, 409)
        self.assertFalse(directory.exists())
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**request, "entries": [{**first, "run_revision": 1}]}).status_code, 409)
        result = self.client.post(endpoint, json=request, headers=headers)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["revision"], 1)
        self.assertCountEqual(result.json()["entries"], [first, second])
        self.assertEqual(self.client.post(endpoint, json=request, headers=headers).status_code, 409)
        reopened = training_submissions.TrainingSubmissions()
        self.addCleanup(reopened.close)
        other = self.client_for(reopened)
        other_headers = {"X-Trainer-Control": reopened.token(self.scope)}
        self.assertEqual(other.get(endpoint, headers=other_headers, params=params).json(), result.json())
        history = other.get("/api/trainer/submissions", headers=other_headers, params={**params, "history": "true"})
        self.assertEqual(history.status_code, 200, history.text)
        records = {row["submission_id"]: row for row in history.json()["items"]}
        self.assertEqual(records[retry["submission_id"]]["experiment_id"], body["submission_id"])
        self.assertEqual(records[retry["submission_id"]]["experiment_name"], "Road trial")
        self.assertEqual(records[retry["submission_id"]]["associated_run"]["run_id"], active.run_id)
        restored = other.post(endpoint, headers=other_headers, json={**request, "operation": "restore",
                                 "expected_revision": 1, "entries": [first]})
        self.assertEqual(restored.status_code, 200, restored.text)
        self.assertEqual(restored.json()["entries"], [second])
        self.assertEqual(store.list_runs(), before)
        self.assertEqual(receipts.get(store, body["submission_id"])[0], associated)
        self.assertEqual(receipts.get(store, failed_body["submission_id"])[0], failed)

    def test_archive_legacy_run_and_refuse_corrupt_archive(self):
        _, plan, execution = association_fixture(self.scope)
        store = TrainingRunStore.initialize(project=self.project_storage)
        legacy = store._create(plan, **execution)
        legacy = store.request_cancel(legacy.run_id, expected_revision=legacy.revision)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        params = {"project_scope": self.scope}
        endpoint = "/api/trainer/history-archive"
        entry = {"kind": "run", "id": legacy.run_id, "revision": legacy.revision,
                 "run_id": None, "run_revision": None}
        request = {**params, "expected_revision": 0, "operation": "archive", "entries": [entry]}
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**request, "entries": [entry, entry]}).status_code, 409)
        before = store.list_runs()
        response = self.client.post(endpoint, headers=headers, json=request)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["entries"], [entry])
        self.assertEqual(store.list_runs(), before)
        foreign = "a" * 64
        self.assertEqual(self.client.get(endpoint, params={"project_scope": foreign},
            headers={"X-Trainer-Control": self.jobs.token(foreign)}).status_code, 404)
        marker = self.project_storage.root / "history-archive-v1" / "archive.json"
        marker.write_bytes(b'{}')
        self.assertEqual(self.client.get(endpoint, headers=headers, params=params).status_code, 409)
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**request, "expected_revision": 1, "operation": "restore"}).status_code, 409)
        self.assertEqual(marker.read_bytes(), b'{}')
        self.assertEqual(store.list_runs(), before)

    def test_discard_setup_requires_exact_observation_and_absence_of_owner(self):
        body, _, _ = association_fixture(self.scope)
        body["prepare_only"] = True
        store = TrainingRunStore.initialize(project=self.project_storage)
        record, _, _ = receipts.accept(store, kind="training", intent=body)
        record = receipts.transition(store, body["submission_id"], record["revision"], "preparing")
        receipts.record_preparation(store, body["submission_id"], "b" * 64, 4, 4, ready=True)
        record, _ = receipts.get(store, body["submission_id"])
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        endpoint = f"/api/trainer/submissions/{body['submission_id']}/discard"
        payload = {"project_scope": self.scope, "expected_revision": record["revision"],
                   "expected_updated_at": record["updated_at"], "expected_status": "preparation_ready"}
        with receipts.lease(store):
            response = self.client.post(endpoint, headers=headers, json=payload)
            self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(receipts.get(store, body["submission_id"])[0], record)
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**payload, "expected_revision": 1}).status_code, 409)
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={**payload, "expected_status": "preparation_unverified"}).status_code, 409)
        response = self.client.post(endpoint, headers=headers, json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "cancelled")
        self.assertEqual(response.json()["revision"], record["revision"] + 1)
        self.assertEqual(store.list_runs(), ())
        self.assertEqual(receipts.get(store, body["submission_id"])[0]["intent"], body)
        self.assertEqual(self.client.post(endpoint, headers=headers, json=payload).status_code, 409)

    def test_import_evaluation_requires_exact_ready_preparation(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.training_submission_intent import validate_recorded_intent
        source = self.proposal(self.images)
        source.pop("checkpoint_reference")
        source.update(prepare_only=True, tensor_parent={"version_id":"a"*64, "sha256":"b"*64,
                                                        "trust_acknowledged":True})
        intent = dict(submission_id=uuid.uuid4().hex, project_scope=self.scope, preparation=source,
                      profile="trusted-local-v1", device="cpu", dataset="training_validation",
                      settings=dict(DEFAULT_SETTINGS, image_size=96, max_detections=32))
        validate_recorded_intent("evaluation", intent)
        headers = {"X-Trainer-Control":self.jobs.token(self.scope)}
        for changes in (dict(source_run_id=uuid.uuid4().hex), dict(checkpoint_role="last"),
                        dict(preparation=dict(source, project_scope="0"*64)),
                        dict(preparation=dict(source, tensor_parent=None)), dict(dataset="independent_test"),
                        dict(submission_id=source["submission_id"]), dict(device="cuda")):
            with self.assertRaises((ValueError, domain.TrainingRunError)):
                validate_recorded_intent("evaluation", {**intent, **changes})
            self.assertEqual(self.client.post("/api/trainer/evaluations", json={**intent, **changes},
                                              headers=headers).status_code, 422)
        response = self.client.post("/api/trainer/evaluations", json=intent, headers=headers)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIsNone(self.jobs._thread)

    def test_imported_independent_evaluation_requires_snapshot_and_ready_receipt(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.training_submission_intent import validate_recorded_intent
        from gui.web.backend.schemas import TrainerTensorEvaluationRequest

        source = self.proposal(self.images)
        source.pop("checkpoint_reference")
        source.update(prepare_only=True, tensor_parent={"version_id":"a"*64, "sha256":"b"*64,
                                                        "trust_acknowledged":True})
        intent = dict(submission_id=uuid.uuid4().hex, project_scope=self.scope, preparation=source,
                      profile="trusted-local-v1", device="cpu", dataset="independent_test",
                      snapshot_id="c"*64, settings=dict(DEFAULT_SETTINGS, image_size=96, max_detections=32))
        validate_recorded_intent("evaluation", intent)
        self.assertEqual(TrainerTensorEvaluationRequest.model_validate(intent).model_dump(mode="json"), intent)
        headers = {"X-Trainer-Control":self.jobs.token(self.scope)}
        response = self.client.post("/api/trainer/evaluations", json=intent, headers=headers)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIsNone(self.jobs._thread)
        for changes in (dict(snapshot_id=None), dict(snapshot_id="not-a-digest"), dict(dataset="training_validation")):
            response = self.client.post("/api/trainer/evaluations", json={**intent, **changes}, headers=headers)
            self.assertEqual(response.status_code, 422, response.text)

    def test_campaign_candidate_evaluation_rejected_before_receipt_on_mismatch(self):
        from core.trainer import operational_campaign as campaign
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.model_lake import ModelLake
        settings = dict(DEFAULT_SETTINGS, image_size=160, max_detections=32,
                        inference_profile="square_letterbox_v1")
        prep, original, child = (uuid.uuid4().hex for _ in range(3))
        version = "a"*64
        partition = {"test_snapshot_id": "b"*64}
        reservation = {"preparation":{"intent":{"submission_id":prep}}, "partition":partition,
                       "settings":settings}
        state = {"revision":1,"events":[{"action":campaign.DECLARATION,"campaign":reservation}],
                 "versions":{version:{"id":version,"status":"candidate",
                    "source":{"run_id":child,"role":"best"}}}}
        history = ({"submission_id":prep,"run_id":child,"phase":"finished"},
                   {"submission_id":original,"run_id":original,"phase":"finished",
                    "intent":{"preparation":reservation["preparation"]["intent"]}})
        runs = ({"run_id":child,"state":"SUCCEEDED"},{"run_id":original,"state":"SUCCEEDED"})
        intent = {"project_scope":self.scope,"submission_id":uuid.uuid4().hex,
                  "source_run_id":child,"model_version_id":version,"checkpoint_role":"best",
                  "dataset":"independent_test","snapshot_id":partition["test_snapshot_id"],
                  "profile":"trusted-local-v1","device":"cpu","settings":settings}
        headers = {"X-Trainer-Control":self.jobs.token(self.scope)}
        store = TrainingRunStore.initialize(project=self.project_storage)
        self.assertEqual(campaign.preconditions(state,runs,history)["phase"],"evaluate_candidate")
        with patch.object(ModelLake,"_read",return_value=state), patch(
                "core.trainer.storage_resources._run_state",return_value=(runs,history)), patch.object(
                self.jobs,"_schedule") as schedule:
            for changes in ({"settings":dict(settings,image_size=192)},{"snapshot_id":"c"*64},
                            {"dataset":"training_validation","snapshot_id":None},
                            {"model_version_id":None},{"checkpoint_role":"last"},
                            {"source_run_id":uuid.uuid4().hex},
                            {"profile":"strict-linux-cpu-v1"},
                            {"device":"GPU-11111111-1111-1111-1111-111111111111"}):
                with self.subTest(changes=changes):
                    response=self.client.post("/api/trainer/evaluations",json={**intent,**changes},headers=headers)
                    self.assertEqual(response.status_code,409,response.text)
                    self.assertEqual(response.json()["detail"]["code"],"campaign_population_mismatch")
                    self.assertIsNone(receipts.get(store,intent["submission_id"])[0])
            runs[0]["state"]="RUNNING"
            early=self.client.post("/api/trainer/evaluations",json=intent,headers=headers)
            self.assertEqual(early.status_code,409,early.text)
            self.assertEqual(early.json()["detail"]["code"],"campaign_population_mismatch")
            self.assertIsNone(receipts.get(store,intent["submission_id"])[0])
            runs[0]["state"]="SUCCEEDED"
            schedule.assert_not_called()
            accepted=self.client.post("/api/trainer/evaluations",json=intent,headers=headers)
            self.assertEqual(accepted.status_code,202,accepted.text)
            self.assertIsNotNone(receipts.get(store,intent["submission_id"])[0])
            schedule.assert_called_once()
            # Once adoption has happened, exploratory evaluations are not
            # tied to the historical first-cycle reservation.
            state["events"].append({"action":campaign.ADOPTION})
            later={**intent,"submission_id":uuid.uuid4().hex,"settings":dict(settings,image_size=192)}
            response=self.client.post("/api/trainer/evaluations",json=later,headers=headers)
            self.assertEqual(response.status_code,202,response.text)
            self.assertEqual(schedule.call_count,2)

    def test_campaign_release_requires_recorded_closure(self):
        from core.trainer import operational_campaign as campaign
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.model_lake import ModelLake
        prep, original, child, candidate = (uuid.uuid4().hex for _ in range(4))
        version = "a"*64
        reservation = {"preparation":{"intent":{"submission_id":prep}},
                       "partition":{"test_snapshot_id":"b"*64},"settings":dict(DEFAULT_SETTINGS)}
        declared = {"action":campaign.DECLARATION,"campaign":reservation}
        rejected = {"action":"reject","version_id":version}
        def history(**phases):
            return tuple({"submission_id":key,"run_id":key,"phase":phases.get(name,"associated"),
                          "intent":{"preparation":reservation["preparation"]["intent"]} if name=="original" else {}}
                         for name,key in (("adaptation",prep),("original",original),("candidate",candidate)))
        def runs(state="SUCCEEDED"):
            return tuple({"run_id":key,"state":"SUCCEEDED" if key!=candidate else state}
                         for key in (prep,original,candidate))
        cases = {"assessment did not pass":([declared],"candidate",runs(),history()),
                 "candidate run failed":([declared],"candidate",runs("FAILED"),history()),
                 "candidate submission failed":([declared],"candidate",runs()[:2],history(candidate="failed")),
                 "adaptation cancelled":([declared],"candidate",runs()[1:2],history(adaptation="cancelled")[:2]),
                 "candidate rejected":([declared,rejected],"rejected",runs(),history())}
        headers = {"X-Trainer-Control":self.jobs.token(self.scope)}
        store = TrainingRunStore.initialize(project=self.project_storage)
        for name,(events,status,observed,records) in cases.items():
            state = {"revision":len(events),"events":events,"versions":{version:{"id":version,"status":status,
                     "source":{"run_id":child,"role":"best"}}}}
            intent = {"project_scope":self.scope,"submission_id":uuid.uuid4().hex,"source_run_id":uuid.uuid4().hex,
                      "model_version_id":None,"checkpoint_role":"best","dataset":"training_validation",
                      "snapshot_id":None,"profile":"trusted-local-v1","device":"cpu",
                      "settings":dict(DEFAULT_SETTINGS)}
            with self.subTest(case=name), patch.object(ModelLake,"_read",return_value=state), patch(
                    "core.trainer.storage_resources._run_state",return_value=(observed,records)), patch.object(
                    self.jobs,"_schedule") as schedule:
                response=self.client.post("/api/trainer/evaluations",json=intent,headers=headers)
                self.assertEqual((response.status_code,response.json()["detail"]["code"]),
                                 (409,"campaign_population_mismatch"))
                self.assertIsNone(receipts.get(store,intent["submission_id"])[0])
                schedule.assert_not_called()
                state["events"]=[*events,{"action":"close_operational_campaign"}]
                response=self.client.post("/api/trainer/evaluations",json=intent,headers=headers)
                self.assertEqual(response.status_code,202,response.text)
                schedule.assert_called_once()

    def test_unverified_registry_refuses_admission_without_side_effects(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.model_lake import REGISTRY, ModelLake
        from tests.core.trainer.test_model_intake import sha, tensor_file
        lake = ModelLake(self.project_storage)
        data = tensor_file()
        row = lake.stage_weights(data,sha(data),name="Private name",revision=0)
        registry = lake.root / REGISTRY
        original = registry.read_bytes()
        preparation = self.proposal(self.images)
        preparation.pop("checkpoint_reference")
        preparation.update(prepare_only=True,tensor_parent={"version_id":row["id"],"sha256":sha(data),
                                                            "trust_acknowledged":True})
        store = TrainingRunStore.initialize(project=self.project_storage)
        record,_,_ = receipts.accept(store,kind="training",intent=preparation)
        receipts.transition(store,preparation["submission_id"],record["revision"],"preparing")
        receipts.record_preparation(store,preparation["submission_id"],"d"*64,1,1,ready=True)
        ready = receipts.get(store,preparation["submission_id"])[0]
        common = {"project_scope":self.scope,"profile":"trusted-local-v1","device":"cpu","dataset":"training_validation"}
        def requests():
            launch = "/api/trainer/submissions/"+preparation["submission_id"]+"/launch-prepared"
            return (("/api/trainer/evaluations",{**common,"submission_id":uuid.uuid4().hex,
                        "source_run_id":uuid.uuid4().hex,"checkpoint_role":"best"}),
                    ("/api/trainer/evaluations",{**common,"submission_id":uuid.uuid4().hex,"preparation":preparation,
                        "settings":dict(DEFAULT_SETTINGS,max_detections=32)}),
                    (launch,{"project_scope":self.scope,"expected_revision":ready["revision"]}))
        headers = {"X-Trainer-Control":self.jobs.token(self.scope)}
        def refused(code,status=409):
            for route,body in requests():
                with self.subTest(code=code,route=route), patch.object(self.jobs,"_schedule") as schedule:
                    with self.assertLogs(level="WARNING") as log:
                        response = self.client.post(route,json=body,headers=headers)
                    self.assertEqual((response.status_code,response.json()["detail"]["code"]),(status,code))
                    for private in (str(self.workspace),self.workspace.name,REGISTRY,"Traceback","Error("):
                        self.assertNotIn(private,response.text)
                    self.assertIn("Traceback","".join(log.output))
                    schedule.assert_not_called()
                    self.assertEqual([item for item,_ in receipts.list_recent(store)[0]],[ready])
        altered = original.replace(b"Private name",b"Another name")
        self.assertNotEqual(altered,original)
        for content in (b"",b"{",b"\x00"*64,altered,original[:-1]):
            registry.write_bytes(content)
            refused("registry_invalid")
            self.assertEqual(registry.read_bytes(),content)
        registry.unlink()
        refused("registry_invalid")
        self.assertFalse(registry.exists())
        registry.write_bytes(original)
        for access in ("_read","_locked"):
            with patch.object(ModelLake,access,side_effect=PermissionError(13,"denied",str(registry))):
                refused("storage_unavailable",503)
        for route,body in requests():
            with self.subTest(route=route), patch.object(ModelLake,"_read",side_effect=AssertionError("defect")), \
                    self.assertRaisesRegex(AssertionError,"defect"):
                self.client.post(route,json=body,headers=headers)
        with patch.object(self.jobs,"_schedule") as schedule:
            for route,body in requests():
                self.assertEqual(self.client.post(route,json=body,headers=headers).status_code,202)
            self.assertEqual(schedule.call_count,3)

    def test_tensor_submission_requires_explicit_bound_preparation(self):
        from core.trainer.training_submission_intent import validate_recorded_intent
        from core.trainer.model_lake import ModelLake
        from tests.core.trainer.test_model_intake import sha, tensor_file

        body = self.proposal(self.images)
        body.pop("checkpoint_reference")
        data = tensor_file()
        row = ModelLake(self.project_storage).stage_weights(data, sha(data), name="small", revision=0)
        selection = {"version_id": row["id"], "sha256": sha(data), "trust_acknowledged": True}
        body.update(prepare_only=True, tensor_parent=selection)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        for changes in ({"prepare_only": None}, {"tensor_parent": dict(selection, trust_acknowledged=False)},
                        {"tensor_parent": dict(selection, trust_acknowledged=1)},
                        {"registered_parent": {"version_id": row["id"], "role": "best"}},
                        {"workload": "local_research"}):
            rejected = {**body, **changes}
            with self.assertRaises(ValueError):
                validate_recorded_intent("training", rejected)
            self.assertEqual(self.client.post("/api/trainer/submissions", json=rejected, headers=headers).status_code, 422)
        # A graph resource is legal as an intent; the exact staged model
        # binding must still fail at preparation, before a run is associated.
        import uuid
        mismatch={**body,"submission_id":uuid.uuid4().hex,"model":"yolo11n.pt"}
        validate_recorded_intent("training",mismatch)
        response=self.client.post("/api/trainer/submissions",json=mismatch,headers=headers)
        self.assertEqual(response.status_code,202,response.text)
        self.wait_for_job()
        invalid,run=receipts.get(TrainingRunStore.open(project=self.project_storage),mismatch["submission_id"])
        self.assertIsNone(run)
        self.assertEqual(invalid["phase"],"failed")
        import sys
        self.assertEqual(invalid["error"],"incompatible_tensor_source" if sys.platform=="win32" else "host_profile_unavailable")
        validate_recorded_intent("training", body)
        response = self.client.post("/api/trainer/submissions", json=body, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        self.wait_for_job()
        receipt, run = receipts.get(TrainingRunStore.open(project=self.project_storage), body["submission_id"])
        self.assertIsNone(run)
        self.assertEqual(receipt["intent"], body)
        self.assertEqual(receipt["phase"], "failed")
        self.assertIn(receipt["error"], ("incompatible_tensor_source", "host_profile_unavailable"))

    def test_preparation_memory_failure_records_original_measurements(self):
        body = self.proposal(self.images)
        body.update(workload="local_research", prepare_only=True)
        gib = 1 << 30

        def fail_at_resources(project, body, *, stage_progress, **kwargs):
            stage_progress("resources")
            with mock_virtual_memory(available=4*gib):
                training_submissions.capacity.local_resource_preflight(
                    self.storage, data_bytes=gib//2, model=body.model, batch=2,
                    image_size=160, accelerated=False)

        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        path = "/api/trainer/submissions/" + body["submission_id"]
        with patch.object(training_submissions, "_plan_and_request", side_effect=fail_at_resources):
            reply = self.client.post("/api/trainer/submissions", json=body, headers=headers)
            self.assertEqual(reply.status_code, 202, reply.text)
            self.wait_for_job()
        job = self.client.get(path, params={"project_scope": self.scope}, headers=headers).json()
        self.assertEqual(job["error"], "local_insufficient_memory")
        self.assertEqual(job["preparation_activity"]["stage"], "resources")
        self.assertEqual(job["preparation_failure"], {
            "schema_version": 1, "kind": "ram", "code": "local_insufficient_memory",
            "dataset_bytes": gib//2, "worker_bytes": 6*gib,
            "reserve_bytes": 2*gib, "available_bytes": 4*gib})
        self.jobs.close()
        reopened = training_submissions.TrainingSubmissions()
        self.addCleanup(reopened.close)
        client = self.client_for(reopened)
        headers = {"X-Trainer-Control": reopened.token(self.scope)}
        with mock_virtual_memory(available=30*gib):
            response = client.get(path, params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), job)
        store = TrainingRunStore.open(project=self.project_storage)
        self.assertEqual(store.list_runs(), ())
        record, _ = receipts.get(store, body["submission_id"])
        self.assertEqual(record["preparation_failure"], job["preparation_failure"])
        writable = TrainingRunStore.open(project=self.project_storage, writable=True)
        child_intent = {**record["intent"], "submission_id": uuid.uuid4().hex}
        child, _, _ = receipts.accept(writable, kind="training", intent=child_intent,
                                      preparation_retry_of=record["submission_id"],
                                      preparation_retry_revision=record["revision"])
        self.assertNotIn("preparation_failure", child)
        with self.assertRaises(domain.TrainingRunError):
            receipts.transition(writable, child["submission_id"], child["revision"], "failed",
                                error="local_insufficient_memory",
                                diagnostic={**job["preparation_failure"], "available_bytes": 30*gib})
        self.assertEqual(receipts.get(writable, child["submission_id"])[0], child)
        self.assertEqual(receipts.get(writable, body["submission_id"])[0], record)

    def test_receipt_reopens_and_duplicate_intent_does_not_prepare_again(self):
        body = self.proposal(self.images)
        path = "/api/trainer/submissions"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.assertEqual(self.client.post(path, json=body, headers=headers).status_code, 202)
        for job in self.poll(body, headers):
            if job["status"] == "failed":
                break
        self.jobs.close()
        reopened = training_submissions.TrainingSubmissions()
        self.addCleanup(reopened.close)
        client = self.client_for(reopened)
        headers = {"X-Trainer-Control": reopened.token(self.scope)}
        with patch.object(training_submissions, "_plan_and_request",
                          side_effect=AssertionError("duplicate started preparation")):
            response = client.get(path + "/" + body["submission_id"],
                                  params={"project_scope": self.scope}, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), job)
            self.assertEqual(client.post(path, json=body, headers=headers).json(), job)
            conflict = client.post(path, json={**body, "epochs": 2}, headers=headers)
            self.assertEqual(conflict.status_code, 409, conflict.text)
        self.assertEqual(TrainingRunStore.open(project=self.project_storage).list_runs(), ())

    def test_cuda_device_label_uses_name_and_vram_but_preserves_uuid(self):
        device = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.object(training_submissions.sys, "platform", "win32"), \
                patch.object(training_submissions, "native_availability",
                             return_value=SimpleNamespace(native_identity_available=True)), \
                patch.object(training_submissions, "_framework_site", return_value=object()), \
                patch.object(training_submissions.gpu, "discover_devices",
                             return_value=((device, 6144, 6000, "NVIDIA GeForce RTX 3060 Laptop GPU"),)) as discovery:
            caps = training_submissions.capabilities()
        discovery.assert_called_once_with(include_names=True)
        self.assertEqual(caps["devices"][1]["label"], "CUDA \u00b7 6 GiB VRAM \u00b7 RTX 3060 Laptop GPU")
        self.assertEqual(caps["devices"][1]["id"], device)
        self.assertEqual(caps["devices"][1]["total_mib"], 6144)
        self.assertEqual(caps["devices"][1]["free_mib"], 6000)
        self.assertIn(device, caps["profiles"][training_submissions.TRUSTED])

    def test_cuda_device_label_falls_back_to_ordinal_without_exposing_uuid(self):
        device = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.object(training_submissions.sys, "platform", "win32"), \
                patch.object(training_submissions, "native_availability",
                             return_value=SimpleNamespace(native_identity_available=True)), \
                patch.object(training_submissions, "_framework_site", return_value=object()), \
                patch.object(training_submissions.gpu, "discover_devices",
                             return_value=((device, 8192, 8000, None),)):
            caps = training_submissions.capabilities()
        self.assertEqual(caps["devices"][1]["label"], "CUDA \u00b7 8 GiB VRAM \u00b7 GPU 1")
        self.assertEqual(caps["devices"][1]["id"], device)

    def test_strict_profile_requires_writable_startup(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed), \
                    patch.object(training_submissions.sys, "platform", "linux"), \
                    patch.object(training_submissions, "_framework_site", return_value=object()), \
                    patch.object(training_submissions, "native_availability",
                                 return_value=SimpleNamespace(native_identity_available=True)), \
                    patch.object(training_submissions.gpu, "discover_devices", return_value=()), \
                    patch.object(training_submissions, "probe_writable_startup",
                                 side_effect=None if allowed else training_submissions.ContainmentUnavailable("UID_MAP")):
                capability = training_submissions.capabilities()
            self.assertEqual(capability["profiles"][training_submissions.STRICT], ["cpu"] if allowed else [])
            self.assertEqual(capability["profiles"][training_submissions.TRUSTED], [])
            self.assertEqual(capability["profile_reasons"][training_submissions.STRICT],
                             None if allowed else "host_profile_unavailable")


    def test_rejects_remote_origin_project_and_unverified_checkpoint(self):
        body = self.proposal(self.images)
        path = "/api/trainer/submissions"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.assertEqual(self.client.post(path, json=body).status_code, 403)
        self.assertEqual(self.client.post(path, json=body, headers={**headers, "Origin": "https://example.org"}).status_code, 403)
        foreign = "a" * 64
        self.assertEqual(self.client.post(path, json={**body, "project_scope": foreign},
                                         headers={"X-Trainer-Control": self.jobs.token(foreign)}).status_code, 404)
        remote = self.client_for(self.jobs, peer="192.0.2.10")
        self.assertEqual(remote.post(path, json=body, headers=headers).status_code, 403)
        (self.weights / ("a" * 32 + ".pt")).write_bytes(b"untrusted fixture")
        submitted = self.client.post(path, json=body, headers=headers)
        self.assertEqual(submitted.status_code, 202, submitted.text)
        for job in self.poll(body, headers):
            if job["status"] == "failed":
                self.assertEqual(job["error"], "untrusted_checkpoint")
                self.assertIsNone(job["run_id"])
                break

    def test_missing_checkpoint_unsupported_model_and_ineligible_device_never_create_run(self):
        body = self.proposal(self.images)
        path = "/api/trainer/submissions"
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        for changes, expected in (({}, "checkpoint_not_found"),
                                  ({"model": "yolo99x.pt"}, "trusted_checkpoint_unavailable"),
                                  ({"device": "GPU-00000000-0000-0000-0000-000000000000"},
                                   "host_profile_unavailable")):
            candidate = {**body, **changes, "submission_id": uuid.uuid4().hex}
            pin = training_submissions.CHECKPOINTS["yolov8n.pt"]
            identity = SimpleNamespace(byte_count=pin.byte_count, sha256=pin.sha256)
            checkpoint = (patch.object(training_submissions, "_checkpoint", return_value=(identity, b""))
                          if "device" in changes else nullcontext())
            with checkpoint, patch.object(training_submissions, "capabilities", return_value={"profiles": {}}):
                self.assertEqual(self.client.post(path, json=candidate, headers=headers).status_code, 202)
                for job in self.poll(candidate, headers):
                    if job["status"] == "failed":
                        self.assertEqual(job["error"], expected)
                        self.assertIsNone(job["run_id"])
                        break

    def test_shutdown_during_preparation_retains_cancelled_receipt_without_creating_run(self):
        body = self.proposal(self.images)
        entered, release = threading.Event(), threading.Event()

        def prepare(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            return None, None

        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        with patch.object(training_submissions, "_plan_and_request", side_effect=prepare):
            self.assertEqual(self.client.post("/api/trainer/submissions", json=body, headers=headers).status_code, 202)
            self.assertTrue(entered.wait(5))
            with ThreadPoolExecutor(max_workers=1) as executor:
                shutting_down = executor.submit(self.jobs.close)
                begin = time.monotonic()
                while not self.jobs._closed and time.monotonic() - begin < 1:
                    time.sleep(.01)
                release.set()
                shutting_down.result(timeout=5)
        self.assertEqual(self.jobs.get(self.project_storage, body["submission_id"])["status"], "cancelled")
        self.assertIsNone(self.jobs.get(self.project_storage, body["submission_id"])["run_id"])
        self.assertEqual(TrainingRunStore.open(project=self.project_storage).list_runs(), ())


@unittest.skipUnless(os.environ.get("CTL_QUALIFY_REAL_TRAINING") == "1", "explicit native application qualification")
class ApplicationNativeAcceptance(ApplicationFixture, unittest.TestCase):
    def exercise(self, *, profile="trusted-local-v1", cuda=False, cancel=False, research=False,
                 model="yolov8n.pt", images=8, check_evaluation_lifecycle=False, independent=False,
                 train_only=False, extended_epochs=None, research_settings=None, reclaim_before_start=False,
                 guided=False, local_epochs=None, local_batch=None, cancel_after_checkpoint=False,
                 class_fixture=False):
        if sys.platform == "win32":
            from core.trainer import training_launch_windows as native
        else:
            from core.trainer import training_launch_linux as native
        from core.trainer.training_supervisor import TrainingRunSupervisor
        native_create = native._Child
        abort = TrainingRunSupervisor._abort
        children = []

        def capture_abort(supervisor, owner, error):
            locations = [(Path(frame.filename).name, frame.lineno, frame.name)
                         for frame in traceback.extract_tb(error.__traceback__)]
            print("APP_ABORT", type(error).__name__, getattr(error, "code", None), locations, flush=True)
            try:
                return abort(supervisor, owner, error)
            finally:
                if children:
                    child = children[-1]
                    print("APP_NATIVE_EXIT", getattr(child, "exit_code", None),
                          bytes(getattr(child, "diagnostic", b"")).decode("utf-8", "replace"), flush=True)

        def capture(*args, **kwargs):
            child = native_create(*args, **kwargs)
            children.append(child)
            return child

        self.enterContext(patch.object(native, "_Child", side_effect=capture))
        self.enterContext(patch.object(TrainingRunSupervisor, "_abort", capture_abort))
        path = Path(os.environ["CTL_QUALIFICATION_WEIGHTS"]) / model
        if model == "yolo11n.pt" and "CTL_APP_YOLO11_CHECKPOINT" in os.environ:
            path = Path(os.environ["CTL_APP_YOLO11_CHECKPOINT"])
        asset = path.read_bytes()
        pin = training_submissions.CHECKPOINTS[model]
        self.assertEqual((len(asset), hashlib.sha256(asset).hexdigest()), (pin.byte_count, pin.sha256))
        checkpoint = self.weights / ("a" * 32 + ".pt")
        checkpoint.write_bytes(asset)
        members = []
        annotations = []
        if class_fixture:
            from core.trainer.readiness import AppOutputLifecycle
            self.session.labels = ["crack", "joint", "absent"]
            self.lifecycle = AppOutputLifecycle(self.dataset, self.session.labels)
        for index in range(images):
            name = f"images/app-{index}.png"
            image = Image.new("RGB", (96, 96), (10 + index, 25, 30))
            ImageDraw.Draw(image).rectangle((28, 28, 65, 67), fill=(230, 231, 232))
            image.save(self.dataset / name)
            self.write_annotation(name, f"{index % 2 if class_fixture else 0} 0.5 0.5 0.375 0.375\n")
            if model.endswith("-seg.pt"):
                metadata_root = self.annotation_path(name).parents[2]
                polygon = metadata_root / "mask" / "yolo" / self.annotation_path(name).name
                polygon.parent.mkdir(parents=True, exist_ok=True)
                polygon.write_text("0 0.3125 0.3125 0.6875 0.3125 0.6875 0.6875 0.3125 0.6875\n",
                                   encoding="ascii")
                for kind, geometry in (
                    ("bbox", {"bbox_xyxy": [30, 30, 66, 66]}),
                    ("polygon", {"polygon": [[30, 30], [66, 30], [66, 66], [30, 66]]}),
                ):
                    annotations.append({"image_id": name, "annotation_format": kind, "canonical_label": "crack",
                                        "instance_id": 1, "geometry": geometry, "needs_review": False,
                                        "review_status": "reviewed",
                                        "provenance": {"origin": "manual", "human_modified": True}})
            self.session.images.append(name)
            members.append(name)
        if annotations:
            (metadata_root / "METADATA.json").write_text(json.dumps({"annotations": annotations}), encoding="utf-8")
        for name in members:
            self.approve(name)
        device = os.environ["CTL_QUALIFICATION_CUDA_UUID"] if cuda else "cpu"
        body = self.proposal(members, device=device, profile=profile,
                             epochs=local_epochs if local_epochs is not None else extended_epochs if extended_epochs is not None else 4 if research else 2 if cancel else 1,
                             research=research)
        if class_fixture:
            inventory = self.client.get("/api/trainer/inventory", params={"eligible": True, "page_size":112}).json()
            selected = {row["normalized_rel_path"]: row["stable_image_id"] for row in inventory["items"]
                        if row["normalized_rel_path"] in members}
            body["split"] = {"kind":"explicit", "policy_version":1,
                             "train_member_ids":[selected[name] for name in members[2:]],
                             "validation_member_ids":[selected[name] for name in members[:2]]}
        if extended_epochs is not None:
            body["workload"] = "extended_research"
        if local_epochs is not None:
            body["workload"] = "local_research"
        if local_batch is not None:
            body["batch_size"]=local_batch
        if research_settings is not None:
            body["research_settings"] = research_settings
        body["model"] = model
        cap = self.client.get("/api/trainer/capabilities", params={"checkpoint_reference": self.reference})
        self.assertEqual(cap.status_code, 200, cap.text)
        self.assertEqual(cap.json()["checkpoint_model"], model)
        self.assertIn(device, cap.json()["profiles"][profile])
        headers = {"X-Trainer-Control": cap.json()["control_token"]}
        if guided:
            body.update(prepare_only=True, experiment_name="Guided qualification",
                        experiment_description="Disposable native acceptance")
        if reclaim_before_start:
            original = {**body, "submission_id": uuid.uuid4().hex}
            reclaimed, _ = self.prepare_and_reclaim(original, headers)
        response = self.client.post("/api/trainer/submissions", json=body, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(self.client.post("/api/trainer/submissions", json=body, headers=headers).status_code, 202)
        if guided:
            self.wait_for_job()
            prepare_url = f"/api/trainer/submissions/{body['submission_id']}"
            reopened_owner = training_submissions.TrainingSubmissions()
            self.addCleanup(reopened_owner.close)
            reopened = self.client_for(reopened_owner)
            reopened_headers = {"X-Trainer-Control": reopened_owner.token(self.scope)}
            ready = reopened.get(prepare_url, params={"project_scope": self.scope}, headers=reopened_headers).json()
            self.assertEqual(ready["status"], "preparation_ready", ready)
            self.assertEqual(ready["experiment_name"], body["experiment_name"])
            self.assertEqual(TrainingRunStore.open(project=self.project_storage).list_runs(), ())
            self.assertEqual(children, [])
            print("GUIDED_PREPARATION_READY", ready["preparation"], flush=True)
            launch = self.client.post(prepare_url + "/launch-prepared", headers=headers,
                                      json={"project_scope": self.scope, "expected_revision": ready["revision"]})
            self.assertEqual(launch.status_code, 202, launch.text)
        competing = self.client.post("/api/trainer/submissions", json={**body, "submission_id": uuid.uuid4().hex},
                                     headers=headers)
        self.assertEqual(competing.status_code, 409, competing.text)
        states = set()
        requested = False
        for job in self.poll(body, headers, attempts=2200 if extended_epochs is not None else 300):
            if job["run_id"]:
                detail = f"/api/trainer/runs/{job['run_id']}"
                result = self.client.get(detail, params={"project_scope": self.scope})
                self.assertEqual(result.status_code, 200, result.text)
                current = result.json()["run"]
                states.add(current["state"])
                if (cancel and not requested and current["state"] == "RUNNING"
                        and (not cancel_after_checkpoint or current.get("recovery_checkpoint"))):
                    with ThreadPoolExecutor(max_workers=2) as traffic:
                        history = traffic.submit(self.client.get, "/api/trainer/runs",
                                                 params={"project_scope": self.scope})
                        outcome = self.client.post(detail + "/cancel", json={"project_scope": self.scope,
                                                   "expected_revision": current["revision"]})
                        self.assertEqual(history.result(timeout=10).status_code, 200)
                    self.assertIn(outcome.status_code, (200, 409), outcome.text)
                    requested = outcome.status_code == 200
            if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertIn(job["status"], ("finished", "cancelled"), job)
                break
        if cancel_after_checkpoint:
            self.wait_for_job()
        store = TrainingRunStore.open(project=self.project_storage)
        run = store.get(job["run_id"]).to_dict()
        reopened = self.client_for(training_submissions.TrainingSubmissions())
        self.assertEqual(reopened.get(detail, params={"project_scope": self.scope}).json()["run"]["state"], run["state"])
        self.assertIn("RUNNING", states)
        verified = reopened.get(detail + "/artifacts", params={"project_scope": self.scope})
        self.assertIsNotNone(run["launch"]["process_exit"], run)
        if cancel:
            self.assertTrue(requested)
            self.assertEqual(run["state"], "CANCELLED")
            self.assertEqual(verified.status_code, 404)
            self.assertTrue(children[0].closed)
            if sys.platform == "win32":
                self.assertIsNone(children[0].job)
                self.assertIsNone(children[0].worker_handle)
            print("APP_CANCELLATION", states, run["launch"]["process_exit"], flush=True)
            if cancel_after_checkpoint:
                return body, run, store, children
            return
        self.assertEqual(run["state"], "SUCCEEDED", run)
        self.assertEqual(run["launch"]["process_exit"]["exit_code"], 0)
        self.assertEqual(verified.status_code, 200, verified.text)
        self.assertEqual(verified.json()["output_sha256"], run["result"]["output_sha256"])
        artifacts = store._root / "work" / run["run_id"] / "artifacts"
        roles = {item["role"]: item for item in verified.json()["items"]}
        for role in ("best", "last"):
            raw = (artifacts / (role + ".pt")).read_bytes()
            self.assertEqual(roles[role]["bytes"], len(raw))
            self.assertEqual(roles[role]["sha256"], hashlib.sha256(raw).hexdigest())
        metrics = [json.loads(line) for line in (artifacts / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(len(metrics), body["epochs"])
        self.assertIn("metrics/mAP50(B)", metrics[-1])
        compare = """import sys, torch
first, after = (dict(torch.load(p, map_location='cpu', weights_only=False)['model'].named_parameters()) for p in sys.argv[1:])
n = sum(not torch.equal(value, after[key]) for key, value in first.items()
        if key in after and value.shape == after[key].shape)
assert n > 0
print(n)
"""
        verify_settings = self.workspace / "verify-settings"
        verify_settings.mkdir()
        verify_cache = self.workspace / "verify-cache"
        verify_cache.mkdir()
        verify_temp = self.workspace / "verify-temp"
        verify_temp.mkdir()
        probe = subprocess.run([sys.executable, "-B", "-c", compare, str(checkpoint), str(artifacts / "best.pt")],
                               cwd=self.workspace, capture_output=True, text=True, timeout=60, check=True,
                               env={**os.environ, "YOLO_CONFIG_DIR": str(verify_settings), "YOLO_OFFLINE": "true",
                                    "XDG_CACHE_HOME": str(verify_cache), "TORCH_HOME": str(verify_cache),
                                    "TMP": str(verify_temp), "TEMP": str(verify_temp), "TMPDIR": str(verify_temp),
                                    "YOLO_AUTOINSTALL": "false"})
        telemetry = next(line for line in children[0].diagnostic.decode().splitlines()
                         if line.startswith("training-evidence "))
        measured = json.loads(telemetry.removeprefix("training-evidence "))
        self.assertGreater(measured["optimizer_steps"], 0)
        if cuda:
            self.assertEqual(measured["device_uuid"], device)
            self.assertGreater(measured["cuda_peak_allocated_bytes"], 0)
        print("APP_SUCCEEDED", {"states": sorted(states), "epochs": len(metrics),
                                "changed_tensors": int(probe.stdout.splitlines()[-1]), "metrics": metrics[-1],
                                "training": measured,
                                "artifacts": verified.json()["items"]}, flush=True)

        training_result = reopened.get(detail + "/results", params={"project_scope": self.scope})
        self.assertEqual(training_result.status_code, 200, training_result.text)
        self.assertEqual(training_result.json()["checkpoints"]["best"]["sha256"], roles["best"]["sha256"])
        self.assertEqual(training_result.json()["checkpoints"]["last"]["sha256"], roles["last"]["sha256"])
        self.assertEqual(training_result.json()["final"], metrics[-1])
        class_evidence = training_result.json()["class_validation"]["checkpoints"]
        count = len(run["plan"]["split_plan"]["validation_member_ids"])
        for role in ("best", "last"):
            observed = class_evidence[role]
            self.assertEqual(observed["epoch"], training_result.json()["checkpoints"][role]["epoch"])
            self.assertEqual(observed["images"], count)
            self.assertEqual([row["label"] for row in observed["classes"]], self.session.labels)
            self.assertEqual([row["instances"] for row in observed["classes"]], [1, 1, 0] if class_fixture else [count])
            for row in observed["classes"]:
                self.assertEqual(row["box"] is not None, row["instances"] > 0)
                self.assertEqual(row["mask"] is not None, model.endswith("-seg.pt") and row["instances"] > 0)
        print("CLASS_VALIDATION_VERIFIED", class_evidence, flush=True)
        if reclaim_before_start:
            destination = self.project_storage.provider_dataset_destination()
            receipt, linked = receipts.get(store, body["submission_id"])
            publication_id = receipt["publication_id"]
            self.assertEqual(linked.run_id, run["run_id"])
            self.assertNotEqual(publication_id, reclaimed.publication_id)
            self.assertIsNone(publications.read_publication(destination, reclaimed.publication_id))
            immutable = publications.read_publication(destination, publication_id, include_assets=False)
            self.assertEqual(json.loads(immutable.manifest),
                             {**json.loads(reclaimed.manifest), "publication_id": publication_id})
            previous, _ = receipts.get(store, original["submission_id"])
            self.assertEqual(previous["phase"], "interrupted")
            self.assertEqual(previous["preparation"]["publication_id"], reclaimed.publication_id)
            budget = publications.diagnose(destination)
            self.assertEqual((budget["reservations"], budget["reclaimed"]), (1, 1))
            print("APP_RECLAIMED_PUBLICATION_SUCCESSOR", {"run_id": linked.run_id, "submission_id": body["submission_id"],
                  "original": reclaimed.publication_id, "successor": publication_id,
                  "charged_bytes": budget["charged_bytes"]}, flush=True)
        if profile == "strict-linux-cpu-v1":
            from core.trainer.training_cpu_policy import cpu_policy

            self.assertEqual(training_result.json()["provenance"]["cpu_policy"], cpu_policy())
            affinity, = [line for line in children[0].diagnostic.decode().splitlines()
                         if line.startswith("strict-cpu-affinity ")]
            self.assertIn(int(affinity.rsplit(" ", 1)[1]), (1, 2))
            print("APP_CPU_AFFINITY", affinity, flush=True)
        if research_settings is not None:
            from core.trainer.training_research_settings import validate_effective

            scientific = training_result.json()
            self.assertEqual(scientific["provenance"]["research_settings"], research_settings)
            validate_effective(scientific["effective_training_settings"], research_settings)
        if train_only:
            return body, run, store, children

        evaluation = {"submission_id": uuid.uuid4().hex, "project_scope": self.scope, "source_run_id": run["run_id"],
                      "checkpoint_role": "best", "dataset": "training_validation", "profile": profile, "device": device,
                      "settings": {"image_size": 96}}
        response = self.client.post("/api/trainer/evaluations", json=evaluation, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for job in self.poll(evaluation, headers):
            if job["status"] in ("failed", "cancelled", "finished"):
                self.assertEqual(job["status"], "finished",
                                 (job, [child.diagnostic.decode(errors="replace") for child in children]))
                break
        evaluated = TrainingRunStore.open(project=self.project_storage).get(job["run_id"]).to_dict()
        self.assertEqual(evaluated["state"], "SUCCEEDED")
        self.assertEqual(evaluated["launch"]["process_exit"]["exit_code"], 0)
        self.assertEqual(evaluated["evaluation"]["checkpoint_sha256"], roles["best"]["sha256"])
        result_url = f"/api/trainer/runs/{evaluated['run_id']}/results"
        exported = reopened.get(result_url, params={"project_scope": self.scope})
        self.assertEqual(exported.status_code, 200, exported.text)
        evidence = exported.json()
        self.assertEqual(evidence["kind"], "evaluation")
        count = len(run["plan"]["split_plan"]["validation_member_ids"])
        self.assertEqual(evidence["metrics"]["images"], count)
        self.assertEqual(evidence["metrics"]["instances"], count)
        self.assertIsNotNone(evidence["metrics"]["box"])
        self.assertEqual(evidence["metrics"]["mask"] is not None, model.endswith("-seg.pt"))
        self.assertIn("box_precision_recall", evidence["metrics"]["charts"]["curves"])
        self.assertEqual(len(evidence["metrics"]["charts"]["confusion_counts"]), 2)
        if model.endswith("-seg.pt"):
            self.assertIn("mask_precision_recall", evidence["metrics"]["charts"]["curves"])
            pixels = evidence["pixel_metrics"]["classes"][0]
            self.assertEqual(len(pixels["per_image"]), count)
            self.assertEqual(pixels["global_truth"], count * 37 * 37)
        csv = reopened.get(result_url, params={"project_scope": self.scope, "format": "csv"})
        self.assertEqual(csv.status_code, 200, csv.text)
        self.assertIn(evidence["output_sha256"], csv.text)
        if model.endswith("-seg.pt"):
            from statistics import mean

            exported_rows = list(DictReader(csv.text.splitlines()))
            macro, = [row for row in exported_rows if row["metric_group"] == "pixel_macro"]
            micro, = [row for row in exported_rows if row["metric_group"] == "pixel_micro"]
            self.assertEqual(len([row for row in exported_rows if row["metric_group"] == "pixel"]), count)
            for metric, denominator in (("precision", "global_predicted"), ("recall", "global_truth")):
                available = [row[metric] for row in pixels["per_image"] if row[metric] is not None]
                self.assertEqual(pixels[f"mean_{metric}"], mean(available) if available else None)
                self.assertEqual(int(macro[f"{metric}_image_count"]), len(available))
                self.assertEqual(macro[metric], str(mean(available)) if available else "")
                pooled = pixels["global_intersection"] / pixels[denominator] if pixels[denominator] else None
                self.assertEqual(pixels[f"global_{metric}"], pooled)
                self.assertEqual(micro[metric], str(pooled) if pooled is not None else "")
        self.assertEqual(evaluated["progress"]["completed"], evaluated["progress"]["total"])
        print("APP_EVALUATED", {"run_id": evaluated["run_id"], "exit_code": 0,
                               "progress": evaluated["progress"], "population": evidence["population"],
                               "charts": list(evidence["metrics"]["charts"]["curves"]),
                               "pixels": evidence["pixel_metrics"], "artifacts": evidence["artifacts"]}, flush=True)

        if independent:
            independent_members = []
            for index in range(3):
                name = f"images/independent-{index}.png"
                Image.new("RGB", (96, 96), (75 + index, 25, 30)).save(self.dataset / name)
                self.write_annotation(name, "0 0.5 0.5 0.375 0.375\n")
                self.session.images.append(name)
                self.approve(name)
                independent_members.append(name)
            held_out = self.proposal(independent_members, profile=profile)
            requests = [
                {**evaluation, "checkpoint_role": "last"},
                {**evaluation, "checkpoint_role": "last", "dataset": "independent_test",
                 "snapshot_id": held_out["snapshot_id"]},
            ]
            for index, selection in enumerate(requests):
                request = {**selection, "submission_id": uuid.uuid4().hex}
                response = self.client.post("/api/trainer/evaluations", json=request, headers=headers)
                self.assertEqual(response.status_code, 202, response.text)
                for completed in self.poll(request, headers):
                    if completed["status"] in ("failed", "cancelled", "finished"):
                        self.assertEqual(completed["status"], "finished", completed)
                        break
                compared = reopened.get(result_url.removesuffix("/results") + "/comparison",
                                        params={"project_scope": self.scope, "other_run_id": completed["run_id"]})
                self.assertEqual(compared.status_code, 200, compared.text)
                comparison = compared.json()
                self.assertEqual(comparison["classification"], "incompatible" if index else "strict")
                expected_count = len(independent_members) if index else count
                self.assertEqual(comparison["other"]["metrics"]["images"], expected_count)
                self.assertEqual(comparison["other"]["evaluation"]["checkpoint_sha256"], roles["last"]["sha256"])
                print("APP_COMPARISON", comparison["classification"], comparison["differences"],
                      comparison["other"]["population"], flush=True)

        if check_evaluation_lifecycle:
            self._cancel_evaluation(evaluation, headers, during_publication=False)
            self._cancel_evaluation(evaluation, headers, during_publication=True)
            checkpoint_path = artifacts / "best.pt"
            with checkpoint_path.open("r+b") as checkpoint_stream:
                head = checkpoint_stream.read(1)
                checkpoint_stream.seek(0)
                checkpoint_stream.write(bytes([head[0] ^ 1]))
            response = reopened.get(detail + "/results", params={"project_scope": self.scope})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertNotIn(str(self.workspace), response.text)

    def _cancel_evaluation(self, request, headers, *, during_publication):
        from core.trainer.training_supervisor import TrainingRunSupervisor

        intent = {**request, "submission_id": uuid.uuid4().hex, "checkpoint_role": "last"}
        pause = threading.Event()
        resume = threading.Event()
        publish = TrainingRunSupervisor._publish_retained

        def gated(supervisor, owner, run, admission, result):
            pause.set()
            if not resume.wait(30):
                raise TimeoutError("qualification publication barrier timed out")
            return publish(supervisor, owner, run, admission, result)

        gate = patch.object(TrainingRunSupervisor, "_publish_retained", gated) if during_publication else nullcontext()
        with gate:
            response = self.client.post("/api/trainer/evaluations", json=intent, headers=headers)
            self.assertEqual(response.status_code, 202, response.text)
            cancelled = False
            try:
                for job in self.poll(intent, headers):
                    if job["status"] in ("failed", "cancelled", "finished"):
                        self.assertEqual(job["status"], "cancelled", job)
                        break
                    if not job["run_id"] or cancelled or (during_publication and not pause.is_set()):
                        continue
                    detail = f"/api/trainer/runs/{job['run_id']}"
                    current = self.client.get(detail, params={"project_scope": self.scope}).json()["run"]
                    if current["state"] == "RUNNING":
                        response = self.client.post(detail + "/cancel", json={"project_scope": self.scope,
                                                    "expected_revision": current["revision"]})
                        if response.status_code == 200:
                            cancelled = True
                            resume.set()
            finally:
                resume.set()
        self.assertTrue(cancelled)
        run = TrainingRunStore.open(project=self.project_storage).get(job["run_id"]).to_dict()
        self.assertEqual(run["state"], "CANCELLED")
        self.assertIsNone(run["result"])
        self.assertEqual(self.client.get(detail + "/results", params={"project_scope": self.scope}).status_code, 404)
        self.assertEqual(self.client.get(detail + "/artifacts", params={"project_scope": self.scope}).status_code, 404)
        print("APP_EVALUATION_CANCELLED", {"publication": during_publication,
                                          "exit": run["launch"]["process_exit"]}, flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_research(self):
        self.exercise(research=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_guided_preparation_and_explicit_launch(self):
        self.exercise(guided=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_yolo11n_research_dataset(self):
        self.exercise(research=True, model="yolo11n.pt", images=72)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_extended_cpu_dataset(self):
        self.exercise(model="yolo11n.pt", images=104, extended_epochs=1, train_only=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_extended_cpu_epochs(self):
        settings = {"schema_version": 1, "image_size": 96, "optimizer": "SGD", "learning_rate_ppm": 1000,
                    "horizontal_flip_ppm": 250000}
        self.exercise(model="yolo11n.pt", images=8, extended_epochs=24, train_only=True, research_settings=settings)

    def _exercise_live_observations(self, model):
        from core.trainer.training_live_monitor import _Monitor
        observed = []
        publish = _Monitor.publish

        def capture(monitor, sample, revision=None):
            publish(monitor, sample, revision)
            observed.append(sample.copy())

        with patch.object(_Monitor, "publish", capture):
            self.exercise(model=model, images=8, research=True, train_only=True, local_epochs=2)
        phases = {sample["phase"] for sample in observed}
        self.assertTrue({"initializing", "training", "validation", "saving",
                         "epoch_complete", "finalizing"} <= phases, phases)
        batches = [sample for sample in observed if sample["phase"] == "training"]
        self.assertTrue(all(0 <= sample["batch"] <= sample["batches"] == 3 for sample in batches))
        epochs = [sample for sample in observed if sample["phase"] == "epoch_complete"]
        self.assertEqual([sample["epoch"] for sample in epochs], [1, 2])
        self.assertTrue(all("box_map50" in sample["metrics"] and "box_loss" in sample["metrics"] for sample in epochs))
        if model.endswith("-seg.pt"):
            self.assertTrue(all("seg_loss" in sample["metrics"] and "mask_map50" in sample["metrics"] for sample in epochs))
        print("APP_LIVE_OBSERVATIONS", {"model": model, "phases": sorted(phases),
              "epoch_metrics": [sorted(sample["metrics"]) for sample in epochs]}, flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_local_live_detection_monitor(self):
        self._exercise_live_observations("yolov8n.pt")

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_local_live_segmentation_monitor(self):
        self._exercise_live_observations("yolov8n-seg.pt")

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_local_research_native(self):
        self.exercise(model="yolo11n.pt", images=4, research=True, train_only=True, local_epochs=1)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_per_class_validation(self):
        self._exercise_per_class_validation()

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native Windows CUDA")
    def test_windows_cuda_per_class_validation(self):
        self._exercise_per_class_validation(cuda=True)

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"),
                         "native Windows CUDA")
    def test_windows_cuda_adaptive_host_memory_training(self):
        from core.trainer import training_gpu as gpu, training_launch_windows as native
        from tests.core.trainer.test_local_cuda_training import local_settings

        limits = []
        original = native._job_limits

        def capture(stage):
            result = original(stage)
            if stage is not None:
                limits.append(result.job_memory)
            return result

        # Use the existing disposable application fixture with a larger
        # train/validation population and complete more than four epochs.
        original_proposal = self.proposal
        def proposal(*args, **kwargs):
            body = original_proposal(*args, **kwargs)
            ids = body["split"]["train_member_ids"] + body["split"]["validation_member_ids"]
            self.assertEqual(len(ids), 104)
            body["split"].update(train_member_ids=ids[:84], validation_member_ids=ids[84:])
            return body

        original_poll = self.poll
        with patch.object(native, "_job_limits", side_effect=capture), \
                patch.object(self, "proposal", side_effect=proposal), \
                patch.object(self, "poll", side_effect=lambda body, headers, attempts=300:
                             original_poll(body, headers, attempts=max(attempts, 800))):
            _, run, _, _ = self.exercise(model="yolo11n.pt", images=104, research=True, train_only=True,
                                         local_epochs=5, cuda=True, local_batch=4,
                                         research_settings=local_settings(True))
        self.assertEqual(run["result"]["completed_epochs"], 5)
        self.assertEqual(len(run["plan"]["split_plan"]["validation_member_ids"]), 20)
        self.assertEqual(len(limits), 1)
        self.assertGreaterEqual(limits[0], gpu.HOST_MEMORY)
        print("ADAPTIVE_NATIVE_JOB_LIMIT_BYTES", limits[0], flush=True)

    def _exercise_per_class_validation(self, *, cuda=False):
        from tests.core.trainer.test_local_cuda_training import local_settings
        body, run, store, _ = self.exercise(model="yolov8n.pt" if cuda else "yolo11n.pt",
            images=12 if cuda else 8, research=True, train_only=True,
            local_epochs=4 if cuda else 2, class_fixture=True, cuda=cuda, local_batch=4 if cuda else None,
            research_settings=local_settings(False) if cuda else None)
        self.wait_for_job()
        url = f"/api/trainer/runs/{run['run_id']}/results"
        params = {"project_scope": self.scope}
        before = self.client.get(url, params=params)
        self.assertEqual(before.status_code, 200, before.text)
        record, _ = receipts.get(store, body["submission_id"])
        request = {"project_scope": self.scope, "expected_revision": 0, "entries": [
            {"kind": "submission", "id": record["submission_id"], "revision": record["revision"],
             "run_id": run["run_id"], "run_revision": run["revision"]}]}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        preview = self.client.post("/api/trainer/artifact-cleanup/preview", json=request, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertGreater(preview.json()["reclaimable_bytes"], 0)
        cleaned = self.client.post("/api/trainer/artifact-cleanup/confirm",
            json={**request, "preview_token": preview.json()["preview_token"]}, headers=headers)
        self.assertEqual(cleaned.status_code, 200, cleaned.text)
        after = self.client.get(url, params=params)
        self.assertEqual(after.status_code, 200, after.text)
        self.assertEqual(after.json()["artifact_cleanup_state"], "cleared")
        self.assertEqual(after.json()["class_validation"], before.json()["class_validation"])
        self.assertEqual(after.json()["checkpoints"], before.json()["checkpoints"])

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_supervisor_crash_recovery(self):
        self._exercise_supervisor_crash_recovery()

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native Windows CUDA")
    def test_windows_cuda_supervisor_crash_recovery(self):
        self._exercise_supervisor_crash_recovery(cuda=True)

    @unittest.skipUnless(sys.platform == "linux" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native WSL CUDA")
    def test_linux_cuda_supervisor_crash_recovery(self):
        self._exercise_supervisor_crash_recovery(cuda=True)

    def _exercise_supervisor_crash_recovery(self, *, cuda=False):
        from core.trainer.training_continuation import capture_source
        from core.trainer.training_interruption import eligible, filename, latest, recovery_id
        from core.trainer.training_process import ClaimedIdentity, verify_live_identity
        from core.trainer.training_recovery_watch import RECEIPT, verify_receipt, observe

        model = "yolov8n.pt" if cuda else "yolo11n.pt"
        asset = (Path(os.environ["CTL_QUALIFICATION_WEIGHTS"]) / model).read_bytes()
        pin = training_submissions.CHECKPOINTS[model]
        self.assertEqual((len(asset), hashlib.sha256(asset).hexdigest()), (pin.byte_count, pin.sha256))
        (self.weights / ("a"*32 + ".pt")).write_bytes(asset)
        members = []
        for index in range(12 if cuda else 4):
            name = f"images/crash-{index}.png"
            image = Image.new("RGB", (96, 96), (20+index, 25, 30))
            ImageDraw.Draw(image).rectangle((28, 28, 65, 67), fill=(230, 231, 232))
            image.save(self.dataset / name)
            self.write_annotation(name, "0 0.5 0.5 0.375 0.375\n")
            self.session.images.append(name)
            self.approve(name)
            members.append(name)
        body = self.proposal(members, epochs=3, research=True,
                             device=os.environ["CTL_QUALIFICATION_CUDA_UUID"] if cuda else "cpu")
        body.update(model=model, workload="local_research")
        if cuda:
            from tests.core.trainer.test_local_cuda_training import local_settings
            body.update(batch_size=4, research_settings=local_settings(True))
        proposal = self.workspace / "crash-proposal.json"
        proposal.write_bytes(domain._canonical(body))
        handoff = self.workspace / "crash-ready.json"
        scratch = self.workspace / "isolated-crash-scratch"
        scratch.mkdir()
        child_code = """
import json, os, sys, threading, time
from pathlib import Path
from unittest.mock import patch
from core.storage import ApplicationStorage
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.services import training_submissions as service
from gui.web.backend.schemas import TrainerStartRequest
app, scope, weights, proposal, handoff = sys.argv[1:]
project = ApplicationStorage.open(root_override=Path(app)).open_project(scope)
body = TrainerStartRequest.model_validate_json(Path(proposal).read_bytes())
barrier = threading.Event()
parked = threading.Event()
original = TrainingRunStore._commit_recovery_checkpoint
def committed(store, run_id, **kwargs):
    result = original(store, run_id, **kwargs)
    if not barrier.is_set():
        Path(handoff).write_text(json.dumps({"run_id": run_id, "pid": os.getpid()})+"\\n", encoding="ascii")
        barrier.set()
        parked.wait(150)
    return result
with patch.object(service, "managed_weights_root", return_value=Path(weights)), patch.object(
        TrainingRunStore, "_commit_recovery_checkpoint", committed):
    from core.trainer.training_supervisor import TrainingRunSupervisor
    import traceback
    abort = TrainingRunSupervisor._abort
    def report_abort(supervisor, owner, error):
        traceback.print_exception(error)
        return abort(supervisor, owner, error)
    prepare = service.TrainingSubmissions._prepare
    def report_prepare(jobs, project, job, record):
        try:
            return prepare(jobs, project, job, record)
        except BaseException:
            traceback.print_exc()
            raise
    jobs = service.TrainingSubmissions()
    with patch.object(TrainingRunSupervisor, "_abort", report_abort), patch.object(
            service.TrainingSubmissions, "_prepare", report_prepare):
        print("SUBMIT", jobs.submit(project, body), flush=True)
        deadline = time.monotonic() + 100
        while not barrier.wait(.5):
            status = jobs.get(project, body.submission_id)
            if status["status"] in ("failed", "cancelled", "finished", "requires_intervention") or time.monotonic() >= deadline:
                print("BARRIER_FAILED", status, flush=True)
                jobs.close()
                sys.exit(3)
    if sys.stdin.buffer.read(1) == b"X":
        os._exit(91)
    parked.set()
    jobs.close()
"""
        root = Path(__file__).resolve().parents[3]
        log = self.workspace / "crash-controller.log"
        observer = None
        store = None
        with log.open("wb") as output:
            controller = subprocess.Popen([sys.executable, "-B", "-c", child_code,
                    str(self.workspace/"app"), self.scope, str(self.weights), str(proposal), str(handoff)],
                cwd=root, stdin=subprocess.PIPE, stdout=output, stderr=output,
                env={**os.environ, "TMP": str(scratch), "TEMP": str(scratch),
                     "TMPDIR": str(scratch), "YOLO_CONFIG_DIR": str(scratch/"yolo-config")})
            try:
                deadline = time.monotonic() + 120
                while not handoff.exists() or not handoff.read_bytes().endswith(b"\n"):
                    self.assertIsNone(controller.poll(), log.read_text(errors="replace"))
                    self.assertLess(time.monotonic(), deadline, log.read_text(errors="replace"))
                    time.sleep(.1)
                run_id = json.loads(handoff.read_bytes())["run_id"]
                store = TrainingRunStore.open(project=self.project_storage, writable=True)
                record = store.get(run_id)
                wire = record.to_dict()
                self.assertEqual(record.state, "RUNNING")
                self.assertIsNotNone(latest(wire))
                self.assertFalse(eligible(wire))
                watch = wire["launch"]["recovery_watch"]
                self.assertEqual(watch["method"], "windows_job" if sys.platform == "win32" else "linux_cgroup")
                self.assertEqual(watch["controller_identity"]["pid"], json.loads(handoff.read_bytes())["pid"])
                receipt = store._root / "data" / run_id / RECEIPT if sys.platform == "win32" else None
                if receipt is not None:
                    self.assertEqual(receipt.read_bytes(), b"")
                else:
                    self.assertFalse(observe(store, record))
                observer = verify_live_identity(ClaimedIdentity.from_dict(wire["launch"]["worker_identity"]))
                self.assertTrue(observer.still_alive())
                detail = f"/api/trainer/runs/{run_id}"
                payload = {"project_scope": self.scope, "expected_revision": record.revision}
                busy = self.client.post(detail + "/reconcile", json=payload)
                self.assertEqual(busy.status_code, 200, busy.text)
                self.assertEqual(busy.json()["status"], "busy")
                self.assertEqual(store.get(run_id), record)
                controller.stdin.write(b"X")
                controller.stdin.flush()
                controller.stdin.close()
                self.assertEqual(controller.wait(timeout=15), 91, log.read_text(errors="replace"))
                deadline = time.monotonic() + 20
                while not observe(store, record) or observer.still_alive():
                    self.assertLess(time.monotonic(), deadline, "native witness did not establish cessation")
                    time.sleep(.1)
                self.assertEqual(store.get(run_id), record)
                # An altered witness must not change the registry or grant recovery.
                if receipt is not None:
                    original_receipt = receipt.read_bytes()
                    self.assertTrue(verify_receipt(wire, original_receipt))
                    try:
                        receipt.write_bytes(b"unverified")
                        bad = self.client.post(detail+"/reconcile", json=payload)
                        self.assertEqual(bad.status_code, 200, bad.text)
                        self.assertTrue(bad.json()["requires_intervention"])
                        self.assertEqual(store.get(run_id), record)
                    finally:
                        receipt.write_bytes(original_receipt)
                result = self.client.post(detail + "/reconcile", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["status"], "cessation_observed")
                self.assertFalse(result.json()["requires_intervention"])
                source = store.get(run_id).to_dict()
                self.assertEqual(source["state"], "INTERRUPTED")
                self.assertEqual(source["error"], {"code":"worker_lost"})
                self.assertIsNone(source["launch"]["process_exit"])
                self.assertIsNone(source["result"])
                self.assertTrue(eligible(source))
                self.assertEqual(source["progress"], wire["progress"])
                self.assertEqual(latest(source), latest(wire))
                self.assertEqual(source["revision"], record.revision+1)
                projected = self.jobs.get(self.project_storage, body["submission_id"])
                self.assertEqual(projected["status"], "interrupted")
                self.assertEqual(projected["error"], "worker_lost")
                stale = self.client.post(detail + "/reconcile", json=payload)
                self.assertEqual(stale.status_code, 409, stale.text)
                repeat = self.client.post(detail + "/reconcile", json={**payload, "expected_revision": source["revision"]})
                self.assertEqual(repeat.status_code, 200, repeat.text)
                self.assertEqual(repeat.json()["status"], "terminal")
                self.assertEqual(store.get(run_id).to_dict(), source)
                public = self.client.get(detail, params={"project_scope": self.scope})
                self.assertEqual(public.status_code, 200, public.text)
                self.assertTrue(public.json()["run"]["recovery_checkpoint"]["cessation_recorded"])
                self.assertIsNone(public.json()["run"]["process_exit"])
                self.assertEqual(self.client.get(detail+"/results", params={"project_scope": self.scope}).status_code, 404)
                events = self.client.get(detail+"/events", params={"project_scope": self.scope})
                self.assertEqual(events.status_code, 200, events.text)
                self.assertEqual(events.json()["items"][-1]["kind"], "recovery_cessation_observed")
                self.assertEqual(events.json()["items"][-1]["payload"], {})
                identifier = recovery_id(source)
                fact = latest(source)
                descriptor, _, original = capture_source(self.project_storage, run_id,
                    recovery_sha256=identifier, contents=True)
                self.assertEqual(descriptor["source_epoch"], fact["phase_epoch"])
                self.assertLess(fact["phase_epoch"], body["epochs"])
                path = store._root / "work" / run_id / "cache" / filename(fact)
                self.assertEqual(path.read_bytes(), original)
            finally:
                if controller.poll() is None:
                    # Closing stdin without X releases the fixture barrier gracefully.
                    if not controller.stdin.closed:
                        controller.stdin.close()
                    try:
                        controller.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        controller.kill()
                        controller.wait(timeout=10)
                if observer is not None:
                    observer.close()
                if not controller.stdin.closed:
                    controller.stdin.close()
        print("CRASH_SOURCE_VERIFIED", {"state":source["state"], "checkpoint":fact["phase_epoch"],
              "process_exit":source["launch"]["process_exit"]}, flush=True)
        continuation = {key:value for key,value in body.items() if key!="checkpoint_reference"}
        remaining = body["epochs"] - fact["phase_epoch"]
        continuation.update(submission_id=uuid.uuid4().hex, epochs=remaining,
            resume_source={"source_run_id":run_id, "source_recovery_sha256":identifier})
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        options = self.client.get(detail + "/resume-options", params={"project_scope":self.scope}, headers=headers)
        self.assertEqual(options.status_code, 200, options.text)
        self.assertEqual(options.json()["source"], descriptor)
        self.assertEqual(options.json()["max_additional_epochs"], remaining)
        self.assertEqual(options.json()["expansions"], [])
        response = self.client.post("/api/trainer/submissions", json=continuation, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for job in self.poll(continuation, headers):
            if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertEqual(job["status"], "finished", job)
                break
        self.wait_for_job()
        successor = store.get(job["run_id"]).to_dict()
        self.assertEqual(successor["state"], "SUCCEEDED")
        self.assertEqual(successor["plan"]["initialization"], descriptor)
        self.assertEqual(store.get(run_id).to_dict(), source)
        self.assertEqual(path.read_bytes(), original)
        final = self.client.get("/api/trainer/runs/"+successor["run_id"]+"/results",
            params={"project_scope":self.scope})
        self.assertEqual(final.status_code, 200, final.text)
        scientific = final.json()
        self.assertEqual(scientific["resume_state"]["epoch"], 3)
        self.assertEqual(scientific["completed_epochs"], remaining)
        lineage = self.client.get("/api/trainer/runs/"+successor["run_id"]+"/lineage",
                                  params={"project_scope":self.scope}, headers=headers)
        self.assertEqual(lineage.status_code, 200, lineage.text)
        phases = lineage.json()["phases"]
        self.assertEqual([(p["state"],p["from_epoch"],p["to_epoch"]) for p in phases],
                         [("INTERRUPTED",1,fact["phase_epoch"]),("SUCCEEDED",fact["phase_epoch"]+1,body["epochs"])])
        self.assertIsNone(phases[0]["output_sha256"])
        self.assertGreater(scientific["continuation"]["optimizer_entries_restored"], 0)
        print("CRASH_RECOVERY_VERIFIED", scientific["continuation"], flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_interrupted_epoch_recovery(self):
        from core.trainer.training_continuation import capture_source
        from core.trainer.training_interruption import filename, latest, recovery_id

        from core.trainer import training_supervisor
        diagnostic = training_supervisor._intervention_diagnostic

        def describe(stage, error, original):
            cause = error
            while cause is not None:
                print("RECOVERY_INTERVENTION", stage, type(cause).__name__,
                      getattr(cause, "code", None), getattr(cause, "winerror", None),
                      getattr(cause, "__notes__", None),
                      Path(cause.filename).name if getattr(cause, "filename", None) else None,
                      [(Path(frame.filename).name, frame.lineno, frame.name)
                       for frame in traceback.extract_tb(cause.__traceback__)], flush=True)
                cause = cause.__cause__
            diagnostic(stage, error, original)

        with patch.object(training_supervisor, "_intervention_diagnostic", describe):
            body, source, store, children = self.exercise(model="yolo11n.pt", images=4, research=True,
                local_epochs=8, cancel=True, cancel_after_checkpoint=True)
        self.assertEqual(source["state"], "CANCELLED")
        self.assertIsNone(source["result"])
        self.assertIsNotNone(source["launch"]["process_exit"])
        self.assertTrue(children[0].closed)
        fact = latest(source)
        self.assertIsNotNone(fact)
        identifier = recovery_id(source)
        descriptor, _, original = capture_source(self.project_storage, source["run_id"],
                                                  recovery_sha256=identifier, contents=True)
        self.assertEqual(descriptor["source_epoch"], fact["phase_epoch"])
        self.assertEqual(descriptor["source_target_epoch"], 8)
        self.assertGreater(8 - fact["phase_epoch"], 0)
        cache = store._root / "work" / source["run_id"] / "cache"
        path = cache / filename(fact)
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(domain.TrainingRunError):
            capture_source(self.project_storage, source["run_id"], recovery_sha256="0"*64)
        # Tamper only the disposable fixture; bytes must match the durable fact.
        try:
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaises(domain.TrainingRunError):
                capture_source(self.project_storage, source["run_id"], recovery_sha256=identifier)
        finally:
            path.write_bytes(original)
        self.jobs.close()
        self.jobs = training_submissions.TrainingSubmissions()
        self.addCleanup(self.jobs.close)
        self.client = self.client_for(self.jobs)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        detail = "/api/trainer/runs/" + source["run_id"]
        before = self.client.get(detail, params={"project_scope": self.scope}).json()["run"]
        self.assertTrue(before["recovery_checkpoint"]["cessation_recorded"])
        self.assertEqual(before["recovery_checkpoint"]["source_recovery_sha256"], identifier)
        self.assertEqual(self.client.get(detail + "/results", params={"project_scope": self.scope}).status_code, 404)
        continuation = {key: value for key, value in body.items() if key != "checkpoint_reference"}
        continuation.update(submission_id=uuid.uuid4().hex, epochs=8-fact["phase_epoch"],
                            resume_source={"source_run_id": source["run_id"], "source_recovery_sha256": identifier})
        response = self.client.post("/api/trainer/submissions", json=continuation, headers=headers)
        self.assertEqual(response.status_code, 202, response.text)
        for job in self.poll(continuation, headers):
            if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertEqual(job["status"], "finished", job)
                break
        self.wait_for_job()
        self.assertEqual(len(children), 2)
        successor = store.get(job["run_id"]).to_dict()
        self.assertEqual(successor["plan"]["initialization"], descriptor)
        self.assertEqual(successor["state"], "SUCCEEDED")
        self.assertNotEqual(successor["run_id"], source["run_id"])
        self.assertEqual(store.get(source["run_id"]).to_dict(), source)
        self.assertEqual(path.read_bytes(), original)
        result = self.client.get("/api/trainer/runs/" + successor["run_id"] + "/results",
                                 params={"project_scope": self.scope})
        self.assertEqual(result.status_code, 200, result.text)
        scientific = result.json()
        self.assertEqual(scientific["resume_state"]["epoch"], 8)
        self.assertEqual(scientific["completed_epochs"], continuation["epochs"])
        evidence = scientific["continuation"]
        self.assertEqual(evidence["source_epoch"], fact["phase_epoch"])
        self.assertGreater(evidence["optimizer_entries_restored"], 0)
        self.assertEqual(evidence["target_epoch"], 8)
        destination = store._root / "work" / successor["run_id"] / "artifacts" / "resume.pt"
        probe = """import sys, torch
a,b = (torch.load(p,map_location='cpu',weights_only=False) for p in sys.argv[1:])
assert a['epoch'] < b['epoch'] == 7
assert a['train_args']['epochs'] == b['train_args']['epochs'] == 8
assert b['updates'] > a['updates'] > 0
assert a['optimizer']['state'].keys() == b['optimizer']['state'].keys()
assert all(float(b['optimizer']['state'][k]['step']) > float(v['step'])
           for k,v in a['optimizer']['state'].items())
print('INTERRUPTED_OPTIMIZER_STATE_ADVANCED')
"""
        check = subprocess.run([sys.executable, "-B", "-c", probe, str(path), str(destination)],
            cwd=self.workspace, capture_output=True, text=True, timeout=60,
            env={**os.environ, "YOLO_CONFIG_DIR": str(self.workspace / "recovery-verify-settings"),
                 "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"})
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("INTERRUPTED_OPTIMIZER_STATE_ADVANCED", check.stdout)
        print("INTERRUPTION_VERIFIED", {"source_epoch": fact["phase_epoch"],
            "remaining": continuation["epochs"], "target": 8, "evidence": evidence}, flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_expanded_population_continuation(self):
        self._exercise_expanded_population_continuation()

    @unittest.skipUnless(sys.platform == "linux" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native WSL CUDA")
    def test_linux_cuda_expanded_population_continuation(self):
        self._exercise_expanded_population_continuation(cuda=True)

    def _exercise_expanded_population_continuation(self, *, cuda=False):
        from core.trainer import partition_store, partition_planning
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        from core.trainer.training_continuation import capture_source
        from core.trainer.training_verified_output import open_verified_output
        from core.trainer.training_supervisor import TrainingRunSupervisor

        model = "yolov8n.pt" if cuda else "yolo11n.pt"
        raw = (Path(os.environ["CTL_QUALIFICATION_WEIGHTS"]) / model).read_bytes()
        pin = training_submissions.CHECKPOINTS[model]
        self.assertEqual((len(raw), hashlib.sha256(raw).hexdigest()), (pin.byte_count, pin.sha256))
        (self.weights / ("a"*32 + ".pt")).write_bytes(raw)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        names = []
        roles = {}
        def add(names_and_roles):
            for name, role in names_and_roles:
                relative = f"images/{name}.png"
                index = len(names)
                image = Image.new("RGB", (96, 96), (20+(index*17)%220, 25+index*3, 30))
                x = 10 + (index%9)*5
                ImageDraw.Draw(image).rectangle((x, 28, x+31, 65), fill=(230, 231, 232))
                image.save(self.dataset / relative)
                self.write_annotation(relative, f"0 {(x+15.5)/96:.8f} 0.484375 0.32291667 0.38541667\n")
                self.session.images.append(relative)
                self.approve(relative)
                roles[relative] = role
                names.append(relative)
        def frozen_request():
            body = self.proposal(names, epochs=2, research=True,
                                 device=os.environ["CTL_QUALIFICATION_CUDA_UUID"] if cuda else "cpu")
            if cuda:
                from tests.core.trainer.test_local_cuda_training import local_settings
                body.update(research_settings=local_settings(True), batch_size=4)
            parent = load_materialized_snapshot(self.storage, body["snapshot_id"])
            settings = partition_planning.DEFAULT_SETTINGS
            rows = partition_store.extract_records(parent, settings)
            manual = {row["id"]: roles[row["path"]] for row in rows}
            review = {"manual_roles": manual, "manual_groups": {}, "merges": [], "dismissed": []}
            proposal = partition_planning.assign(rows, settings, manual_roles=manual)
            frozen = partition_store.freeze(self.project_storage, parent.manifest.snapshot_id, rows, proposal,
                settings, review_confirmed=True, review=review)
            body.update(model=model, workload="local_research", snapshot_id=frozen["training_snapshot_id"],
                split={"kind": "explicit", "policy_version": 1,
                       "train_member_ids": sorted(key for key, role in manual.items() if role == "train"),
                       "validation_member_ids": sorted(key for key, role in manual.items() if role == "validation")})
            return body, frozen
        original_abort = TrainingRunSupervisor._abort
        def report_abort(supervisor, owner, error):
            print("EXPANSION_ABORT", getattr(error, "code", None),
                  [(Path(frame.filename).name, frame.lineno, frame.name)
                   for frame in traceback.extract_tb(error.__traceback__)], flush=True)
            result = original_abort(supervisor, owner, error)
            if owner.child is not None:
                diagnostic = getattr(owner.child._native, "diagnostic", b"")
                print("EXPANSION_NATIVE", bytes(diagnostic).decode(errors="replace")[-5000:], flush=True)
            return result
        self.enterContext(patch.object(TrainingRunSupervisor, "_abort", report_abort))
        def await_capacity(body):
            # Let the previous native process release memory before a second
            # run. Production admission is still executed without any patch.
            from core.trainer.training_capacity import local_resource_preflight
            snapshot = load_materialized_snapshot(self.storage, body["snapshot_id"])
            deadline = time.monotonic() + 30
            while True:
                try:
                    local_resource_preflight(self.storage,
                        data_bytes=sum(item.byte_size for item in snapshot.manifest.files),
                        model=model, batch=body["batch_size"], image_size=320 if cuda else 160,
                        accelerated=cuda, retain_resume=True)
                    return
                except domain.TrainingRunError as error:
                    if error.code != "local_insufficient_memory" or time.monotonic() >= deadline:
                        raise
                    time.sleep(1)
        def submit(body):
            await_capacity(body)
            response = self.client.post("/api/trainer/submissions", json=body, headers=headers)
            self.assertEqual(response.status_code, 202, response.text)
        def finish(body):
            for job in self.poll(body, headers):
                if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                    self.assertEqual(job["status"], "finished", job)
                    break
            self.wait_for_job()
            return TrainingRunStore.open(project=self.project_storage).get(job["run_id"]).to_dict()

        add([("alpha","train"), ("bravo","train"), ("charlie","validation"),
             ("delta","validation"), ("echo","test")])
        if cuda:
            add([(f"initial-{i}", "train") for i in range(8)])
        old_train_count = 10 if cuda else 2
        body, old_partition = frozen_request()
        submit(body)
        source = finish(body)
        source_hash = source["result"]["output_sha256"]
        descriptor, _, original = capture_source(self.project_storage, source["run_id"], source_hash, contents=True)
        self.assertEqual(descriptor["source_epoch"], 2)
        print("EXPANSION_SOURCE_VERIFIED", source["state"], source["plan"]["snapshot_id"], flush=True)
        add([("foxtrot","train"), ("golf","train")])
        continuation, new_partition = frozen_request()
        options_url = "/api/trainer/runs/" + source["run_id"] + "/resume-options"
        options_reply = self.client.get(options_url, params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(options_reply.status_code, 200, options_reply.text)
        options = options_reply.json()
        self.assertEqual(options["source"], descriptor)
        self.assertEqual(options["max_additional_epochs"], 498)
        self.assertIn({"source_partition_id": old_partition["partition_id"], "target_partition_id": new_partition["partition_id"],
                       "snapshot_id": continuation["snapshot_id"], "split": continuation["split"],
                       "added_train_count": 2, "test_count": 1}, options["expansions"])
        continuation.pop("checkpoint_reference")
        selection = {"source_run_id": source["run_id"], "source_output_sha256": source_hash}
        continuation.update(resume_source=selection, prepare_only=True)
        from gui.web.backend.services.training_submissions import _plan_and_request, SubmissionError
        # Dataset change must be explicit: no implicit reuse or weights-only fallback.
        with self.assertRaises(SubmissionError):
            _plan_and_request(self.project_storage, TrainerStartRequest.model_validate(continuation))
        selection.update(source_partition_id=old_partition["partition_id"], target_partition_id=new_partition["partition_id"])
        submit(continuation)
        self.wait_for_job()
        url = "/api/trainer/submissions/" + continuation["submission_id"]
        response = self.client.get(url, params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        ready = response.json()
        self.assertEqual(ready["status"], "preparation_ready", ready)
        self.assertIsNone(ready["run_id"])
        self.assertNotEqual(ready["preparation"]["publication_id"], descriptor["publication_id"])
        print("EXPANSION_PREPARATION_READY", ready["preparation"], flush=True)
        await_capacity(continuation)
        response = self.client.post(url+"/launch-prepared", headers=headers,
                        json={"project_scope":self.scope,"expected_revision":ready["revision"]})
        self.assertEqual(response.status_code, 202, response.text)
        successor = finish(continuation)
        self.assertEqual(successor["state"], "SUCCEEDED")
        self.assertNotEqual(successor["run_id"], source["run_id"])
        self.assertEqual(successor["submission"]["publication_id"], ready["preparation"]["publication_id"])
        self.assertNotEqual(successor["submission"]["publication_id"], source["submission"]["publication_id"])
        self.assertNotEqual(successor["submission_admission"]["manifest_sha256"], descriptor["manifest_sha256"])
        plan = successor["plan"]
        self.assertEqual(plan["snapshot_id"], new_partition["training_snapshot_id"])
        self.assertEqual(plan["split_plan"]["validation_member_ids"], source["plan"]["split_plan"]["validation_member_ids"])
        self.assertTrue(set(source["plan"]["split_plan"]["train_member_ids"]) < set(plan["split_plan"]["train_member_ids"]))
        expansion = plan["initialization"]["dataset_expansion"]
        self.assertEqual((expansion["added_train_count"], expansion["validation_count"], expansion["test_count"]), (2,2,1))
        self.assertEqual(expansion["source_test_snapshot_id"], old_partition["test_snapshot_id"])
        self.assertEqual(expansion["target_test_snapshot_id"], new_partition["test_snapshot_id"])
        self.assertEqual({key:value for key,value in plan["initialization"].items() if key!="dataset_expansion"}, descriptor)
        store = TrainingRunStore.open(project=self.project_storage)
        self.assertEqual(store.get(source["run_id"]).to_dict(), source)
        with open_verified_output(store, source) as verified:
            self.assertEqual(verified.read("artifacts", "resume.pt", limit=len(original)), original)
        response = self.client.get("/api/trainer/runs/" + successor["run_id"] + "/results",
                                   params={"project_scope": self.scope})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        lineage = self.client.get("/api/trainer/runs/" + successor["run_id"] + "/lineage",
                                  params={"project_scope": self.scope}, headers=headers)
        self.assertEqual(lineage.status_code, 200, lineage.text)
        phases = lineage.json()["phases"]
        self.assertEqual([(p["run_id"], p["mode"], p["from_epoch"], p["to_epoch"], p["train_count"]) for p in phases],
                         [(source["run_id"], "initial", 1, 2, old_train_count),
                          (successor["run_id"], "expanded", 3, 4, old_train_count + 2)])
        self.assertEqual(result["provenance"]["initialization"], plan["initialization"])
        self.assertEqual(result["resume_state"]["epoch"], 4)
        self.assertEqual([row["epoch"] for row in result["epochs"]], [1,2])
        self.assertIsNotNone(result["checkpoints"]["best"])
        self.assertIn(result["checkpoints"]["best"]["epoch"], (1,2))
        evidence = result["continuation"]
        self.assertEqual(evidence["dataset_policy"], "expanded_train_frozen_holdout")
        self.assertEqual(evidence["best_fitness_policy"], "reset_for_expanded_phase")
        self.assertGreater(evidence["optimizer_entries_restored"], 0)
        self.assertGreater(evidence["ema_updates_restored"], 0)
        self.assertTrue(evidence["scaler_restored"])
        # Inspect only the two checkpoints produced by this disposable fixture.
        paths = [store._root / "work" / run["run_id"] / "artifacts" / "resume.pt" for run in (source, successor)]
        probe = """import sys, torch
a,b = (torch.load(path,map_location='cpu',weights_only=False) for path in sys.argv[1:])
assert (a['epoch'], b['epoch']) == (1,3)
assert b['updates'] > a['updates'] > 0
assert a['optimizer']['state'].keys() == b['optimizer']['state'].keys()
assert all(float(b['optimizer']['state'][k]['step']) > float(v['step'])
           for k,v in a['optimizer']['state'].items())
assert b['train_args']['epochs'] == 4
print('EXPANSION_OPTIMIZER_STEPS_ADVANCED')
"""
        check = subprocess.run([sys.executable, "-B", "-c", probe, *map(str, paths)],
            cwd=self.workspace, capture_output=True, text=True, timeout=60,
            env={**os.environ, "YOLO_CONFIG_DIR": str(self.workspace/"expansion-check-settings"),
                 "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"})
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("EXPANSION_OPTIMIZER_STEPS_ADVANCED", check.stdout)
        print("EXPANSION_VERIFIED", {"old_train":old_train_count, "new_train":old_train_count + 2, "validation":2, "test":1,
            "epoch": result["resume_state"]["epoch"], "evidence":evidence}, flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_stateful_continuation_of_completed_run(self):
        self._exercise_stateful_continuation()

    @unittest.skipUnless(sys.platform == "win32" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native Windows CUDA")
    def test_windows_cuda_amp_stateful_continuation(self):
        self._exercise_stateful_continuation(cuda=True)

    @unittest.skipUnless(sys.platform == "linux" and os.environ.get("CTL_QUALIFICATION_CUDA_UUID"), "native WSL CUDA")
    def test_linux_cuda_amp_stateful_continuation(self):
        self._exercise_stateful_continuation(cuda=True)

    def _exercise_stateful_continuation(self, *, cuda=False):
        from tests.core.trainer.test_local_cuda_training import local_settings
        from core.trainer.training_continuation import capture_source
        from core.trainer.training_verified_output import open_verified_output
        from core.trainer.training_supervisor import TrainingRunSupervisor
        if sys.platform == "win32":
            from core.trainer import training_launch_windows as native
        else:
            from core.trainer import training_launch_linux as native

        body, source, store, _ = self.exercise(model="yolov8n.pt" if cuda else "yolo11n.pt",
                                               images=12 if cuda else 4, research=True,
                                               train_only=True, local_epochs=2, cuda=cuda,
                                               local_batch=4 if cuda else None,
                                               research_settings=local_settings(True) if cuda else None)
        self.wait_for_job()
        source_output = source["result"]["output_sha256"]
        descriptor, _, original = capture_source(self.project_storage, source["run_id"], source_output, contents=True)
        self.assertEqual(descriptor["source_epoch"], 2)
        with self.assertRaises(domain.TrainingRunError):
            capture_source(self.project_storage, source["run_id"], "0" * 64)
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        continuation = {key: value for key, value in body.items() if key != "checkpoint_reference"}
        continuation.update(submission_id=uuid.uuid4().hex, epochs=2, resume_source={
            "source_run_id": source["run_id"], "source_output_sha256": source_output})
        # The same snapshot is not sufficient if settings or split have changed.
        from gui.web.backend.services.training_submissions import _plan_and_request, SubmissionError
        with self.assertRaises(SubmissionError):
            _plan_and_request(self.project_storage, TrainerStartRequest.model_validate(
                {**continuation, "training_seed": body["training_seed"] + 1}))
        children = []
        native_create = native._Child
        abort = TrainingRunSupervisor._abort
        def child(*args, **kwargs):
            value = native_create(*args, **kwargs)
            children.append(value)
            return value
        def capture_abort(supervisor, owner, error):
            print("CONTINUATION_ABORT", getattr(error, "code", None),
                  [(Path(frame.filename).name, frame.lineno, frame.name)
                   for frame in traceback.extract_tb(error.__traceback__)], flush=True)
            result = abort(supervisor, owner, error)
            for item in children:
                print("CONTINUATION_NATIVE", item.diagnostic.decode(errors="replace")[-5000:], flush=True)
            return result
        with patch.object(native, "_Child", side_effect=child), patch.object(TrainingRunSupervisor, "_abort", capture_abort):
            response = self.client.post("/api/trainer/submissions", json=continuation, headers=headers)
            self.assertEqual(response.status_code, 202, response.text)
            for job in self.poll(continuation, headers):
                if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                    self.assertEqual(job["status"], "finished", job)
                    break
            self.wait_for_job()
        self.assertEqual(len(children), 1)
        child_run = store.get(job["run_id"]).to_dict()
        self.assertNotEqual(child_run["run_id"], source["run_id"])
        self.assertEqual(child_run["plan"]["initialization"], descriptor)
        self.assertEqual(child_run["plan"]["snapshot_id"], source["plan"]["snapshot_id"])
        self.assertEqual(child_run["plan"]["split_plan"], source["plan"]["split_plan"])
        self.assertEqual(child_run["result"]["completed_epochs"], 2)
        self.assertEqual(store.get(source["run_id"]).to_dict(), source)
        result = self.client.get("/api/trainer/runs/" + child_run["run_id"] + "/results",
                                 params={"project_scope": self.scope})
        self.assertEqual(result.status_code, 200, result.text)
        scientific = result.json()
        self.assertEqual(scientific["resume_state"]["epoch"], 4)
        self.assertEqual([row["epoch"] for row in scientific["epochs"]], [1, 2])
        evidence = scientific["continuation"]
        self.assertEqual((evidence["source_epoch"], evidence["target_epoch"]), (2, 4))
        self.assertGreater(evidence["optimizer_entries_restored"], 0)
        self.assertGreater(evidence["ema_updates_restored"], 0)
        self.assertTrue(evidence["scaler_restored"])
        successor, _, _ = capture_source(self.project_storage, child_run["run_id"],
                                        child_run["result"]["output_sha256"])
        self.assertEqual(successor["source_epoch"], 4)
        with open_verified_output(store, source) as verified:
            self.assertEqual(verified.read("artifacts", "resume.pt", limit=len(original)), original)
        paths = [store._root / "work" / run["run_id"] / "artifacts" / "resume.pt"
                 for run in (source, child_run)]
        probe = """import sys, torch
a,b = (torch.load(path, map_location='cpu', weights_only=False) for path in sys.argv[1:])
assert (a['epoch'], b['epoch']) == (1, 3)
assert b['updates'] > a['updates'] > 0
assert a['optimizer']['state'].keys() == b['optimizer']['state'].keys()
assert all(float(b['optimizer']['state'][k]['step']) > float(v['step'])
           for k,v in a['optimizer']['state'].items())
assert b['train_args']['epochs'] == 4
assert bool(a['scaler']) == bool(b['scaler']) == bool(a['train_args']['amp'])
assert any(not torch.equal(x,y) for x,y in zip(a['ema'].parameters(),b['ema'].parameters(),strict=True))
print('CONTINUATION_OPTIMIZER_STEPS_ADVANCED')
"""
        verify_settings = self.workspace / "verify-settings"
        verify_cache = self.workspace / "verify-cache"
        verify_temp = self.workspace / "verify-temp"
        check = subprocess.run([sys.executable, "-B", "-c", probe, *map(str, paths)], cwd=self.workspace,
            capture_output=True, text=True, timeout=60,
            env={**os.environ, "YOLO_CONFIG_DIR": str(verify_settings), "YOLO_OFFLINE": "true",
                 "XDG_CACHE_HOME": str(verify_cache), "TORCH_HOME": str(verify_cache),
                 "TMP": str(verify_temp), "TEMP": str(verify_temp), "TMPDIR": str(verify_temp),
                 "YOLO_AUTOINSTALL": "false"})
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("CONTINUATION_OPTIMIZER_STEPS_ADVANCED", check.stdout)
        print("CONTINUATION_VERIFIED", evidence, scientific["resume_state"], flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_local_research_retains_native_resume_state(self):
        import hashlib
        from core.trainer import training_submission_store as receipts
        from core.trainer.training_verified_output import open_verified_output

        body, run, store, _ = self.exercise(model="yolo11n.pt", images=4, research=True,
                                            train_only=True, local_epochs=2)
        self.wait_for_job()
        home = store._root / "work" / run["run_id"]
        with open_verified_output(store, run) as verified:
            execution = verified.execution(run)
            self.assertEqual(execution["artifact_policy"]["schema_version"], 5)
            raw = verified.read("artifacts", "resume.pt",
                                limit=execution["artifact_policy"]["roles"]["resume"])
            roles = {item["role"]: item for item in verified.artifacts()}
            self.assertEqual(roles["resume"]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertNotEqual(roles["resume"]["sha256"], roles["last"]["sha256"])
            summary = json.loads(verified.read("artifacts", "summary.json", limit=16384))
            self.assertEqual(summary["resume_state"], {"format": "ultralytics-native-v1", "epoch": 2})
        # Inspect only the checkpoint produced by this disposable native fixture,
        # using the pinned framework in a separate process with isolated config.
        probe = """import sys, torch
resume, last = (torch.load(p, map_location='cpu', weights_only=False) for p in sys.argv[1:])
assert resume['epoch'] == 1, resume['epoch']
assert resume['ema'] is not None and resume['updates'] > 0
assert resume['optimizer'] and resume['optimizer']['state']
assert 'scaler' in resume and resume['scaler'] is not None
assert resume['train_args']['epochs'] == 2
assert last['optimizer'] is None and last['epoch'] == -1
print('NATIVE_RESUME_STATE_VERIFIED')
"""
        verify_settings = self.workspace / "verify-settings"
        verify_cache = self.workspace / "verify-cache"
        verify_temp = self.workspace / "verify-temp"
        checked = subprocess.run([sys.executable, "-B", "-c", probe, str(home / "artifacts" / "resume.pt"),
                                  str(home / "artifacts" / "last.pt")],
                                 cwd=self.workspace, capture_output=True, text=True, timeout=60,
                                 env={**os.environ, "YOLO_CONFIG_DIR": str(verify_settings), "YOLO_OFFLINE": "true",
                                      "XDG_CACHE_HOME": str(verify_cache), "TORCH_HOME": str(verify_cache),
                                      "TMP": str(verify_temp), "TEMP": str(verify_temp), "TMPDIR": str(verify_temp),
                                      "YOLO_AUTOINSTALL": "false"})
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("NATIVE_RESUME_STATE_VERIFIED", checked.stdout)
        record, _ = receipts.get(store, body["submission_id"])
        entry = {"kind": "submission", "id": record["submission_id"], "revision": record["revision"],
                 "run_id": run["run_id"], "run_revision": run["revision"]}
        request = {"project_scope": self.scope, "expected_revision": 0, "entries": [entry]}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        preview = self.client.post("/api/trainer/artifact-cleanup/preview", json=request, headers=headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        cleaned = self.client.post("/api/trainer/artifact-cleanup/confirm",
            json={**request, "preview_token": preview.json()["preview_token"]}, headers=headers)
        self.assertEqual(cleaned.status_code, 200, cleaned.text)
        with open_verified_output(store, run) as verified:
            self.assertEqual(verified.read("artifacts", "resume.pt", limit=len(raw)), raw)
        result = self.client.get("/api/trainer/runs/" + run["run_id"] + "/results",
                                 params={"project_scope": self.scope})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["resume_state"], {**roles["resume"], **summary["resume_state"]})
        self.assertEqual(result.json()["artifact_cleanup_state"], "cleared")
        print("NATIVE_RESUME_STATE_AND_CLEANUP_VERIFIED", roles["resume"], flush=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_local_research_over_original_image_limit(self):
        self.exercise(model="yolo11n.pt", images=104, research=True, train_only=True, local_epochs=1)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_expanded_research_settings(self):
        from tests.core.trainer.test_expanded_research_settings import expanded_settings

        self.exercise(model="yolo11n.pt", images=4, research=True, train_only=True,
                      research_settings=expanded_settings(640))

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_extended_cpu_combined(self):
        settings = {"schema_version": 1, "image_size": 96, "optimizer": "SGD", "learning_rate_ppm": 1000,
                    "horizontal_flip_ppm": 250000}
        self.exercise(model="yolo11n.pt", images=104, extended_epochs=4, train_only=True, research_settings=settings)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_extended_cpu_after_reclamation(self):
        settings = {"schema_version": 1, "image_size": 96, "optimizer": "SGD", "learning_rate_ppm": 1000,
                    "horizontal_flip_ppm": 250000}
        self.exercise(model="yolo11n.pt", images=104, extended_epochs=4, train_only=True,
                      research_settings=settings, reclaim_before_start=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_yolov8n_segmentation(self):
        self.exercise(model="yolov8n-seg.pt", check_evaluation_lifecycle=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_cancellation(self):
        self.exercise(cancel=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CPU")
    def test_windows_cpu_cancellation_repeat(self):
        self.exercise(cancel=True, research=True)

    @unittest.skipUnless(sys.platform == "win32", "native Windows CUDA")
    def test_windows_local_cuda_fp32(self):
        from tests.core.trainer.test_local_cuda_training import local_settings
        self.exercise(cuda=True,model="yolov8n.pt",images=12,research=True,train_only=True,
                      local_epochs=2,local_batch=4,research_settings=local_settings(False))

    @unittest.skipUnless(sys.platform == "win32", "native Windows CUDA")
    def test_windows_local_cuda_amp(self):
        from tests.core.trainer.test_local_cuda_training import local_settings
        self.exercise(cuda=True,model="yolov8n.pt",images=12,research=True,train_only=True,
                      local_epochs=2,local_batch=4,research_settings=local_settings(True))

    @unittest.skipUnless(sys.platform == "win32", "native Windows CUDA")
    def test_windows_cuda(self):
        self.exercise(cuda=True)

    @unittest.skipUnless(sys.platform == "linux", "WSL CUDA")
    def test_linux_cuda(self):
        self.exercise(cuda=True)

    @unittest.skipUnless(sys.platform == "linux", "WSL CUDA")
    def test_linux_cuda_yolo11n(self):
        self.exercise(cuda=True, model="yolo11n.pt")

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_strict_cpu(self):
        self.exercise(profile="strict-linux-cpu-v1", independent=True)

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_strict_cpu_after_reclamation(self):
        self.exercise(profile="strict-linux-cpu-v1", train_only=True, reclaim_before_start=True)

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_strict_cpu_segmentation(self):
        self.exercise(profile="strict-linux-cpu-v1", model="yolov8n-seg.pt")

    @unittest.skipUnless(sys.platform == "linux", "strict Linux CPU")
    def test_linux_strict_cpu_small(self):
        self.exercise(profile="strict-linux-cpu-v1", model="yolo11s.pt")

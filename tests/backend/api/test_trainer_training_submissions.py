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
from tests.core.trainer.test_training_capacity import extended_workload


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

        def verify_preparation(project, request, *, preparation, recorded_publication, mode):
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

    def test_cuda_device_label_uses_a_single_utf8_middle_dot_per_separator(self):
        device = "GPU-12345678-1234-1234-1234-123456789abc"
        with patch.object(training_submissions.sys, "platform", "win32"), \
                patch.object(training_submissions, "native_availability",
                             return_value=SimpleNamespace(native_identity_available=True)), \
                patch.object(training_submissions.gpu, "discover_devices", return_value=((device, 8192, 8000),)):
            caps = training_submissions.capabilities()
        label = caps["devices"][1]["label"].encode("utf-8")
        self.assertEqual(label, b"CUDA \xc2\xb7 8192 MiB \xc2\xb7 " + device.encode("ascii"))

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
                 guided=False):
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
        for index in range(images):
            name = f"images/app-{index}.png"
            image = Image.new("RGB", (96, 96), (10 + index, 25, 30))
            ImageDraw.Draw(image).rectangle((28, 28, 65, 67), fill=(230, 231, 232))
            image.save(self.dataset / name)
            self.write_annotation(name, "0 0.5 0.5 0.375 0.375\n")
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
                             epochs=extended_epochs if extended_epochs is not None else 4 if research else 2 if cancel else 1,
                             research=research)
        if extended_epochs is not None:
            body["workload"] = "extended_research"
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
                if cancel and not requested and current["state"] == "RUNNING":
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

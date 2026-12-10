"""Passive read fixtures use only disposable application roots."""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3
import unittest
from unittest.mock import MagicMock, patch
import uuid
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from core.storage import ApplicationStorage
from core.trainer import training_plan, training_run as domain
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.api.trainer import router
from gui.web.backend.local_security import install_local_security
from gui.web.backend.services import training_run_reads as reads
from tests.core.trainer.test_training_run_paths import StoreFixture
from tests.core.trainer.test_training_run import header, NONCE, CONTROLLER, IDENTITY, WORKER


class ReadApiTests(StoreFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        app = FastAPI()
        app.include_router(router)
        install_local_security(app)
        self.client = TestClient(app, base_url="http://127.0.0.1:7878", client=("127.0.0.1", 45000))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.scope = self.project.scope_id

    def get(self, suffix="", **query):
        return self.client.get("/api/trainer/runs" + suffix,
                               params={"project_scope": self.scope, **query})

    def initialize(self, count=1):
        self.store = TrainingRunStore.initialize(
            project=self.project, clock=lambda: datetime(2026, 10, 16, tzinfo=timezone.utc))
        plan = training_plan.training_plan_from_dict(header()["plan"])
        return [self.store._create(plan) for _ in range(count)]

    def provider_running(self):
        self.initialize(0)
        plan = training_plan.training_plan_from_dict(header()["plan"])
        run = self.store._create(plan, request_sha256="a" * 64)
        identity = {**IDENTITY, "platform": self.project.to_dict()["platform"]}
        worker = WORKER if identity["platform"] == "windows" else {
            "platform": "linux", "pid": 17, "start_ticks": "123",
            "boot_id": "11111111-1111-4111-8111-111111111111"}
        for method, args in (
            ("_claim_launch", {"nonce": NONCE, "controller_id": CONTROLLER}),
            ("_register_runtime", {"nonce": NONCE, "controller_id": CONTROLLER, "runtime_identity": identity}),
            ("_worker_ready", {"nonce": NONCE, "controller_id": CONTROLLER, "worker_identity": worker}),
            ("_admit_worker", {"nonce": NONCE, "controller_id": CONTROLLER, "worker_identity": worker})):
            run = getattr(self.store, method)(run.run_id, expected_revision=run.revision, **args)
        return run

    def test_recent_run_order_is_opt_in_and_noncreating(self):
        runs = self.initialize(3)
        before = self.inventory()
        recent = self.get(order="recent", limit="2")
        self.assertEqual(recent.status_code, 200, recent.text)
        self.assertEqual([row["run_id"] for row in recent.json()["items"]],
                         [runs[2].run_id, runs[1].run_id])
        second = self.get(order="recent", after_run_id=runs[1].run_id, limit="2")
        self.assertEqual([row["run_id"] for row in second.json()["items"]], [runs[0].run_id])
        self.assertEqual(self.get(order="invalid").status_code, 422)
        self.assertEqual(self.inventory(), before)

    def test_provider_progress_and_success_through_passive_endpoints(self):
        run = self.provider_running()
        epochs = run.to_dict()["progress"]["total"]
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER,
                           worker_identity=run.to_dict()["launch"]["worker_identity"])
        run = self.store._progress(run.run_id, expected_revision=run.revision,
                                   progress=domain.ProviderProgress(epochs, epochs), **credentials)
        result = {"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2,
                  "completed_epochs": epochs, "request_sha256": "a" * 64, "output_sha256": "b" * 64}
        run = self.store._observe_exit(run.run_id, expected_revision=run.revision,
                                       exit_code=0, **credentials)
        run = self.store._terminal(run.run_id, expected_revision=run.revision,
                                   state="SUCCEEDED", result=result, error=None, **credentials)
        before = self.inventory()
        detail = self.get("/" + run.run_id).json()["run"]
        self.assertEqual(detail["result"], result)
        self.assertEqual(detail["progress"], run.to_dict()["progress"])
        self.assertEqual(self.get().json()["items"], [detail])
        events = self.get("/" + run.run_id + "/events").json()["items"]
        self.assertEqual(events[-3]["payload"], {"progress": detail["progress"]})
        self.assertEqual(events[-2]["kind"], "process_exit_observed")
        self.assertEqual(events[-2]["payload"], {"process_exit": detail["process_exit"]})
        self.assertEqual(detail["process_exit"]["exit_code"], 0)
        self.assertEqual(events[-1]["payload"], {"state": "SUCCEEDED", "result": result, "error": None})
        wire = str(detail) + str(events)
        for secret in (NONCE, CONTROLLER, str(self.workspace), "executor_identity", "worker_identity"):
            self.assertNotIn(secret, wire)
        self.assertEqual(before, self.inventory())

    def test_live_monitor_reads_only_owner_bound_ephemeral_observations(self):
        from core.trainer.training_live_monitor import observe_run, snapshot_for
        run = self.provider_running()
        before = self.inventory()
        with observe_run(run) as monitor:
            monitor.publish({"phase": "training", "epoch": 1, "batch": 2, "batches": 4,
                             "elapsed_ms": 1234, "metrics": {}})
            response = self.get("/" + run.run_id + "/live")
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertEqual(data["project_scope"], self.scope)
            self.assertEqual(data["run"]["revision"], run.revision)
            self.assertEqual(data["run"]["progress"]["completed"], 0)
            self.assertEqual(data["live"]["latest"]["batch"], 2)
            self.assertEqual(data["live"]["epochs"], [])
            self.assertIn("no-store", response.headers["cache-control"])
            foreign = self.get("/" + run.run_id + "/live", project_scope="0"*64)
            self.assertEqual(foreign.status_code, 404)
            self.assertEqual(self.store.get(run.run_id), run)
            self.assertEqual(self.inventory(), before)
        self.assertIsNone(snapshot_for(run))
        self.assertIsNone(self.get("/" + run.run_id + "/live").json()["live"])



    def test_completed_model_library_is_noncreating_and_excludes_non_training_runs(self):
        from fastapi import HTTPException
        run = self.provider_running()
        wire = run.to_dict()
        scope, run_id = self.scope, run.run_id
        endpoint = "/api/trainer/model-library"
        empty = self.client.get(endpoint, params={"project_scope": scope})
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["items"], [])
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER,
                           worker_identity=wire["launch"]["worker_identity"])
        epochs = wire["progress"]["total"]
        run = self.store._progress(run_id, expected_revision=run.revision,
                                   progress=domain.ProviderProgress(epochs, epochs), **credentials)
        run = self.store._observe_exit(run_id, expected_revision=run.revision, exit_code=0, **credentials)
        run = self.store._terminal(run_id, expected_revision=run.revision, state="SUCCEEDED",
            result={"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2, "completed_epochs": epochs,
                    "request_sha256": "a" * 64, "output_sha256": "b" * 64}, error=None, **credentials)
        before = self.inventory()
        params = {"project_scope": scope}
        result = {"kind": "training", "run_id": run_id, "project_scope": scope,
                  "output_sha256": "b" * 64, "verification": "verified",
                  "checkpoints": {
                      "best": {"role": "best", "epoch": 1, "bytes": 42, "sha256": "c" * 64},
                      "last": {"role": "last", "epoch": epochs, "bytes": 43, "sha256": "d" * 64},
                  },
                  "best": {"epoch": 1, "metrics/mAP50-95(B)": .42, "metrics/mAP50(B)": .7},
                  "final": {"epoch": epochs, "metrics/mAP50-95(B)": .31, "metrics/mAP50(B)": .6}}
        with patch.object(reads, "read_results", return_value=result) as read:
            reply = self.client.get(endpoint, params=params)
            self.assertEqual(reply.status_code, 200, reply.text)
            self.assertEqual(reply.headers["cache-control"], "no-store")
            row, = reply.json()["items"]
            self.assertEqual(row["run_id"], run_id)
            self.assertEqual(row["result_kind"], "training")
            self.assertEqual([x["role"] for x in row["checkpoints"]], ["best", "last"])
            self.assertEqual(row["checkpoints"][0]["validation"]["box"]["map50_95"], .42)
            self.assertEqual(row["checkpoints"][1]["validation"]["box"]["map50_95"], .31)
            self.assertIsNone(row["checkpoints"][0]["validation"]["mask"])
            self.assertEqual(reply.json()["test_results"], [])
            read.assert_called_once_with(scope, run_id)
        with patch.object(reads, "read_results", side_effect=HTTPException(409)):
            reply = self.client.get(endpoint, params=params)
            self.assertEqual(reply.status_code, 200, reply.text)
            row, = reply.json()["items"]
            self.assertEqual(row["result_kind"], "unavailable")
            self.assertEqual(row["checkpoints"], [])
        with patch.object(reads, "read_results", return_value={**result, "kind": "historical_training",
                 "artifacts": [{"role": "checkpoint", "bytes": 42, "sha256": "c" * 64}]}):
            row, = self.client.get(endpoint, params=params).json()["items"]
            self.assertEqual(row["checkpoints"][0]["role"], "checkpoint")
            self.assertIsNone(row["checkpoints"][0]["validation"])
        self.assertEqual(self.client.get(endpoint, params={**params, "limit": "0"}).status_code, 422)
        self.assertEqual(self.client.get(endpoint, params={"project_scope": "0" * 64}).status_code, 404)
        self.assertEqual(self.inventory(), before)
    def test_model_library_uses_recent_record_order_and_bounded_scan(self):
        runs = self.initialize(27)
        before = self.inventory()
        endpoint = "/api/trainer/model-library"
        params = {"project_scope": self.scope}
        with patch.object(reads, "read_results") as verify:
            first = self.client.get(endpoint, params=params)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json()["items"], [])
            self.assertEqual(first.json()["next_after_run_id"], runs[2].run_id)
            second = self.client.get(endpoint, params={**params, "after_run_id": runs[2].run_id})
            self.assertEqual(second.status_code, 200, second.text)
            self.assertEqual(second.json()["items"], [])
            self.assertIsNone(second.json()["next_after_run_id"])
            verify.assert_not_called()
        self.assertEqual(self.inventory(), before)

    def test_provider_failure_through_passive_endpoints(self):
        run = self.provider_running()
        run = self.store._terminal(run.run_id, expected_revision=run.revision, state="FAILED",
                                   result=None, error={"code": "provider_quota_exceeded"}, nonce=NONCE,
                                   controller_id=CONTROLLER, worker_identity=run.to_dict()["launch"]["worker_identity"])
        detail = self.get("/" + run.run_id).json()["run"]
        self.assertEqual(detail["error"], {"code": "provider_quota_exceeded"})
        events = self.get("/" + run.run_id + "/events").json()["items"]
        self.assertEqual(events[-1]["payload"]["error"], detail["error"])

    def test_historical_evaluation_conflict_does_not_export_verified_scores(self):
        run = self.provider_running().to_dict()
        run["state"] = "SUCCEEDED"
        run["launch"]["process_exit"] = {"exit_code": 0}
        run["result"] = {"request_sha256": "a" * 64, "output_sha256": "b" * 64}
        intent = {"schema_version": 1, "dataset": "training_validation", "settings": {"confidence_ppm": 1000}}
        run["evaluation"] = intent
        scores = {"precision": .1, "recall": .2, "map50": .3, "map50_95": .25}
        report = {"schema_version": 1, "images": 2, "instances": 2, "duration_ms": 100,
                  "box": scores, "mask": None,
                  "classes": [{"class_id": 0, "instances": 2, "box": scores, "mask": None}]}
        verified = MagicMock()
        custody = verified.__enter__.return_value
        custody.artifacts.return_value = []
        custody.execution.return_value = {"artifact_policy": {"schema_version": 4},
                                          "publication_id": "id", "manifest_sha256": "digest", "evaluation": intent}
        population = SimpleNamespace(members=("first", "second"), labels=("crack",), evaluated_counts=(2,),
                                     to_dict=lambda: {"evaluated_counts": [2]})
        store = SimpleNamespace(get=lambda run_id: SimpleNamespace(to_dict=lambda: run))
        with patch.object(reads, "_store", return_value=store), patch(
                "core.trainer.training_verified_output.open_verified_output",
                return_value=verified), patch(
                "core.trainer.training_scientific_results.read_population", return_value=population):
            for aggregate, status in ((scores, 200), (dict.fromkeys(scores, 1.0), 409)):
                raw = domain._canonical(report | {"box": aggregate}) + b"\n"
                for format in ("json", "csv"):
                    custody.read.side_effect = [raw, domain._canonical({"schema_version": 1, "evaluation": intent})]
                    result = self.get(f"/{run['run_id']}/results", format=format)
                    self.assertEqual(result.status_code, status, result.text)
                    if status == 409:
                        self.assertEqual(result.json()["detail"]["code"], "evaluation_metrics_unverified")
                    else:
                        self.assertIn(run["result"]["output_sha256"], result.text)
            custody.write.assert_not_called()

    def test_empty_missing_and_noncreating(self):
        before = self.inventory()
        self.assertEqual(self.get().status_code, 404)
        self.assertEqual(self.inventory(), before)
        self.initialize(0)
        self.assertEqual(self.get().json(), {"schema_version": 1, "project_scope": self.scope,
            "items": [], "has_more": False, "next_after_run_id": None})

    def test_current_project_resolves_only_registered_storage(self):
        current = "/api/trainer/current-project"
        before = self.inventory()
        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=self.source)):
            response = self.client.get(current)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"project_scope": self.scope})
        self.assertEqual(self.inventory(), before)

        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=None)):
            self.assertEqual(self.client.get(current).status_code, 400)
        unregistered = self.workspace / "unregistered"
        unregistered.mkdir()
        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=unregistered)):
            self.assertEqual(self.client.get(current).status_code, 404)
        self.assertEqual(self.inventory(), before)

    def test_explicit_recovery_check_is_revision_bound_and_noncreating(self):
        run = self.provider_running()
        url = f"/api/trainer/runs/{run.run_id}/reconcile"
        payload = {"project_scope": self.scope, "expected_revision": run.revision}
        before = self.inventory()
        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=self.source)), patch.object(
                       TrainingRunStore, "initialize", side_effect=AssertionError("unexpected initialization")):
            for _ in range(2):
                result = self.client.post(url, json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json(), {
                    "project_scope": self.scope, "run_id": run.run_id, "revision": run.revision,
                    "status": "requires_intervention", "code": "runtime_missing",
                    "requires_intervention": True,
                })
                self.assertEqual(result.headers["Cache-Control"], "no-store")
            self.assertEqual(self.client.post(url, json={**payload,
                "expected_revision": run.revision - 1}).status_code, 409)
            self.assertEqual(self.client.post(url, json={**payload, "project_scope": "f" * 64}).status_code, 404)
        self.assertEqual(self.inventory(), before)
        self.assertEqual(self.store.get(run.run_id), run)

    def test_cancel_records_only_a_durable_request_and_rejects_a_stale_revision(self):
        run = self.provider_running()
        url = f"/api/trainer/runs/{run.run_id}/cancel"
        payload = {"project_scope": self.scope, "expected_revision": run.revision}
        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=self.source)), patch.object(
                       TrainingRunStore, "initialize", side_effect=AssertionError("unexpected initialization")):
            response = self.client.post(url, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["run"]["state"], "CANCEL_REQUESTED")
            self.assertEqual(self.client.post(url, json=payload).status_code, 409)
            self.assertEqual(self.client.post(url, json={**payload, "project_scope": "f" * 64}).status_code, 404)
        observed = self.store.get(run.run_id)
        self.assertEqual(observed.state, "CANCEL_REQUESTED")
        self.assertEqual(observed.revision, run.revision + 1)
        self.assertEqual(observed.to_dict()["launch"], run.to_dict()["launch"])
        self.assertEqual(self.store.events(run.run_id)[-1].to_dict()["kind"], "cancel_requested")

    def test_cancel_refuses_non_loopback_peer_before_project_resolution(self):
        with TestClient(self.client.app, base_url="http://127.0.0.1:7878",
                        client=("192.0.2.10", 45000)) as remote, patch(
                            "gui.web.backend.api.trainer.get_session", side_effect=AssertionError("project")):
            response = remote.post("/api/trainer/runs/" + "a" * 32 + "/cancel",
                                   json={"project_scope": self.scope, "expected_revision": 1})
        self.assertEqual(response.status_code, 403)

    def test_cancel_missing_store_does_not_initialize_project_run_history(self):
        before = self.inventory()
        with patch("gui.web.backend.api.trainer.get_session",
                   return_value=SimpleNamespace(dataset_path=self.source)):
            response = self.client.post("/api/trainer/runs/" + uuid.uuid4().hex + "/cancel",
                                        json={"project_scope": self.scope, "expected_revision": 1})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.inventory(), before)

    def test_keyset_ties_limits_and_no_read_mutations(self):
        runs = self.initialize(3)
        expected = sorted(run.run_id for run in runs)
        before = self.inventory()
        with ExitStack() as stack:
            for name in ("write", "fsync", "mkdir", "replace", "unlink", "truncate"):
                stack.enter_context(patch.object(os, name, side_effect=AssertionError(name)))
            stack.enter_context(patch("gui.web.backend.api.trainer.get_session",
                                      side_effect=AssertionError("session")))
            stack.enter_context(patch.object(TrainingRunStore, "initialize",
                                             side_effect=AssertionError("initialize")))
            page = self.get(limit=1).json()
            self.assertEqual([x["run_id"] for x in page["items"]], expected[:1])
            self.assertTrue(page["has_more"])
            self.assertEqual(page["next_after_run_id"], expected[0])
            rest = self.get(limit=100, after_run_id=expected[0]).json()
            self.assertEqual([x["run_id"] for x in rest["items"]], expected[1:])
            self.assertFalse(rest["has_more"])
            self.assertIsNone(rest["next_after_run_id"])
            for run in runs:
                detail = self.get("/" + run.run_id).json()["run"]
                self.assertEqual(detail["created_at"], run.to_dict()["created_at"])
                for forbidden in ("launch", "plan", "scope_id", "store_id", "executor_identity"):
                    self.assertNotIn(forbidden, detail)
                events = self.get("/" + run.run_id + "/events").json()
                self.assertEqual(events["items"][0]["payload"], {})
                self.assertEqual(events["items"][0]["kind"], "created")
                self.assertEqual(self.get("/" + run.run_id + "/events", after_sequence=65535).json()["items"], [])
        self.assertEqual(self.inventory(), before)

    def test_validation_precedes_storage(self):
        with patch.object(reads, "_store", side_effect=AssertionError("storage")):
            queries = [{"project_scope": ""}, {"project_scope": "A" * 64},
                       {"project_scope": "../private"}, {"limit": 0}, {"limit": 101},
                       {"limit": "1e2"}, {"limit": "01"}, {"after_run_id": str(uuid.uuid4())}]
            for query in queries:
                with self.subTest(query=query):
                    self.assertEqual(self.get(**query).status_code, 422)
            for run_id in ("bad", str(uuid.uuid4()), "A" * 32):
                self.assertEqual(self.get("/" + run_id).status_code, 422)
            for value in (-1, 65536, "00", "1.5"):
                self.assertEqual(self.get("/" + uuid.uuid4().hex + "/events",
                                          after_sequence=value).status_code, 422)

    def test_maximum_page_uses_single_record_lookahead(self):
        runs = self.initialize(101)
        page = self.get(limit=100).json()
        expected = sorted(run.run_id for run in runs)
        self.assertEqual([item["run_id"] for item in page["items"]], expected[:100])
        self.assertTrue(page["has_more"])
        self.assertEqual(page["next_after_run_id"], expected[99])
        last = self.get(limit=100, after_run_id=page["next_after_run_id"]).json()
        self.assertEqual([item["run_id"] for item in last["items"]], expected[100:])
        self.assertFalse(last["has_more"])

    def test_unknown_event_payload_fails_closed(self):
        run = self.initialize()[0]
        event = self.store.events(run.run_id)[0]
        wire = event.to_dict()
        wire["payload"]["private"] = "nonce/path"
        forged = object.__new__(domain.TrainingRunEvent)
        object.__setattr__(forged, "_encoded", domain._canonical(wire))
        with self.assertRaises(domain.TrainingRunError):
            reads.project_event(forged)

    def test_foreign_run_matches_unknown_and_absent_project(self):
        run = self.initialize()[0]
        source = self.workspace / "second"
        source.mkdir()
        other = self.app.register_project(source)
        TrainingRunStore.initialize(project=other)
        foreign = self.get("/" + run.run_id, project_scope=other.scope_id)
        absent = self.get("/" + uuid.uuid4().hex, project_scope=other.scope_id)
        self.assertEqual((foreign.status_code, foreign.json()), (absent.status_code, absent.json()))
        self.assertEqual(foreign.status_code, 404)
        self.assertEqual(self.get(project_scope="0" * 64).status_code, 404)

    def test_error_mapping_corruption_wal_and_unavailable(self):
        run = self.initialize()[0]
        for code, expected in (("run_store_busy", 409), ("store_binding_mismatch", 409),
                               ("run_record_corrupt", 409), ("run_store_unavailable", 503)):
            with patch.object(reads, "_store", side_effect=domain.TrainingRunError(code)):
                response = self.get()
                self.assertEqual(response.status_code, expected)
                self.assertNotIn(str(self.workspace), response.text)
        wal = self.root / "runs.sqlite3-wal"
        wal.write_bytes(b"foreign")
        before = self.inventory()
        self.assertEqual(self.get().status_code, 503)
        self.assertEqual(self.inventory(), before)
        wal.unlink()
        connection = sqlite3.connect(self.root / "runs.sqlite3")
        connection.execute("UPDATE runs SET projection_sha256=?", ("0" * 64,))
        connection.commit()
        connection.close()
        self.assertEqual(self.get("/" + run.run_id).status_code, 409)

    def test_running_is_persisted_and_private_event_payloads_are_redacted(self):
        run = self.initialize()[0]
        identity = {**IDENTITY, "platform": self.project.to_dict()["platform"]}
        worker = WORKER if identity["platform"] == "windows" else {
            "platform": "linux", "pid": 17, "start_ticks": "123",
            "boot_id": "11111111-1111-4111-8111-111111111111"}
        # The domain fixture supplies a validated persisted history without launching a process.
        for method, args in (
            ("_claim_launch", {"nonce": NONCE, "controller_id": CONTROLLER}),
            ("_register_runtime", {"nonce": NONCE, "controller_id": CONTROLLER, "runtime_identity": identity}),
            ("_worker_ready", {"nonce": NONCE, "controller_id": CONTROLLER, "worker_identity": worker}),
            ("_admit_worker", {"nonce": NONCE, "controller_id": CONTROLLER, "worker_identity": worker})):
            run = getattr(self.store, method)(run.run_id, expected_revision=run.revision, **args)
        before = self.inventory()
        detail = self.get("/" + run.run_id).json()["run"]
        self.assertEqual(detail["state"], "RUNNING")
        first = self.get("/" + run.run_id + "/events", limit=1).json()
        self.assertTrue(first["has_more"])
        events = self.get("/" + run.run_id + "/events", after_sequence=1).json()["items"]
        self.assertEqual([e["sequence"] for e in events], [2, 3, 4, 5])
        self.assertTrue(all(e["payload"] == {} for e in events))
        wire = str(detail) + str(events)
        for secret in (NONCE, CONTROLLER, "runtime_identity", "worker_identity"):
            self.assertNotIn(secret, wire)
        self.assertEqual(self.inventory(), before)

    def test_locality_rejection_precedes_store(self):
        with patch.object(reads, "_store", side_effect=AssertionError("storage")):
            for headers, code in (({"Host": "evil.example"}, 400),
                                  ({"Origin": "https://evil.example"}, 403),
                                  ({"Sec-Fetch-Site": "cross-site"}, 403)):
                self.assertEqual(self.client.get("/api/trainer/runs",
                    params={"project_scope": self.scope}, headers=headers).status_code, code)


class ProviderReadSchemaTests(unittest.TestCase):
    def test_strict_progress_results_and_kind_consistency(self):
        import copy
        from pydantic import ValidationError
        from gui.web.backend.schemas import TrainerRunRecord, TrainerRunEvent
        from tests.core.trainer.test_provider_execution import provider_header, result
        from tests.core.trainer.test_training_run import STAMP
        run = domain._initial(provider_header())
        value = reads.project_run(run).model_dump()
        bad = [dict(phase="ultralytics_train_v1", completed=c, total=t)
               for c, t in ((True, 10), (-1, 10), (11, 10), (0, 0), (0, 501), (0, 1.0))]
        bad.append(dict(phase="anything", completed=0, total=10))
        bad.append(dict(phase="contract_probe", completed=0, total=1))
        for progress in bad:
            with self.subTest(progress=progress), self.assertRaises(ValidationError):
                TrainerRunRecord.model_validate({**value, "progress": progress})
        event = dict(run_id=run.run_id, sequence=6, timestamp=STAMP, kind="execution_terminal",
                     payload=dict(state="SUCCEEDED", result=result(), error=None))
        self.assertEqual(TrainerRunEvent.model_validate(event).payload.result.completed_epochs, 10)
        for mutation in (dict(worker_protocol_version=True), dict(completed_epochs=0),
                         dict(request_sha256="../private"), dict(passed=True), dict(kind="contract_probe")):
            bad_event = copy.deepcopy(event)
            bad_event["payload"]["result"].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValidationError):
                TrainerRunEvent.model_validate(bad_event)
        for state, error in (("SUCCEEDED", {"code": "provider_execution_failed"}),
                             ("INTERRUPTED", {"code": "provider_execution_failed"}),
                             ("FAILED", {"code": "private stack trace"})):
            payload = dict(state=state, result=None, error=error)
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                TrainerRunEvent.model_validate({**event, "payload": payload})

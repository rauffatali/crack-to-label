"""Passive read fixtures use only disposable application roots."""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3
import unittest
from unittest.mock import patch
import uuid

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
        self.client = TestClient(app, base_url="http://127.0.0.1:7878")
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

    def test_empty_missing_and_noncreating(self):
        before = self.inventory()
        self.assertEqual(self.get().status_code, 404)
        self.assertEqual(self.inventory(), before)
        self.initialize(0)
        self.assertEqual(self.get().json(), {"schema_version": 1, "project_scope": self.scope,
            "items": [], "has_more": False, "next_after_run_id": None})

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

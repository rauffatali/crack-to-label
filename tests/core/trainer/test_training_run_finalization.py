"""Disposable real SQLite/runtime/broker integration with simulated producer lives."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer import training_plan, training_run as d, training_runtime as runtime
from core.trainer import training_workspace as w, training_staging_seal as seal
from core.trainer import training_run_finalization as finalization
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_output_broker import OutputBroker, requires_intervention
from tests.core.trainer.test_training_staging_seal import request_and_run, simulated_resource, PAYLOADS


FIXTURE_PARENT = None
OBSERVATIONS = []
NONCE = "33333333333343338333333333333333"
CONTROLLER = "44444444444444448444444444444444"
WORKER = ({"platform": "windows", "pid": 17, "creation_filetime": "123"} if sys.platform == "win32" else
          {"platform": "linux", "pid": 17, "start_ticks": "123",
           "boot_id": "11111111-1111-4111-8111-111111111111"})


class DurableFixture:
    """Only worker identity/exit and writer lifetimes are synthetic, never OS attestations."""
    def __init__(self, root, *, observed_exit=0, request=None, approved_capacity=None, prepare_staging=True,
                 worker_identity=None, start_worker=True):
        self.root, self.observed_exit, self.stack = Path(root), observed_exit, ExitStack()
        self.request_override, self.approved_capacity, self.prepare_staging = request, approved_capacity, prepare_staging
        self.resource = None
        self.worker_identity = WORKER if worker_identity is None else worker_identity
        self.start_worker = start_worker

    def __enter__(self):
        with ExitStack() as cleanup:
            cleanup.push(self)
            self._prepare()
            cleanup.pop_all()
        return self

    def _prepare(self):
        self.root.mkdir(mode=0o700)
        source = self.root / "source"
        source.mkdir(mode=0o700)
        # Select this fixture's explicit root only during initialization;
        # restore the inherited selector even if setup raises.
        with patch.dict(os.environ):
            os.environ.pop("CRACK_TO_LABEL_APP_ROOT", None)
            self.application = ApplicationStorage.initialize(root_override=self.root / "application")
        self.project = self.application.register_project(source)
        self.store = TrainingRunStore.initialize(project=self.project)
        self.request = self.request_override if self.request_override is not None else request_and_run()[0]
        plan = training_plan.training_plan_from_dict(self.request.to_dict()["plan"])
        run = self.store._create(plan, request_sha256=self.request.sha256)
        prepared = self.stack.enter_context(runtime._prepare_lease(self.store))
        self.lease = self.stack.enter_context(prepared.acquire())
        self.claim = {"nonce": NONCE, "controller_id": CONTROLLER}
        run = self.store._claim_launch(run.run_id, expected_revision=run.revision, **self.claim)
        binding = runtime._provision(self.store, run.run_id, nonce=NONCE, lease=self.lease)
        run = self.store._register_runtime(run.run_id, expected_revision=run.revision,
                    runtime_identity=binding.to_dict()["directory_identity"], **self.claim)
        self.cap = self.stack.enter_context(runtime._hold_runtime(self.store, run.run_id,
                                                                 nonce=NONCE, lease=self.lease))
        self.workspace = self.stack.enter_context(w.provision(self.cap,
                    request_sha256=self.request.sha256, inputs=self.request.inputs))
        if not self.start_worker:
            self.run = run
            return
        run = self.store._worker_ready(run.run_id, expected_revision=run.revision,
                                      worker_identity=self.worker_identity, **self.claim)
        run = self.store._admit_worker(run.run_id, expected_revision=run.revision,
                                      worker_identity=self.worker_identity, **self.claim)
        run = self.store._progress(run.run_id, expected_revision=run.revision,
                    progress=d.ProviderProgress(10, 10), worker_identity=self.worker_identity, **self.claim)
        if self.observed_exit is not None:
            run = self.store._observe_exit(run.run_id, expected_revision=run.revision,
                    exit_code=self.observed_exit, worker_identity=self.worker_identity, **self.claim)
        self.run = run
        self.capacity = None
        keywords = {}
        if self.approved_capacity is not None:
            from core.trainer.training_capacity import authorize_synthetic
            from core.trainer.training_supervisor import TrainingRunSupervisor
            self.capacity = authorize_synthetic(TrainingRunSupervisor(self.store), self.request, run,
                                               self.workspace, approved=self.approved_capacity)
            keywords["capacity"] = self.capacity
        self.bridge = seal.prepare(self.request, self.request.sha256, run, run.revision, self.workspace, **keywords)
        if self.prepare_staging:
            self.resource = simulated_resource(self.root, self.request)
            self.resource._capacity = self.capacity
            if self.capacity is not None:
                from core.trainer.training_producer_staging import StagingIntent
                self.resource.intent = StagingIntent.from_dict(self.request.to_dict()["producer_staging"])
            with patch("core.trainer.training_producer_staging.disposable_test_resource", return_value=self.resource):
                self.bridge.create_staging(self.root)
            for role, data in PAYLOADS.items():
                (self.resource.path / role).write_bytes(data)
    def __exit__(self, *error):
        try:
            if self.resource is not None and not self.resource._closed:
                self.resource.revoke = lambda: setattr(self.resource, "_revoked", True)
                for role, (fd, identity) in list(self.resource._artifacts.items()):
                    try:
                        if self.resource._identity(os.fstat(fd)) != identity:
                            self.resource._artifacts.pop(role)
                    except OSError:
                        self.resource._artifacts.pop(role)
                self.resource.close()
        finally:
            self.stack.close()


@unittest.skipUnless(sys.platform == "linux", "synthetic Linux retained-staging and broker fixture")
class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="finalization-", dir=FIXTURE_PARENT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = DurableFixture(self.root / "fixture").__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        f = self.fixture
        self.store, self.run, self.bridge = f.store, f.run, f.bridge
        self.coordinator = finalization.prepare_synthetic(self.store, self.bridge, deadline=time.monotonic()+15)

    def current(self):
        return TrainingRunStore.open(project=self.fixture.project).get(self.run.run_id)

    def events(self):
        return [e.to_dict() for e in self.store.events(self.run.run_id)]

    def journal(self):
        path = self.fixture.workspace._directory.path / "config" / ".broker.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def failure(self, *, state="FAILED"):
        result = self.coordinator.complete().to_dict()
        self.assertFalse(result["success"])
        self.assertTrue(result["requires_intervention"])
        self.assertEqual(self.current().state, state)
        self.assertIsNone(self.current().to_dict()["result"])
        self.assertNotIn("SUCCEEDED", [e["payload"].get("state") for e in self.events()])
        return result

    def test_positive_real_store_broker_and_reopen(self):
        result = self.coordinator.complete().to_dict()
        self.assertTrue(result["success"])
        self.assertFalse(result["requires_intervention"])
        reopened = self.current()
        self.assertEqual(reopened.state, "SUCCEEDED")
        self.assertEqual(reopened.to_dict()["result"]["output_sha256"], result["verified_seal"]["output_sha256"])
        self.assertFalse(requires_intervention(self.fixture.workspace._directory, reopened))
        rows = result["verified_seal"]["artifacts"]
        for row in rows:
            data = (self.fixture.workspace._directory.path / "artifacts" / row["name"]).read_bytes()
            self.assertEqual(data, PAYLOADS[row["role"]])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
        self.assertEqual([row["event"] for row in self.journal()],
                         ["open", "reserved", "committed", "reserved", "committed", "reserved", "committed", "sealed"])
        self.assertEqual([e["payload"].get("state") for e in self.events()].count("SUCCEEDED"), 1)
        OBSERVATIONS.append({"case": "positive", "outcome": result, "bridge": self.bridge.events,
                             "finalization": self.coordinator.events, "journal": self.journal(),
                             "durable_reopen": reopened.to_dict(), "worker_facts": "SYNTHETIC"})

    def test_duplicate_completion_is_rejected_by_durable_state(self):
        self.coordinator.complete()
        before = self.events()
        with self.assertRaises(d.TrainingRunError):
            self.coordinator.complete()
        self.assertEqual(self.events(), before)

    def test_separate_completion_attempt_cannot_replay_committed_run(self):
        other = finalization.prepare_synthetic(self.store, self.bridge, deadline=time.monotonic()+15)
        self.coordinator.complete()
        with self.assertRaises(d.TrainingRunError):
            other.complete()
        self.assertEqual(len([e for e in self.events() if e["kind"] == "execution_terminal"]), 1)

    def test_foreign_caller_cannot_close_or_complete(self):
        owner = self.coordinator._owner
        self.coordinator._owner = (-1, owner[1])
        try:
            with self.assertRaises(d.TrainingRunError):self.coordinator.complete()
        finally:self.coordinator._owner = owner
        self.assertFalse(self.fixture.resource._closed)
        self.assertEqual(self.current(), self.run)

    def test_wrong_store_identity_is_rejected(self):
        other = TrainingRunStore.initialize(project=self.fixture.project)
        with self.assertRaises(d.TrainingRunError):
            finalization.prepare_synthetic(other, self.bridge, deadline=time.monotonic()+15)
        self.assertEqual(self.current(), self.run)

    def test_wrong_request_digest_is_rejected(self):
        with patch.object(self.bridge, "_digest", "f"*64):
            with self.assertRaises(d.TrainingRunError):
                finalization.prepare_synthetic(self.store, self.bridge, deadline=time.monotonic()+15)
        self.assertFalse(self.journal())

    def test_wrong_run_identity_is_rejected(self):
        other = self.store._create(training_plan.training_plan_from_dict(self.fixture.request.to_dict()["plan"]),
                                   request_sha256=self.fixture.request.sha256)
        with patch.object(self.bridge, "_run", other):
            with self.assertRaises(d.TrainingRunError):
                finalization.prepare_synthetic(self.store, self.bridge, deadline=time.monotonic()+15)
        self.assertFalse(self.journal())

    def test_missing_role_never_begins_broker(self):
        self.bridge._pins.pop("summary")
        self.failure()
        self.assertFalse(self.journal())

    def test_revocation_failure_blocks_success_and_requires_intervention(self):
        with patch.object(self.fixture.resource, "revoke", side_effect=RuntimeError("revoke")):
            result = self.failure(state="INTERRUPTED")
        self.assertTrue(result["cleanup_errors"])
        self.assertFalse(self.journal())

    def test_expired_deadline_closes_staging_without_broker(self):
        self.coordinator.deadline = time.monotonic()-1
        result = self.failure()
        self.assertEqual(result["primary_error"]["type"], "TimeoutError")
        self.assertTrue(self.fixture.resource._closed)
        self.assertFalse(self.journal())

    def test_cancel_before_transfer_is_durable_without_broker(self):
        self.store.request_cancel(self.run.run_id, expected_revision=self.run.revision)
        self.failure(state="CANCELLED")
        self.assertTrue(self.fixture.resource._closed)
        self.assertFalse(self.journal())

    def test_cancel_after_first_commit_never_seals_or_succeeds(self):
        original = OutputBroker.accept
        def cancel(broker, payload):
            result = original(broker, payload)
            if payload["operation"] == "commit" and len(broker.outputs) == 1:
                current = self.store.get(self.run.run_id)
                self.store.request_cancel(current.run_id, expected_revision=current.revision)
            return result
        with patch.object(OutputBroker, "accept", cancel):self.failure(state="CANCELLED")
        self.assertEqual([row["event"] for row in self.journal()], ["open", "reserved", "committed"])

    def fault_at(self, operation, *, after=False):
        original = OutputBroker.accept
        def fault(broker, payload):
            if payload["operation"] == operation and not after:raise RuntimeError("injected "+operation)
            result = original(broker, payload)
            if payload["operation"] == operation:raise RuntimeError("injected after "+operation)
            return result
        return patch.object(OutputBroker, "accept", fault)

    def test_failure_before_first_begin_retains_private_unsealed_journal(self):
        with self.fault_at("begin"):self.failure()
        self.assertEqual([r["event"] for r in self.journal()], ["open"])

    def test_partial_commit_failure_survives_store_reopen_without_success(self):
        with self.fault_at("commit", after=True):result = self.failure()
        self.assertEqual([r["event"] for r in self.journal()], ["open", "reserved", "committed"])
        self.assertTrue(requires_intervention(self.fixture.workspace._directory, self.current()))
        self.assertEqual(len(list((self.fixture.workspace._directory.path / "artifacts").iterdir())), 1)
        OBSERVATIONS.append({"case": "partial_commit", "outcome": result,
                             "journal": self.journal(), "durable_reopen": self.current().to_dict(),
                             "fault": "SIMULATED exception after real commit"})

    def test_failure_before_seal_retains_three_private_commits(self):
        with self.fault_at("seal"):self.failure()
        self.assertEqual(sum(r["event"] == "committed" for r in self.journal()), 3)
        self.assertNotIn("sealed", [r["event"] for r in self.journal()])

    def test_crash_window_after_seal_before_final_fact_is_not_success(self):
        original = self.bridge.finish
        def stopped():
            original()
            raise RuntimeError("simulated controller stop after seal")
        with patch.object(self.bridge, "finish", stopped):self.failure()
        self.assertEqual(self.journal()[-1]["event"], "sealed")
        self.assertTrue(requires_intervention(self.fixture.workspace._directory, self.current()))

    def test_independent_readback_mismatch_blocks_terminal_success(self):
        original = self.bridge.finish
        def corrupt():
            result = original()
            (self.fixture.workspace._directory.path / "artifacts" / "summary.json").write_bytes(b"tampered")
            return result
        with patch.object(self.bridge, "finish", corrupt):self.failure()

    def test_malformed_receipt_cannot_authorize_completion(self):
        original = self.bridge.finish
        def malformed():
            receipt = original().to_dict();receipt["run_id"] = "55555555555545558555555555555555"
            return seal.SealReceipt(d._canonical(receipt))
        with patch.object(self.bridge, "finish", malformed):self.failure()

    def test_cleanup_error_blocks_terminal_success(self):
        with patch.object(self.fixture.resource, "close", side_effect=RuntimeError("teardown")):
            result = self.failure(state="INTERRUPTED")
        self.assertTrue(result["cleanup_errors"])

    def test_stale_source_fd_is_never_success(self):
        os.close(self.fixture.resource._artifacts["summary"][0])
        self.failure(state="INTERRUPTED")

    def test_lost_lease_blocks_all_mutation(self):
        self.fixture.lease.active = False
        try:
            with self.assertRaises(d.TrainingRunError):self.coordinator.complete()
        finally:self.fixture.lease.active = True
        self.assertEqual(self.current(), self.run)
        self.assertFalse(self.journal())

    def test_cancellation_between_readback_and_terminal_wins_cas(self):
        original = self.coordinator._verify
        def cancel(receipt):
            result = original(receipt)
            self.store.request_cancel(self.run.run_id, expected_revision=self.run.revision)
            return result
        with patch.object(self.coordinator, "_verify", cancel):self.failure(state="CANCELLED")

    def test_timeout_after_seal_never_reports_success(self):
        original = self.bridge.finish
        def expire():
            result = original();self.coordinator.deadline = time.monotonic()-1;return result
        with patch.object(self.bridge, "finish", expire):self.failure()

    def test_lost_terminal_reply_reuses_existing_supervisor_readback(self):
        original = TrainingRunStore._terminal
        calls = []
        def lost(store, *args, **kwargs):
            result = original(store, *args, **kwargs)
            if kwargs["state"] == "SUCCEEDED":
                calls.append(result.revision);raise d.TrainingRunError("run_store_unavailable")
            return result
        with patch.object(TrainingRunStore, "_terminal", lost):result = self.coordinator.complete().to_dict()
        self.assertTrue(result["success"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(e["kind"] == "execution_terminal" for e in self.events()), 1)

    def test_failed_durable_write_preserves_seal_for_manual_reconciliation(self):
        with patch.object(TrainingRunStore, "_terminal", side_effect=d.TrainingRunError("run_store_unavailable")):
            result = self.coordinator.complete().to_dict()
        self.assertFalse(result["success"])
        self.assertTrue(result["requires_intervention"])
        self.assertEqual(self.current().state, "RUNNING")
        self.assertEqual(self.journal()[-1]["event"], "sealed")

    def test_secondary_persistence_error_is_distinct_from_cleanup(self):
        with patch.object(self.bridge, "_measure", side_effect=RuntimeError("primary measurement failure")), \
                patch.object(TrainingRunStore, "_terminal", side_effect=d.TrainingRunError("run_store_unavailable")):
            result = self.coordinator.complete().to_dict()
        self.assertFalse(result["success"])
        self.assertEqual(result["primary_error"]["type"], "RuntimeError")
        self.assertEqual(result["cleanup_errors"], [])
        self.assertEqual(result["reconciliation_error"]["code"], "run_store_unavailable")
        self.assertEqual(self.current(), self.run)

    def test_absent_worker_exit_is_not_inferred_from_revocation(self):
        with DurableFixture(self.root / "no-exit", observed_exit=None) as f:
            coordinator = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15)
            result = coordinator.complete().to_dict()
            self.assertFalse(result["success"])
            self.assertEqual(f.store.get(f.run.run_id).state, "INTERRUPTED")
            self.assertIsNone(f.store.get(f.run.run_id).to_dict()["launch"]["process_exit"])
            self.assertEqual(list((f.workspace._directory.path / "artifacts").iterdir()), [])
            self.assertFalse((f.workspace._directory.path / "config" / ".broker.jsonl").exists())

    def test_nonzero_worker_exit_is_not_rewritten(self):
        with DurableFixture(self.root / "nonzero", observed_exit=-9) as f:
            coordinator = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15)
            result = coordinator.complete().to_dict()
            self.assertFalse(result["success"])
            self.assertEqual(f.store.get(f.run.run_id).to_dict()["launch"]["process_exit"]["exit_code"], -9)
            self.assertEqual(list((f.workspace._directory.path / "artifacts").iterdir()), [])
            self.assertFalse((f.workspace._directory.path / "config" / ".broker.jsonl").exists())

    def test_same_workspace_cannot_reopen_unsealed_partial_commit(self):
        with self.fault_at("commit", after=True):self.failure()
        with self.assertRaises(d.TrainingRunError):
            finalization.prepare_synthetic(self.store, self.bridge, deadline=time.monotonic()+15)
        self.assertEqual(len([r for r in self.journal() if r["event"] == "committed"]), 1)

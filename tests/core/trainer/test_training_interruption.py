"""R24.3: authenticated epoch-boundary checkpoints are not completion evidence."""
import copy
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

from core.trainer import training_run as d, training_executor_protocol as p
from tests.core.trainer.test_provider_execution import bootstrap, admitted, provider_header
from tests.core.trainer.test_training_run import STAMP, NONCE, CONTROLLER, IDENTITY, WORKER


def running():
    from core.trainer.training_capacity import LOCAL_RESEARCH_RECIPE
    header = provider_header()
    header["submission"] = {"submission_id": "55555555555545558555555555555555",
        "intent_sha256": "b"*64, "publication_id": "c"*64, "retry_of": None}
    header["submission_admission"] = {"schema_version": 1, "profile": "trusted-local-v1",
        "device": "cpu", "recipe": LOCAL_RESEARCH_RECIPE, "manifest_sha256": "d"*64}
    run = d._initial(header)
    for kind, value in (
        ("launch_claimed", {"nonce": NONCE, "controller_id": CONTROLLER}),
        ("runtime_registered", {"runtime_identity": IDENTITY}),
        ("worker_ready", {"worker_identity": WORKER}),
        ("worker_admitted", {}),
        ("progress_updated", {"progress": d.ProviderProgress(1, 10).to_dict()}),
    ):
        run = d._reduce(run, kind, value, STAMP)
    return run


def fact(epoch=1, raw=b"native checkpoint"):
    return {"phase_epoch": epoch, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class RecoveryTests(unittest.TestCase):
    def test_checkpoint_commit_is_not_progress_or_terminal_and_is_monotonic(self):
        run = running()
        commit = {"recovery_checkpoint": fact()}
        saved = d._reduce(run, "recovery_checkpoint_committed", commit, STAMP)
        self.assertEqual(saved.to_dict()["launch"]["recovery_checkpoint"], fact())
        self.assertEqual(saved.to_dict()["progress"], run.to_dict()["progress"])
        self.assertEqual(saved.state, "RUNNING")
        self.assertEqual(d._reduce(saved, "recovery_checkpoint_committed", commit, STAMP), saved)
        for wrong in (fact(2), fact(1, b"other"), fact(0)):
            with self.assertRaises(d.TrainingRunError):
                d._reduce(saved, "recovery_checkpoint_committed", {"recovery_checkpoint": wrong}, STAMP)
        cancelled = d._reduce(saved, "cancel_requested", {}, STAMP)
        with self.assertRaises(d.TrainingRunError):
            d._reduce(cancelled, "recovery_checkpoint_committed", {"recovery_checkpoint": fact(2)}, STAMP)

    def test_custody_is_exact_and_previous_checkpoint_survives_partial_copy(self):
        from core.trainer import training_runtime as runtime
        from core.trainer.training_interruption import copy_checkpoint, read_checkpoint, filename

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "stage").mkdir()
            (root / "cache").mkdir()
            raw = b"native checkpoint"
            (root / "stage" / "last.pt").write_bytes(raw)
            with runtime._pin(root) as directory, directory.child("stage") as stage, directory.child("cache") as cache:
                copy_checkpoint(stage, cache, fact(), limit=100)
                self.assertEqual(read_checkpoint(cache, fact(), limit=100), raw)
                (root / "stage" / "last.pt").write_bytes(b"partial")
                with self.assertRaises(d.TrainingRunError):
                    copy_checkpoint(stage, cache, fact(2), limit=100)
                self.assertEqual(read_checkpoint(cache, fact(), limit=100), raw)
                (root / "cache" / filename(fact())).write_bytes(b"modified bytes")
                with self.assertRaises(d.TrainingRunError):
                    read_checkpoint(cache, fact(), limit=100)

    def test_nonlocal_protocol_rejects_recovery_message(self):
        protocol = p.ProviderProtocol(bootstrap())
        admitted(protocol)
        protocol.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        with self.assertRaises(d.TrainingRunError):
            protocol.encode(p.WORKER, "recovery_checkpoint", fact())

    def test_negotiated_checkpoint_requires_exact_ack_and_advances_monotonically(self):
        from core.trainer.training_capacity import (LOCAL_RESEARCH_RECIPE,
            PRODUCTION_STAGING_INODES, production_envelope, retained_staging_bytes)

        def session():
            value = bootstrap()
            request = value.request()
            request["execution"] = {
                "execution_profile": "trusted-local-v1",
                "recipe_profile": LOCAL_RESEARCH_RECIPE,
                "artifact_policy": {"schema_version": 5, "roles": {"resume": 100}},
                "model": {"resource_name": "yolov8n.pt"},
                "producer_staging": {"schema_version": 1,
                    "capacity_bytes": retained_staging_bytes(production_envelope("yolov8n.pt"), resume=True),
                    "inode_limit": PRODUCTION_STAGING_INODES},
            }
            request["trusted_stage"] = {"path": "fixture", "identity": IDENTITY}
            request["recovery_enabled"] = True
            protocol = p.ProviderProtocol(p.ProviderBootstrap.create(**request["binding"], request=request))
            admitted(protocol)
            protocol.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
            return protocol

        protocol = session()
        protocol.encode(p.WORKER, "recovery_checkpoint", fact())
        protocol.encode(p.CONTROLLER, "recovery_ack", fact())
        protocol.encode(p.WORKER, "progress", {"completed": 2, "total": 10})
        protocol.encode(p.WORKER, "recovery_checkpoint", fact(2))
        protocol.encode(p.CONTROLLER, "recovery_ack", fact(2))

        for direction, kind, value in (
            (p.CONTROLLER, "recovery_ack", fact()),
            (p.WORKER, "recovery_checkpoint", fact(2)),
            (p.WORKER, "recovery_checkpoint", fact(raw=b"x"*101)),
        ):
            with self.subTest(kind=kind, value=value), self.assertRaises(d.TrainingRunError):
                session().encode(direction, kind, value)
        for direction, kind, value in (
            (p.CONTROLLER, "recovery_ack", fact(raw=b"wrong")),
            (p.WORKER, "progress", {"completed": 2, "total": 10}),
        ):
            protocol = session()
            protocol.encode(p.WORKER, "recovery_checkpoint", fact())
            with self.subTest(kind=kind), self.assertRaises(d.TrainingRunError):
                protocol.encode(direction, kind, value)

    def test_recovery_eligibility_is_distinct_from_checkpoint_presence(self):
        from core.trainer.training_interruption import eligible, recovery_id
        saved = d._reduce(running(), "recovery_checkpoint_committed",
                          {"recovery_checkpoint": fact()}, STAMP).to_dict()
        self.assertFalse(eligible(saved))
        saved["state"] = "CANCELLED"
        self.assertFalse(eligible(saved))
        saved["launch"]["process_exit"] = {"exit_code": 1, "observed_at": STAMP}
        self.assertTrue(eligible(saved))
        token = recovery_id(saved)
        modified = copy.deepcopy(saved)
        modified["launch"]["recovery_checkpoint"]["sha256"] = "0"*64
        self.assertNotEqual(recovery_id(modified), token)
        saved["state"] = "INTERRUPTED"
        saved["error"] = {"code": "cancellation_requires_intervention"}
        self.assertFalse(eligible(saved))
        saved["state"] = "SUCCEEDED"
        self.assertFalse(eligible(saved))

    def test_interrupted_descriptor_requires_exact_remaining_epoch_target(self):
        from core.trainer import training_plan
        from tests.core.trainer.test_training_continuation import continuation_plan
        from tests.core.trainer.test_training_plan import rehash_plan
        wire = continuation_plan()
        source = wire["initialization"]
        source["source_recovery_sha256"] = source.pop("source_output_sha256")
        source["source_target_epoch"] = 13
        wire = rehash_plan(wire)
        self.assertEqual(training_plan.training_plan_from_dict(wire).to_dict(), wire)
        for target in (12, 14, True):
            altered = copy.deepcopy(wire)
            altered["initialization"]["source_target_epoch"] = target
            with self.subTest(target=target), self.assertRaises(training_plan.TrainingPlanError):
                training_plan.training_plan_from_dict(rehash_plan(altered))
        altered = copy.deepcopy(wire)
        altered["initialization"]["source_output_sha256"] = "b"*64
        with self.assertRaises(training_plan.TrainingPlanError):
            training_plan.training_plan_from_dict(rehash_plan(altered))

    def test_windows_receipt_requires_unpublished_secret(self):
        from core.trainer.training_recovery_watch import receipt_bytes, verify_receipt, watch_digest
        wire = running().to_dict()
        secret = "7"*64
        watch = {"method": "windows_job",
                 "secret_sha256": hashlib.sha256(bytes.fromhex(secret)).hexdigest(),
                 "receipt_identity": IDENTITY, "controller_identity": WORKER}
        wire["launch"]["recovery_watch"] = watch
        receipt = receipt_bytes(wire, secret)
        self.assertTrue(verify_receipt(wire, receipt))
        for invalid in (b"", receipt[:-1], d._canonical({"schema_version": 1,
                "method": "windows_job_empty", "watch_sha256": watch_digest(wire),
                "secret": "8"*64})):
            self.assertFalse(verify_receipt(wire, invalid))
        changed = copy.deepcopy(wire)
        changed["launch"]["nonce"] = "99999999999949998999999999999999"
        self.assertFalse(verify_receipt(changed, receipt))

    def test_crash_reconciliation_commits_distinct_cessation_not_exit_code(self):
        from core.trainer.training_recovery_watch import watch_digest
        from core.trainer.training_interruption import eligible, recovery_id
        run = running()
        # A watcher is bound before admission; a legacy running run cannot add one.
        watch = {"method": "windows_job", "secret_sha256": "6"*64,
                 "receipt_identity": IDENTITY, "controller_identity": WORKER}
        with self.assertRaises(d.TrainingRunError):
            d._reduce(run, "recovery_watch_registered", {"watch": watch}, STAMP)
        wire = run.to_dict()
        header = {key: wire[key] for key in d.header_fields(wire)}
        run = d._initial(header)
        for kind, value in (
            ("launch_claimed", {"nonce": NONCE, "controller_id": CONTROLLER}),
            ("runtime_registered", {"runtime_identity": IDENTITY}),
            ("worker_ready", {"worker_identity": WORKER}),
            ("recovery_watch_registered", {"watch": watch}),
            ("worker_admitted", {}),
            ("progress_updated", {"progress": d.ProviderProgress(1, 10).to_dict()}),
            ("recovery_checkpoint_committed", {"recovery_checkpoint": fact()}),
        ):
            run = d._reduce(run, kind, value, STAMP)
        source = run.to_dict()
        proof = {"watch_sha256": watch_digest(source), "recovery_sha256": recovery_id(source)}
        for key in proof:
            wrong = {**proof, key: "0"*64}
            with self.assertRaises(d.TrainingRunError):
                d._reduce(run, "recovery_cessation_observed", wrong, STAMP)
        result = d._reduce(run, "recovery_cessation_observed", proof, STAMP)
        self.assertEqual(result.state, "INTERRUPTED")
        self.assertEqual(result.to_dict()["error"], {"code": "worker_lost"})
        self.assertIsNone(result.to_dict()["result"])
        self.assertIsNone(result.to_dict()["launch"]["process_exit"])
        self.assertEqual(result.to_dict()["progress"], source["progress"])
        self.assertTrue(eligible(result.to_dict()))
        self.assertEqual(d._reduce(result, "recovery_cessation_observed", proof, STAMP), result)
        with self.assertRaises(d.TrainingRunError):
            d._reduce(result, "process_exit_observed",
                      {"process_exit": {"observed_at": STAMP, "exit_code": 0}}, STAMP)


    @unittest.skipUnless(sys.platform == "linux" and os.environ.get("CTL_QUALIFY_RECOVERY_CGROUP") == "1",
                         "requires real user systemd cgroups")
    def test_native_linux_cgroup_cessation(self):
        import subprocess
        from types import SimpleNamespace
        from core.trainer.training_gpu import WorkerScope
        from core.trainer.training_process_linux import _identity
        from core.trainer.training_recovery_watch import _linux_watch, observe

        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", "import time; time.sleep(60)"])
        scope = WorkerScope()
        try:
            scope.attach(child.pid)
            wire = running().to_dict()
            wire["launch"]["worker_identity"] = _identity(child.pid)
            owner = SimpleNamespace(child=SimpleNamespace(_native=SimpleNamespace(scope=scope)))
            watch = _linux_watch(owner, wire)
            wire["launch"]["recovery_watch"] = watch
            run = SimpleNamespace(to_dict=lambda: wire)
            self.assertFalse(observe(None, run))
            # Stop only the creation-owned fixture scope, not a PID found on restart.
            scope.stop_and_verify()
            child.wait(timeout=10)
            self.assertTrue(observe(None, run))
            for key in ("cgroup_namespace", "mount_namespace"):
                previous = watch[key]
                watch[key] = "1" if previous != "1" else "2"
                try:
                    self.assertFalse(observe(None, run))
                finally:
                    watch[key] = previous
            print("LINUX_CGROUP_RECOVERY_VERIFIED", flush=True)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            scope.stop_and_verify()

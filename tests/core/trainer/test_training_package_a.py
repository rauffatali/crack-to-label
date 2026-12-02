"""Disposable Package A regressions for output interpretation and durable exit order."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from core.trainer import training_run as d, training_runtime as runtime
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_supervisor import TrainingRunSupervisor, _Cancelled
from models.ultralytics.train.staged_output import open_staged_output
from tests.core.trainer.test_training_run_finalization import DurableFixture, WORKER


FIXTURE_PARENT = None
LIMITS = {"checkpoint": 32, "metrics": 512, "summary": 256}


@unittest.skipUnless(sys.platform == "linux", "requires Linux descriptor-relative staging")
class OutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=FIXTURE_PARENT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "weights").mkdir()
        (self.root / "weights" / "last.pt").write_bytes(b"opaque last")
        (self.root / "args.yaml").write_bytes(b"synthetic: true\n")
        (self.root / "results.csv").write_text("epoch, train/loss\n1,0.25\n2,0.125\n")

    def staged(self, pin, **kwargs):
        return open_staged_output(pin, epochs=2, role_limits={**LIMITS, **kwargs})

    def test_pins_explicit_best_then_last_and_maps_csv(self):
        with runtime._pin(self.root) as pin:
            for name in ("last.pt", "best.pt"):
                if name == "best.pt":
                    (self.root / "weights" / name).write_bytes(b"opaque best")
                with self.staged(pin) as result:
                    self.assertEqual(result.checkpoint_name, name)
                    self.assertEqual(os.read(result.checkpoint_fd, 32),
                                     (self.root / "weights" / name).read_bytes())
                    self.assertEqual(json.loads(result.summary)["completed_epochs"], 2)
                    self.assertEqual([json.loads(line)["epoch"] for line in result.metrics.splitlines()], [1, 2])

    def test_unexpected_artifacts_and_aliases_are_rejected(self):
        extra = self.root / "weights" / "epoch0.pt"
        with runtime._pin(self.root) as pin:
            extra.touch()
            with self.assertRaises(d.TrainingRunError), self.staged(pin):
                self.fail("periodic checkpoint accepted")
            extra.unlink()
            best = self.root / "weights" / "best.pt"
            for alias in (os.link, os.symlink):
                alias(self.root / "weights" / "last.pt", best)
                with self.assertRaises(d.TrainingRunError), self.staged(pin):
                    self.fail("alias accepted")
                best.unlink()

    def test_partial_metrics_and_capacity_overruns_fail(self):
        with runtime._pin(self.root) as pin:
            for limits in ({"checkpoint": 1}, {"metrics": 1}, {"summary": 1}):
                with self.assertRaises(d.TrainingRunError), self.staged(pin, **limits):
                    self.fail("capacity overrun accepted")
            for csv in ("epoch,loss\n1,0.5\n", "epoch,loss\n1,NaN\n2,0.2\n"):
                (self.root / "results.csv").write_text(csv)
                with self.assertRaises(d.TrainingRunError), self.staged(pin):
                    self.fail("incomplete or non-finite metrics accepted")

    def test_detects_mutation_before_releasing_pin(self):
        with runtime._pin(self.root) as pin:
            with self.assertRaises(d.TrainingRunError), self.staged(pin):
                (self.root / "weights" / "last.pt").write_bytes(b"changed")


class DurableExitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=FIXTURE_PARENT)
        self.addCleanup(tmp.cleanup)
        self.fixture = DurableFixture(Path(tmp.name) / "fixture", observed_exit=None, prepare_staging=False)
        self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        f = self.fixture
        self.store, self.run = f.store, f.run
        self.credential = {**f.claim, "worker_identity": WORKER}
        self.result = {"kind": d.PROVIDER_KIND, "worker_protocol_version": 2,
                       "completed_epochs": 10, "request_sha256": f.request.sha256, "output_sha256": "b" * 64}
        self.supervisor = TrainingRunSupervisor(self.store)
        self.owner = SimpleNamespace(run_id=self.run.run_id, **{k: f.claim[k] for k in ("nonce",)},
            controller=f.claim["controller_id"], check_thread=Mock(), shutdown=threading.Event(),
            child=Mock(), stop=Mock(return_value=0), broker=Mock(sealed=True), workspace=Mock(), request=f.request)
        self.owner.child._provider_result.return_value = self.result
        self.owner.workspace.output_digest.return_value = self.result["output_sha256"]

    def reopen(self):
        return TrainingRunStore.open(project=self.fixture.project).get(self.run.run_id)

    def observe(self, **options):
        args = {"expected_revision": self.run.revision, "exit_code": 0, **self.credential, **options}
        return self.store._observe_exit(self.run.run_id, **args)

    def test_authentication_revision_and_duplicate_exit(self):
        for wrong in ({"nonce": "55555555555545558555555555555555"},
                      {"worker_identity": {**WORKER, "pid": 18}}, {"expected_revision": self.run.revision - 1}):
            with self.assertRaises(d.TrainingRunError):
                self.observe(**wrong)
        observed = self.observe()
        self.assertEqual(self.observe(expected_revision=observed.revision), observed)
        with self.assertRaises(d.TrainingRunError):
            self.observe(expected_revision=observed.revision, exit_code=9)
        self.assertEqual(self.reopen().state, "RUNNING")

    def test_success_has_exit_before_terminal_in_replayed_history(self):
        self.assertEqual(self.supervisor._provider_result(self.owner).state, "SUCCEEDED")
        self.assertEqual(self.reopen().to_dict()["launch"]["process_exit"]["exit_code"], 0)
        events = self.store.events(self.run.run_id)
        self.assertEqual([e.to_dict()["kind"] for e in events][-2:],
                         ["process_exit_observed", "execution_terminal"])

    def test_interrupted_terminal_write_leaves_running_with_exit(self):
        with patch.object(TrainingRunStore, "_terminal", side_effect=RuntimeError("interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                self.supervisor._provider_result(self.owner)
        run = self.reopen()
        self.assertEqual(run.state, "RUNNING")
        self.assertEqual(run.to_dict()["launch"]["process_exit"]["exit_code"], 0)

    def test_cancel_after_exit_wins(self):
        original = self.supervisor._exit

        def observe_and_cancel(*args):
            run = original(*args)
            self.store.request_cancel(run.run_id, expected_revision=run.revision)
            return run

        with patch.object(self.supervisor, "_exit", side_effect=observe_and_cancel):
            with self.assertRaises(_Cancelled):
                self.supervisor._provider_result(self.owner)
        self.assertEqual(self.reopen().state, "CANCEL_REQUESTED")

    def test_corrupt_broker_output_and_nonzero_exit_block_success(self):
        self.owner.broker._current.side_effect = d.TrainingRunError("cancellation_requires_intervention")
        with self.assertRaises(d.TrainingRunError):
            self.supervisor._provider_result(self.owner)
        self.assertEqual(self.reopen(), self.run)
        observed = self.observe(exit_code=9)
        with self.assertRaises(d.TrainingRunError):
            self.store._terminal(observed.run_id, expected_revision=observed.revision,
                                 state="SUCCEEDED", result=self.result, **self.credential)
        self.assertEqual(self.reopen(), observed)


class DurableFixtureCleanupTests(unittest.TestCase):
    def test_setup_failure_unwinds_pins_before_temporary_directory_cleanup(self):
        with tempfile.TemporaryDirectory(dir=FIXTURE_PARENT) as tmp:
            fixture = DurableFixture(Path(tmp) / "fixture", prepare_staging=False)
            release = Mock()
            fixture.stack.callback(release)
            try:
                with patch.object(TrainingRunStore, "_worker_ready", side_effect=ValueError("test setup failed")):
                    with self.assertRaisesRegex(ValueError, "test setup failed"):
                        with fixture:
                            self.fail("failed setup entered the fixture")
                release.assert_called_once_with()
            finally:
                fixture.stack.close()
        self.assertFalse(Path(tmp).exists())


@unittest.skipUnless(sys.platform == "linux", "requires Linux pidfd ownership")
class NativeExitTest(unittest.TestCase):
    def test_owned_linux_child_exit_is_persisted_with_its_birth_identity(self):
        from core.trainer import training_process_linux as linux

        with tempfile.TemporaryDirectory(dir=FIXTURE_PARENT) as tmp:
            with subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                   "import sys; raise SystemExit(0 if sys.stdin.buffer.read(1) == b'x' else 2)"],
                                  stdin=subprocess.PIPE) as child:
                try:
                    worker = linux._identity(child.pid)
                    fd = linux._open_verified(worker)
                    try:
                        with DurableFixture(Path(tmp) / "fixture", observed_exit=None, prepare_staging=False,
                                            worker_identity=worker) as f:
                            child.stdin.write(b"x")
                            child.stdin.close()
                            poll = select.poll()
                            poll.register(fd, select.POLLIN)
                            self.assertTrue(poll.poll(3000))
                            code = child.wait(timeout=3)
                            self.assertEqual(code, 0)
                            observed = f.store._observe_exit(f.run.run_id, expected_revision=f.run.revision,
                                worker_identity=worker, exit_code=code, **f.claim)
                            self.assertEqual(observed.state, "RUNNING")
                            persisted = TrainingRunStore.open(project=f.project).get(f.run.run_id)
                            self.assertEqual(persisted.to_dict()["launch"]["worker_identity"], worker)
                            self.assertEqual(persisted.to_dict()["launch"]["process_exit"]["exit_code"], 0)
                    finally:
                        os.close(fd)
                finally:
                    if child.poll() is None:
                        child.stdin.close()
                        child.wait(timeout=3)


@unittest.skipUnless(sys.platform == "linux", "requires native Linux mount and pidfd support")
class NamespaceOwnerTests(unittest.TestCase):
    def test_namespace_lifetime_uses_runtime_budget_after_startup(self):
        import time
        from core.trainer.training_namespace_owner import _NamespaceMount
        from core.trainer.training_process_linux import _alive

        with _NamespaceMount(b"d" * 32, time.monotonic() + 1, runtime_seconds=5) as owner:
            time.sleep(1.05)
            self.assertTrue(_alive(owner.process.pidfd))
            self.assertTrue(_alive(owner.init_pidfd))

    def test_namespace_slot_excludes_an_independent_process_until_mount_cleanup(self):
        import time
        from core.trainer.training_namespace_owner import _NamespaceMount

        source = """
import sys, time
sys.path.insert(0, sys.argv[1])
from core.trainer import training_run as d
from core.trainer.training_namespace_owner import _NamespaceMount
try:
    with _NamespaceMount(b'q' * 32, time.monotonic() + 5):
        pass
except d.TrainingRunError as error:
    raise SystemExit(17 if error.code == 'provider_quota_exceeded' else 19)
"""
        child = [sys.executable, "-I", "-S", "-B", "-c", source, str(Path(__file__).resolve().parents[3])]
        with _NamespaceMount(b"c" * 32, time.monotonic() + 5) as owner:
            self.assertEqual(subprocess.run(child, timeout=8).returncode, 17)
            owner.revoke()
            self.assertEqual(subprocess.run(child, timeout=8).returncode, 17)
        self.assertEqual(subprocess.run(child, timeout=8).returncode, 0)

    def test_owner_death_revokes_namespace_init_and_fails_closed(self):
        import signal
        import time
        from core.trainer.training_namespace_owner import _NamespaceMount
        from core.trainer.training_process_linux import _alive

        observed_init = None
        try:
            with self.assertRaises(d.TrainingRunError) as error, _NamespaceMount(
                    b"x" * 32, time.monotonic() + 8) as owner:
                observed_init = os.dup(owner.init_pidfd)
                self.assertTrue(_alive(observed_init))
                signal.pidfd_send_signal(owner.process.pidfd, signal.SIGKILL)
            self.assertEqual(error.exception.code, "cancellation_requires_intervention")
            self.assertFalse(_alive(observed_init))
            self.assertIsNone(owner.mount_fd)
            self.assertIsNone(owner.init_pidfd)
        finally:
            if observed_init is not None:
                os.close(observed_init)

    def test_rejected_descriptor_handoffs_close_every_received_descriptor(self):
        import array
        import socket
        from core.trainer.training_namespace_owner import _receive_mount

        with tempfile.TemporaryDirectory(dir=FIXTURE_PARENT) as name:
            foreign = os.open(name, os.O_DIRECTORY | os.O_PATH | os.O_CLOEXEC)
            try:
                for count, pid in ((1, os.getpid()), (2, os.getpid()), (1, os.getpid() + 1)):
                    receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                    with receiver, sender:
                        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
                        before = set(os.listdir("/proc/self/fd"))
                        challenge = b"q" * 32
                        sender.sendmsg([challenge], [(socket.SOL_SOCKET, socket.SCM_RIGHTS,
                                                     array.array("i", [foreign] * count))])
                        with self.assertRaises(d.TrainingRunError) as error:
                            _receive_mount(receiver, (pid, os.geteuid(), os.getegid()), challenge)
                        self.assertEqual(error.exception.code, "ownership_unverified")
                        self.assertEqual(set(os.listdir("/proc/self/fd")), before)
            finally:
                os.close(foreign)

    def test_namespace_allocation_requires_a_live_exact_runtime_and_cannot_replay(self):
        import time
        from core.trainer.training_capacity import PRODUCTION_ROLE_CEILINGS
        from core.trainer.training_namespace_owner import hold_production_namespace
        from core.trainer.training_workspace import ExecutionRequest
        from tests.core.trainer.test_training_staging_seal import request_and_run

        base, _ = request_and_run()
        execution = base.to_dict()
        execution["artifact_policy"].update(schema_version=3, roles=PRODUCTION_ROLE_CEILINGS,
                                            aggregate_bytes=sum(PRODUCTION_ROLE_CEILINGS.values()))
        execution["producer_staging"].update(capacity_bytes=256 * 1024**2, inode_limit=256)
        request = ExecutionRequest(d._canonical(execution), base.inputs)
        with tempfile.TemporaryDirectory(dir=FIXTURE_PARENT) as name:
            with DurableFixture(Path(name) / "fixture", request=request, start_worker=False) as fixture:
                args = (request, fixture.run, fixture.workspace)
                with patch("core.trainer.training_namespace_owner._check_free_capacity",
                           side_effect=d.TrainingRunError("provider_quota_exceeded")):
                    with self.assertRaises(d.TrainingRunError) as error, hold_production_namespace(
                            *args, deadline=time.monotonic() + 8):
                        self.fail("overcommitted capacity acquired")
                    self.assertEqual(error.exception.code, "provider_quota_exceeded")
                with hold_production_namespace(*args, deadline=time.monotonic() + 8) as owner:
                    self.assertIsNotNone(owner.mount_fd)
                    self.assertEqual(fixture.store.get(fixture.run.run_id), fixture.run)
                with self.assertRaises(d.TrainingRunError) as error, hold_production_namespace(
                        *args, deadline=time.monotonic() + 8):
                    self.fail("replayed capacity acquired")
                self.assertEqual(error.exception.code, "run_conflict")

    def test_creation_owned_helper_returns_detached_quota_without_changing_caller(self):
        import errno
        import time
        from core.trainer.training_namespace_owner import _NamespaceMount

        namespaces = ("user", "mnt", "pid_for_children")
        before = tuple(os.readlink(f"/proc/self/ns/{name}") for name in namespaces)
        with _NamespaceMount(b"t" * 32, time.monotonic() + 8) as owner:
            fd, pidfd = owner.mount_fd, owner.process.pidfd
            namespace_init = owner.init_pidfd
            with self.assertRaises(d.TrainingRunError):
                owner.retained_mount()
            self.assertNotEqual(owner.process.pid, os.getpid())
            self.assertEqual(tuple(os.readlink(f"/proc/self/ns/{name}") for name in namespaces), before)
            info = os.fstatvfs(fd)
            self.assertEqual(info.f_frsize * info.f_blocks, 256 * 1024**2)
            self.assertEqual(info.f_files, 256)
            writable = os.open("byte-quota", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
            try:
                os.posix_fallocate(writable, 0, info.f_frsize * info.f_blocks)
                with self.assertRaises(OSError) as exc:
                    os.posix_fallocate(writable, info.f_frsize * info.f_blocks, info.f_frsize)
                self.assertEqual(exc.exception.errno, errno.ENOSPC)
            finally:
                os.close(writable)
                os.unlink("byte-quota", dir_fd=fd)
            for n in range(info.f_ffree):
                os.close(os.open(f"owned-{n}", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd))
            with self.assertRaises(OSError) as exc:
                os.open("one-too-many", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
            self.assertEqual(exc.exception.errno, errno.ENOSPC)
            os.unlink("owned-0", dir_fd=fd)
            artifact = os.open("artifact", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
            try:
                os.write(artifact, b"retained staging")
            finally:
                os.close(artifact)
            owner.revoke()
            artifact = os.open("artifact", os.O_RDONLY, dir_fd=owner.retained_mount())
            try:
                self.assertEqual(os.read(artifact, 64), b"retained staging")
            finally:
                os.close(artifact)
        self.assertEqual(owner.process.returncode, 0)
        for descriptor in (fd, pidfd, namespace_init):
            with self.assertRaises(OSError) as exc:
                os.fstat(descriptor)
            self.assertEqual(exc.exception.errno, errno.EBADF)


@unittest.skipUnless(sys.platform == "linux", "requires Linux descriptor-relative staging")
class RetainedTransferTests(unittest.TestCase):
    def test_framework_tree_seals_one_mebibyte_without_worker_chunks(self):
        import hashlib
        import time
        from core.trainer import training_run_finalization as finalization
        from core.trainer.training_output_broker import OutputBroker
        from tests.core.trainer.test_training_capacity import APPROVAL, extended_request
        from tests.core.trainer.test_training_staging_seal import simulated_resource

        role_limits = {**APPROVAL["roles"], "checkpoint": 1048576}
        base = extended_request()
        wire = base.to_dict()
        wire["artifact_policy"]["roles"] = role_limits
        wire["artifact_policy"]["aggregate_bytes"] = sum(role_limits.values())
        request = type(base)(d._canonical(wire), base.inputs)
        approved = {**APPROVAL, "roles": role_limits, "aggregate_bytes": sum(role_limits.values())}
        with tempfile.TemporaryDirectory(dir=FIXTURE_PARENT) as tmp:
            with DurableFixture(Path(tmp) / "run", request=request, approved_capacity=approved,
                                prepare_staging=False) as f:
                f.resource = simulated_resource(f.root, request)
                f.resource._capacity = f.capacity
                with patch("core.trainer.training_producer_staging.disposable_test_resource", return_value=f.resource):
                    f.bridge.create_staging(f.root, framework_output=True)
                tree = f.resource.path / "framework"
                (tree / "weights").mkdir()
                (tree / "args.yaml").write_text("fixture: true\n")
                (tree / "results.csv").write_text("epoch,loss\n" + "".join(f"{i},0.25\n" for i in range(1, 11)))
                source = tree / "weights" / "last.pt"
                block = bytes(range(256)) * 256
                with source.open("wb") as output:
                    for _ in range(16):
                        output.write(block)
                original = OutputBroker.accept
                operations = []

                def record(broker, payload):
                    operations.append(payload["operation"])
                    return original(broker, payload)

                started = time.monotonic()
                with patch.object(OutputBroker, "accept", record):
                    outcome = finalization.prepare_synthetic(
                        f.store, f.bridge, deadline=started + 15).complete().to_dict()
                elapsed = time.monotonic() - started
                self.assertTrue(outcome["success"], outcome)
                self.assertEqual(operations, ["begin", "commit", "begin", "chunk", "commit",
                                              "begin", "chunk", "commit", "seal"])
                checkpoint = next(a for a in outcome["verified_seal"]["artifacts"] if a["role"] == "checkpoint")
                self.assertEqual(checkpoint["byte_count"], 1048576)
                self.assertEqual(checkpoint["sha256"], hashlib.sha256(block * 16).hexdigest())
                print(json.dumps({"fixture_checkpoint_bytes": checkpoint["byte_count"],
                                  "sha256": checkpoint["sha256"], "elapsed_seconds": elapsed}))

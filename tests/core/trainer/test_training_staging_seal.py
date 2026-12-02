"""Bridge contracts with real broker/filesystem I/O and simulated writer lifetimes."""

from contextlib import ExitStack
import hashlib
import os
import sys
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.trainer import training_run as d, training_workspace as w, training_runtime as runtime
from core.trainer import training_producer_staging as staging, training_staging_seal as seal
from core.trainer.training_output_broker import OutputBroker, requires_intervention
from models.ultralytics.train import model_support
from tests.models.ultralytics.train.test_worker_invocation_plan import request_for


FIXTURE_PARENT = None
PAYLOADS = {"summary": b'{"status":"synthetic"}\n',
            "metrics": b'{"epoch":1,"loss":0.5}\n',
            "checkpoint": b'opaque synthetic checkpoint\n'}


def request_and_run():
    base = request_for(model_support.enumerate_ultralytics_model_targets()[0])
    value = base.to_dict()
    value["producer_staging"] = {"schema_version": 1, "capacity_bytes": 2097152, "inode_limit": 32}
    value["artifact_policy"] = {"schema_version": 1,
        "roles": {role: limit for role, _, limit in w.ARTIFACT_ROLES}, "aggregate_bytes": 606208,
        "max_artifacts": 3, "required_roles": ["checkpoint", "metrics", "summary"],
        "checkpoint_selection": "opaque_bytes", "binding": {
            "plan_digest": value["plan"]["plan_digest"], "publication_id": value["publication_id"],
            "manifest_sha256": value["manifest_sha256"],
            "checkpoint_sha256": value["plan"]["checkpoint_identity"]["sha256"]}}
    request = w.ExecutionRequest(d._canonical(value), base.inputs)
    header = {"schema_version": 1, "run_id": "11111111111141118111111111111111",
              "store_id": "22222222222242228222222222222222", "scope_id": "a" * 64,
              "created_at": "2026-10-16T00:00:00.000000Z", "plan": value["plan"],
              "executor_identity": d.provider_executor(request.sha256), "execution_kind": d.PROVIDER_KIND}
    run = d._initial(header)
    stamp = header["created_at"]
    for event, payload in (
        ("launch_claimed", {"nonce": "33333333333343338333333333333333",
                            "controller_id": "44444444444444448444444444444444"}),
        ("runtime_registered", {"runtime_identity": {"platform": "linux", "device": "1", "inode": "2"}}),
        ("worker_ready", {"worker_identity": {"platform": "linux", "pid": 17, "start_ticks": "123",
                                              "boot_id": "11111111-1111-4111-8111-111111111111"}}),
        ("worker_admitted", {}),
        ("progress_updated", {"progress": d.ProviderProgress(10, 10).to_dict()})):
        run = d._reduce(run, event, payload, stamp)
    return request, run


class Fixture:
    """Synthetic server run authority; production Directory/Workspace/broker stay real."""
    def __init__(self, root, request=None, run=None):
        self.stack = ExitStack()
        self.request, self.run = (request, run) if request is not None else request_and_run()
        self.root = Path(root)

    def __enter__(self):
        self.root.mkdir(mode=0o700)
        directory = self.stack.enter_context(runtime._pin(self.root))
        wire = self.run.to_dict()
        binding = {"store_id": wire["store_id"], "scope_id": wire["scope_id"], "run_id": wire["run_id"],
                   "launch_nonce": wire["launch"]["nonce"], "controller_id": wire["launch"]["controller_id"]}
        def get(run_id):
            if run_id != self.run.run_id:
                d._fail("run_not_found")
            return self.run
        authority = SimpleNamespace(_binding=binding, request_sha256=self.request.sha256,
                                    _check=directory.check, _store=SimpleNamespace(get=get))
        marker = d._canonical({"schema_version": 1, **binding, "request_sha256": self.request.sha256,
                              "identity": directory.identity, "charge": w.MAX_BYTES})
        w._write(directory, "owner.json", marker)
        for name in w.DIRECTORIES:
            with directory.child(name, create=True) as child:
                if name == "inputs":
                    for leaf, value in self.request.inputs:
                        w._write(child, leaf, value)
        self.workspace = w.Workspace(w._TOKEN, authority, directory, marker, self.request.inputs)
        self.workspace.check()
        return self

    def __exit__(self, *error):
        self.stack.close()


def simulated_resource(parent, request):
    """Real held files; only namespace/writer termination is simulated in unit tests."""
    resource = object.__new__(staging._DisposableResource)
    resource.root = Path(parent) / "stage"
    resource.root.mkdir(mode=0o700)
    resource.path = resource.root / "quota"
    resource.path.mkdir(mode=0o700)
    resource._owner, resource._closed = os.getpid(), False
    resource.request_sha256 = request.sha256
    resource.intent = staging.StagingIntent(2097152, 32)
    resource._directory_fd = os.open(resource.root, os.O_RDONLY | os.O_DIRECTORY)
    resource._mount_fd = os.open(resource.path, os.O_RDONLY | os.O_DIRECTORY)
    resource._root_identity = resource._identity(os.fstat(resource._directory_fd))
    resource._mount_identity = resource._identity(os.fstat(resource._mount_fd))
    resource._artifacts, resource._writers = {}, []
    resource._init_pid = resource._init_fd = None
    resource._family_admitted, resource._reaped, resource._revoked, resource._mounted = True, True, False, False
    resource.revoke = lambda: setattr(resource, "_revoked", True)
    resource._terminal = lambda fd, timeout: True
    return resource


@unittest.skipUnless(sys.platform == "linux", "synthetic Linux directory-descriptor staging fixture")
class StagingSealTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="seal-unit-", dir=FIXTURE_PARENT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        sentinel = self.root / "outside-canary"
        sentinel.write_bytes(b"preserve")
        self.addCleanup(lambda: self.assertEqual(sentinel.read_bytes(), b"preserve"))
        self.fixture = Fixture(self.root / "broker").__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.resource = simulated_resource(self.root, self.fixture.request)
        self.plan = seal.prepare(self.fixture.request, self.fixture.request.sha256,
                                 self.fixture.run, self.fixture.run.revision, self.fixture.workspace)
        with patch.object(staging, "disposable_test_resource", return_value=self.resource):
            self.plan.create_staging(self.root)
        self.addCleanup(self.force_close)
        for role, data in PAYLOADS.items():
            (self.resource.path / role).write_bytes(data)

    def force_close(self):
        if self.plan._broker is not None:
            self.plan._broker.close()
        if not self.resource._closed:
            self.resource.revoke = lambda: setattr(self.resource, "_revoked", True)
            for role, (fd, identity) in list(self.resource._artifacts.items()):
                try:
                    if self.resource._identity(os.fstat(fd)) != identity:
                        self.resource._artifacts.pop(role)
                except OSError:
                    self.resource._artifacts.pop(role)
            self.resource.close()

    def no_broker(self):
        self.assertFalse((self.fixture.root / "config" / ".broker.jsonl").exists())

    def test_real_broker_positive_and_independent_readback(self):
        receipt = self.plan.finish().to_dict()
        self.assertEqual(self.plan._state, "SEALED")
        self.assertTrue(self.resource._closed)
        for row in receipt["artifacts"]:
            actual = (self.fixture.root / "artifacts" / row["name"]).read_bytes()
            self.assertEqual(actual, PAYLOADS[row["role"]])
            self.assertEqual((len(actual), hashlib.sha256(actual).hexdigest()),
                             (row["byte_count"], row["sha256"]))
        names = [event["stage"] for event in self.plan.events]
        self.assertLess(names.index("writers_revoked"), names.index("broker_open"))
        self.assertLess(max(i for i, name in enumerate(names) if name == "source_verified"), names.index("broker_begin"))
        self.assertEqual(receipt["output_sha256"], self.fixture.workspace.output_digest())
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.assertEqual(self.fixture.run.state, "RUNNING")

    def test_policy_and_run_mismatch_rejected_before_storage_or_broker(self):
        for request, digest, run, revision in (
            (self.fixture.request, "f" * 64, self.fixture.run, self.fixture.run.revision),
            (self.fixture.request, self.fixture.request.sha256, self.fixture.run, 1)):
            with self.assertRaises(d.TrainingRunError):
                seal.prepare(request, digest, run, revision, self.fixture.workspace)
        original = self.fixture.workspace._runtime._binding
        self.fixture.workspace._runtime._binding = {**original, "run_id": "f" * 32}
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.fixture.workspace._runtime._binding = original
        self.no_broker()

    def test_unauthorized_caller_cannot_revoke_or_open_broker(self):
        owner = self.plan._owner
        self.plan._owner = (-1, threading.get_ident())
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.assertFalse(self.resource._revoked)
        self.plan._owner = owner
        self.no_broker()

    def test_missing_required_handle_mapping(self):
        self.plan._pins.pop("summary")
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_unknown_role_and_traversal_mapping(self):
        self.plan._pins["../escape"] = self.plan._pins["summary"]
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_duplicate_and_substituted_handle_mapping(self):
        self.plan._pins["summary"] = self.plan._pins["metrics"]
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_oversized_source_rejected_before_broker_reservation(self):
        (self.resource.path / "summary").write_bytes(b"x" * 16385)
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_cross_request_resource_is_rejected(self):
        self.resource.request_sha256 = "e" * 64
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_symlink_replacement_is_not_a_trusted_source(self):
        source = self.resource.path / "summary"
        source.unlink()
        source.symlink_to(self.resource.path / "metrics")
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_hardlink_alias_is_not_a_trusted_source(self):
        os.link(self.resource.path / "summary", self.resource.path / "alias")
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_writable_or_stale_descriptor_rejected(self):
        old, identity = self.resource._artifacts["summary"]
        writable = os.open(self.resource.path / "summary", os.O_WRONLY)
        self.plan._pins["summary"] = (writable, identity)
        self.resource._artifacts["summary"] = (writable, identity)
        self.resource._artifacts["retained-original"] = (old, identity)
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def test_failed_revocation_never_opens_broker(self):
        self.resource.revoke = lambda: (_ for _ in ()).throw(RuntimeError("writer alive"))
        with self.assertRaisesRegex(RuntimeError, "writer alive") as caught:
            self.plan.finish()
        self.assertTrue(caught.exception.__notes__)
        self.no_broker()

    def test_changed_retained_readback_never_opens_broker(self):
        original = self.resource.read_artifact
        count = [0]
        def read(role):
            count[0] += 1
            data = original(role)
            return data if count[0] <= 3 else data + b"!"
        self.resource.read_artifact = read
        with self.assertRaises(d.TrainingRunError):
            self.plan.finish()
        self.no_broker()

    def fail_broker(self, operation):
        original = OutputBroker.accept
        def accept(broker, payload):
            if payload["operation"] == operation:
                raise RuntimeError("injected broker " + operation + " failure")
            return original(broker, payload)
        with patch.object(OutputBroker, "accept", accept):
            with self.assertRaisesRegex(RuntimeError, operation + " failure"):
                self.plan.finish()
        self.assertEqual(self.plan._state, "FAILED")
        self.assertTrue(self.resource._closed)
        self.assertTrue(requires_intervention(self.fixture.workspace._directory, self.fixture.run))

    def test_broker_begin_failure(self):
        self.fail_broker("begin")

    def test_broker_chunk_failure(self):
        self.fail_broker("chunk")

    def test_broker_commit_failure(self):
        self.fail_broker("commit")

    def test_broker_seal_failure(self):
        self.fail_broker("seal")

    def test_stale_reused_fd_is_not_closed_as_owned_authority(self):
        fd, _ = self.resource._artifacts["summary"]
        os.close(fd)
        replacement = os.open(self.root / "other", os.O_RDONLY | os.O_CREAT, 0o600)
        if replacement != fd:
            os.dup2(replacement, fd)
            os.close(replacement)
        self.addCleanup(os.close, fd)
        with self.assertRaises(d.TrainingRunError) as caught:
            self.plan.finish()
        self.assertTrue(caught.exception.__notes__)
        os.fstat(fd)
        self.no_broker()

    def test_pre_revocation_measurement_has_no_broker_effect(self):
        with self.assertRaises(d.TrainingRunError):
            self.plan._measure()
        self.no_broker()

    def test_startup_failure_preserves_error_and_no_broker_effect(self):
        plan = seal.prepare(self.fixture.request, self.fixture.request.sha256,
                            self.fixture.run, self.fixture.run.revision, self.fixture.workspace)
        with patch.object(staging, "disposable_test_resource", side_effect=RuntimeError("startup")):
            with self.assertRaisesRegex(RuntimeError, "startup"):
                plan.create_staging(self.root)
        self.assertEqual(plan._state, "FAILED")
        self.no_broker()

    def test_sealed_readback_failure_never_returns_a_success_receipt(self):
        original = w._read
        def read(directory, name, limit):
            if (name == "summary.json" and self.plan._broker is not None
                    and self.plan._broker.sealed):
                return b"corrupt"
            return original(directory, name, limit)
        with patch.object(w, "_read", read):
            with self.assertRaises(d.TrainingRunError):
                self.plan.finish()
        self.assertEqual(self.plan._state, "FAILED")
        self.assertTrue(requires_intervention(self.fixture.workspace._directory, self.fixture.run))

    def test_cleanup_failure_blocks_success_receipt(self):
        original = self.resource.close
        self.resource.close = lambda: (_ for _ in ()).throw(RuntimeError("cleanup"))
        try:
            with self.assertRaisesRegex(RuntimeError, "cleanup") as caught:
                self.plan.finish()
            self.assertTrue(caught.exception.__notes__)
            self.assertEqual(self.plan._state, "FAILED")
        finally:
            self.resource.close = original

    def test_inconsistent_aggregate_policy_is_rejected_before_mutation(self):
        value = self.fixture.request.to_dict()
        value["artifact_policy"]["aggregate_bytes"] = 1
        altered = w.ExecutionRequest(d._canonical(value), self.fixture.request.inputs)
        with self.assertRaises(d.TrainingRunError):
            seal.prepare(altered, self.fixture.request.sha256, self.fixture.run,
                         self.fixture.run.revision, self.fixture.workspace)
        self.no_broker()

    def test_real_broker_protocol_rejects_false_hash(self):
        self.bad_protocol("hash")

    def test_real_broker_protocol_rejects_truncated_chunk(self):
        self.bad_protocol("short")

    def test_real_broker_protocol_rejects_extra_chunk(self):
        self.bad_protocol("extra")

    def test_real_broker_protocol_rejects_replay(self):
        self.bad_protocol("replay")

    def test_real_broker_protocol_rejects_unknown_role(self):
        self.bad_protocol("role")

    def test_real_broker_protocol_rejects_overreservation(self):
        self.bad_protocol("size")

    def test_real_broker_protocol_rejects_missing_mandatory_roles(self):
        self.bad_protocol("missing")

    def bad_protocol(self, case):
        request, run = self.fixture.request, self.fixture.run
        with OutputBroker(self.fixture.workspace, request, run, run.revision) as broker:
            payload = {"transaction": 1, "operation": "begin", "value": {
                "role": "summary", "byte_count": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
            with self.assertRaises(d.TrainingRunError):
                if case == "missing":
                    broker.accept({"transaction": 1, "operation": "seal", "value": {}})
                elif case in {"role", "size"}:
                    payload["value"]["role" if case == "role" else "byte_count"] = "../../escape" if case == "role" else 16385
                    broker.accept(payload)
                else:
                    if case == "hash":
                        payload["value"]["sha256"] = "f" * 64
                    broker.accept(payload)
                    if case == "replay":
                        broker.accept(payload)
                    else:
                        data = b"ab" if case == "short" else b"abcd" if case == "extra" else b"abc"
                        broker.accept({"transaction": 2, "operation": "chunk", "value": {"hex": data.hex()}})
                        broker.accept({"transaction": 3, "operation": "commit", "value": {}})
            self.assertFalse(broker.sealed)

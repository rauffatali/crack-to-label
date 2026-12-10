"""Provider facts and transcripts remain distinct from the exact probe contract."""

import copy
import unittest

from core.trainer import training_run as d
from core.trainer import training_executor_protocol as p
from tests.core.trainer.test_training_run import header, STAMP, NONCE, CONTROLLER, IDENTITY, WORKER


def provider_header():
    value = header()
    value["execution_kind"] = d.PROVIDER_KIND
    value["executor_identity"] = d.provider_executor("a" * 64)
    return value


def bootstrap():
    h = provider_header()
    binding = {"store_id": h["store_id"], "scope_id": h["scope_id"], "run_id": h["run_id"],
               "launch_nonce": NONCE, "controller_id": CONTROLLER}
    return p.ProviderBootstrap.create(**binding, request={"request_sha256": "a" * 64,
        "binding": binding, "epochs": 10, "duration_seconds": 60, "workspace": {}, "execution": {}})


def admitted(session):
    session.encode(p.WORKER, "ready", {"worker_identity": WORKER})
    session.encode(p.CONTROLLER, "admit", {"admission_revision": 5})
    session.encode(p.WORKER, "admitted_ack", {"admission_revision": 5})


def result():
    return {"kind": d.PROVIDER_KIND, "worker_protocol_version": 2, "completed_epochs": 10,
            "request_sha256": "a" * 64, "output_sha256": "b" * 64}


class ProviderWorkerTests(unittest.TestCase):
    def test_real_worker_refuses_before_request_inspection_or_callbacks(self):
        from unittest.mock import Mock
        from models.ultralytics.train.worker import execute

        request_inspections = 0

        class OpaqueRequest:
            __slots__ = ()

            def inspected(self, *args, **kwargs):
                nonlocal request_inspections
                request_inspections += 1
                raise AssertionError("request inspected")

            __getattribute__ = inspected
            __bool__ = inspected
            __len__ = inspected
            __iter__ = inspected
            __getitem__ = inspected
            __repr__ = inspected
            __str__ = inspected
            __eq__ = inspected
            __hash__ = inspected
            __dir__ = inspected

        progress = Mock(side_effect=AssertionError("progress called"))
        cancelled = Mock(side_effect=AssertionError("cancellation checked"))
        output = Mock(side_effect=AssertionError("output called"))

        with self.assertRaises(d.TrainingRunError) as caught:
            execute(OpaqueRequest(), progress, cancelled, output)

        self.assertIs(type(caught.exception), d.TrainingRunError)
        self.assertEqual(caught.exception.code, "provider_preflight_failed")
        self.assertEqual(request_inspections, 0)
        self.assertEqual(progress.call_count, 0)
        self.assertEqual(cancelled.call_count, 0)
        self.assertEqual(output.call_count, 0)


class ProviderDomainTests(unittest.TestCase):
    def test_truthful_provider_header_replay_and_terminal(self):
        run = d._initial(provider_header())
        self.assertEqual(run.to_dict()["progress"], d.ProviderProgress(0, 10).to_dict())
        for kind, payload in (("launch_claimed", {"nonce": NONCE, "controller_id": CONTROLLER}),
                              ("runtime_registered", {"runtime_identity": IDENTITY}),
                              ("worker_ready", {"worker_identity": WORKER}), ("worker_admitted", {})):
            run = d._reduce(run, kind, payload, STAMP)
        with self.assertRaises(d.TrainingRunError):
            d._reduce(run, "execution_terminal", {"state": "SUCCEEDED", "result": result(), "error": None}, STAMP)
        run = d._reduce(run, "progress_updated", {"progress": d.ProviderProgress(10, 10).to_dict()}, STAMP)
        terminal = {"state": "SUCCEEDED", "result": result(), "error": None}
        with self.assertRaises(d.TrainingRunError):
            d._reduce(run, "execution_terminal", terminal, STAMP)
        bad_exit = d._reduce(run, "process_exit_observed",
                             {"process_exit": {"exit_code": 1, "observed_at": STAMP}}, STAMP)
        with self.assertRaises(d.TrainingRunError):
            d._reduce(bad_exit, "execution_terminal", terminal, STAMP)
        run = d._reduce(run, "process_exit_observed",
                        {"process_exit": {"exit_code": 0, "observed_at": STAMP}}, STAMP)
        succeeded = d._reduce(run, "execution_terminal", {"state": "SUCCEEDED", "result": result(), "error": None}, STAMP)
        self.assertEqual(succeeded.to_dict()["result"], result())
        self.assertEqual(d.training_run_from_json(succeeded.to_json()), succeeded)
        for mutation in ({"kind": "contract_probe", "passed": True, "worker_protocol_version": 1},
                         {**result(), "request_sha256": "c" * 64}):
            with self.assertRaises(d.TrainingRunError):
                d._reduce(run, "execution_terminal", {"state": "SUCCEEDED", "result": mutation, "error": None}, STAMP)

    def test_probe_provider_progress_cannot_mix(self):
        for h, progress in ((header(), d.ProviderProgress(0, 10).to_dict()),
                            (provider_header(), d.TrainingRunProgress(completed=0).to_dict())):
            wire = d._initial(h).to_dict()
            wire["progress"] = progress
            with self.assertRaises(d.TrainingRunError):
                d.training_run_from_dict(wire)
        for completed, total in ((True, 1), (2, 1), (-1, 1), (0, 501), (0, 0)):
            with self.assertRaises(d.TrainingRunError):
                d.ProviderProgress(completed, total).to_dict()


class ProviderProtocolTests(unittest.TestCase):
    def test_worker_cannot_report_supervisor_deadlines(self):
        protocol = p.ProviderProtocol(bootstrap())
        admitted(protocol)
        for code in sorted(d.PROVIDER_FAILURES - d.WORKER_PROVIDER_FAILURES):
            with self.subTest(code=code), self.assertRaises(d.TrainingRunError) as failure:
                protocol.encode(p.WORKER, "failed", {"code": code})
            self.assertEqual(failure.exception.code, "worker_protocol_mismatch")
        self.assertTrue(protocol.encode(p.WORKER, "failed", {"code": "provider_execution_failed"}))

    def test_retained_completion_rejects_worker_artifacts_and_legacy_results(self):
        value = d._decode(bootstrap()._encoded)
        value["request"]["execution"] = {"artifact_policy": {"schema_version": 3},
                                          "model": {"resource_name": "yolov8n.pt"},
                                          "producer_staging": {"schema_version": 1, "capacity_bytes": 256 * 1024**2,
                                                               "inode_limit": 256}}
        value["request"]["duration_seconds"] = 7200
        authority = p.ProviderBootstrap.decode(d._canonical(value))
        too_long = copy.deepcopy(value)
        too_long["request"]["duration_seconds"] = 86401
        with self.assertRaises(d.TrainingRunError):
            p.ProviderBootstrap.decode(d._canonical(too_long))
        missing_stage = copy.deepcopy(value)
        del missing_stage["request"]["execution"]["producer_staging"]
        with self.assertRaises(d.TrainingRunError):
            p.ProviderBootstrap.decode(d._canonical(missing_stage))
        wrong_profile = copy.deepcopy(value)
        wrong_profile["request"]["execution"]["model"]["resource_name"] = "yolo26x-seg.pt"
        with self.assertRaises(d.TrainingRunError):
            p.ProviderBootstrap.decode(d._canonical(wrong_profile))
        sender, receiver = p.ProviderProtocol(authority), p.ProviderProtocol(authority)
        for direction, kind, payload in (
                (p.WORKER, "ready", {"worker_identity": WORKER}),
                (p.CONTROLLER, "admit", {"admission_revision": 5}),
                (p.WORKER, "admitted_ack", {"admission_revision": 5})):
            receiver.accept(direction, sender.encode(direction, kind, payload)[4:])
        completion = {"completed_epochs": 10, "request_sha256": "a" * 64}
        with self.assertRaises(d.TrainingRunError):
            sender.encode(p.WORKER, "staged_result", completion)
        receiver.accept(p.WORKER, sender.encode(p.WORKER, "progress", {"completed": 10, "total": 10})[4:])
        for kind, payload in (("output", {"transaction": 1, "operation": "begin", "value": {}}),
                              ("result", result()), ("staged_result", {**completion, "output_sha256": "b" * 64}),
                              ("staged_result", {**completion, "request_sha256": "c" * 64})):
            with self.assertRaises(d.TrainingRunError):
                sender.encode(p.WORKER, kind, payload)
        frame = sender.encode(p.WORKER, "staged_result", completion)
        self.assertEqual(receiver.accept(p.WORKER, frame[4:]), completion)
        sender.eof()
        receiver.eof()
        with self.assertRaises(d.TrainingRunError):
            receiver.accept(p.WORKER, frame[4:])
        legacy = p.ProviderProtocol(bootstrap())
        admitted(legacy)
        legacy.encode(p.WORKER, "progress", {"completed": 10, "total": 10})
        with self.assertRaises(d.TrainingRunError):
            legacy.encode(p.WORKER, "staged_result", completion)

    def test_retained_completion_still_requires_a_native_zero_exit(self):
        import time
        from unittest.mock import Mock
        from core.trainer import training_executor as executor

        value = d._decode(bootstrap()._encoded)
        value["request"]["execution"] = {"artifact_policy": {"schema_version": 3},
                                          "model": {"resource_name": "yolov8n.pt"},
                                          "producer_staging": {"schema_version": 1, "capacity_bytes": 256 * 1024**2,
                                                               "inode_limit": 256}}
        authority = p.ProviderBootstrap.decode(d._canonical(value))
        for exit_code in (0, 7):
            with self.subTest(exit_code=exit_code):
                native = Mock(identity=WORKER, closed=False, exit_code=exit_code)
                native.wait.side_effect = [TimeoutError("child still alive"), exit_code]
                native.close.side_effect = lambda: setattr(native, "closed", True)
                child = executor.OwnedChild(executor._TOKEN, native, authority)
                sender = p.ProviderProtocol(authority)
                admitted(child._protocol)
                admitted(sender)
                child._protocol.encode(p.WORKER, "progress", {"completed": 10, "total": 10})
                sender.encode(p.WORKER, "progress", {"completed": 10, "total": 10})
                completion = {"completed_epochs": 10, "request_sha256": "a" * 64}
                native.read.side_effect = [sender.encode(p.WORKER, "staged_result", completion), b""]
                observations = Mock()
                def complete():
                    return child._provider_result(deadline=time.monotonic() + 2, observe=observations, retained=True)
                if exit_code:
                    with self.assertRaises(d.TrainingRunError) as error:
                        complete()
                    self.assertEqual(error.exception.code, "worker_exit_nonzero")
                    native.close.assert_called_once()
                else:
                    self.assertEqual(complete(), completion)
                    child.close()
                self.assertGreaterEqual(native.wait.call_count, 2)
                self.assertGreaterEqual(observations.call_args_list.count((("poll", {}), {})), 4)

    def test_serial_output_binding_replay_ack_and_pending_cancel(self):
        session = p.ProviderProtocol(bootstrap())
        admitted(session)
        payload = {"transaction": 1, "operation": "begin", "value": {}}
        session.encode(p.WORKER, "output", payload)
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "output", {**payload, "transaction": 2})
        session.encode(p.CONTROLLER, "output_ack", {"transaction": 1, "output_sha256": None})
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "output", payload)
        session.encode(p.WORKER, "output", {"transaction": 2, "operation": "chunk", "value": {"hex": "01"}})
        session.encode(p.CONTROLLER, "cancel", {})
        session.encode(p.WORKER, "stopped", {})
        session.eof()

    def test_complete_authenticated_epoch_transcript_and_eof(self):
        authority = bootstrap()
        sender, receiver = p.ProviderProtocol(authority), p.ProviderProtocol(authority)
        decoder = p.FrameDecoder(provider=True)
        messages = [(p.WORKER, "ready", {"worker_identity": WORKER}),
                    (p.CONTROLLER, "admit", {"admission_revision": 5}),
                    (p.WORKER, "admitted_ack", {"admission_revision": 5})]
        messages += [(p.WORKER, "progress", {"completed": i, "total": 10}) for i in range(1, 11)]
        messages += [(p.WORKER, "result", result())]
        for direction, kind, payload in messages:
            frame = sender.encode(direction, kind, payload)
            values = []
            for byte in frame:
                values.extend(decoder.feed(bytes([byte])))
            self.assertEqual(receiver.accept(direction, d._canonical(values[0])), payload)
        sender.eof(); receiver.eof(); decoder.eof()

    def test_replay_late_progress_forged_success_and_task_transcripts_rejected(self):
        session = p.ProviderProtocol(bootstrap())
        admitted(session)
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "result", result())
        frame = session.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        with self.assertRaises(d.TrainingRunError):
            session.accept(p.WORKER, frame[4:])
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        session.encode(p.CONTROLLER, "cancel", {})
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "progress", {"completed": 2, "total": 10})
        session.encode(p.WORKER, "stopped", {}); session.eof()
        with self.assertRaises(d.TrainingRunError):
            p.Bootstrap.decode(bootstrap()._encoded)
        from tests.core.trainer.test_training_executor_protocol import bootstrap as probe
        with self.assertRaises(d.TrainingRunError):
            p.ProviderBootstrap.decode(probe()._encoded)

    def test_binding_tamper_and_unknown_fields(self):
        value = d._decode(bootstrap()._encoded)
        for key, replacement in (("epochs", True), ("duration_seconds", 121),
                                 ("binding", {}), ("request_sha256", "url")):
            altered = copy.deepcopy(value)
            altered["request"][key] = replacement
            with self.assertRaises(d.TrainingRunError):
                p.ProviderBootstrap.decode(d._canonical(altered))


class CleanupAndReconcileTests(unittest.TestCase):
    def test_broker_releases_directory_stack_when_pending_close_raises(self):
        from unittest.mock import Mock
        from core.trainer.training_output_broker import OutputBroker
        broker = object.__new__(OutputBroker)
        context, stack = Mock(), Mock()
        context.__exit__ = Mock(side_effect=OSError("owned close failure"))
        broker.closed, broker.pending, broker._stack = False, {"context": context}, stack
        with self.assertRaises(OSError):
            broker.close()
        stack.close.assert_called_once_with()
        self.assertIsNone(broker.pending["context"])
        broker.close()
        context.__exit__.assert_called_once()
        stack.close.assert_called_once()

    def test_cancelled_unlaunched_provider_reconciles_without_runtime_access(self):
        from unittest.mock import Mock, patch
        from core.trainer import training_supervisor as supervisor
        run = d._initial(provider_header())
        run = d._reduce(run, "cancel_requested", {}, STAMP)
        self.assertEqual(run.state, "CANCELLED")
        controller = object.__new__(supervisor.TrainingRunSupervisor)
        controller._read = Mock(return_value=run)
        with patch.object(supervisor.runtime, "_prepare_lease", side_effect=AssertionError("runtime accessed")):
            self.assertEqual(controller.reconcile(run.run_id, expected_revision=run.revision).status, "terminal")


class InputCommitmentTests(unittest.TestCase):
    def test_parent_and_child_reject_changed_input_without_native_pins(self):
        import hashlib
        from contextlib import contextmanager
        from pathlib import Path
        from unittest.mock import Mock, patch
        from core.trainer import training_workspace as w
        binding = bootstrap().request()["binding"]
        directory, runtime = Mock(), Mock()
        directory.identity = {"platform": "linux", "device": "1", "inode": "2"}
        directory.path = Path.cwd() / "synthetic" / "v1" / "work" / binding["run_id"]
        marker = d._canonical({"schema_version": 1, **binding, "request_sha256": "a" * 64,
                              "identity": directory.identity, "charge": w.MAX_BYTES})
        correct = (("inputs/fixture.txt", 7, hashlib.sha256(b"fixture").hexdigest()),)
        changed = (("inputs/fixture.txt", 7, hashlib.sha256(b"changed").hexdigest()),)
        cap = w.Workspace(w._TOKEN, runtime, directory, marker, (("fixture.txt", b"fixture"),))
        @contextmanager
        def pin(path):
            self.assertEqual(path, directory.path)
            yield directory
        with patch.object(w, "_read", return_value=marker), \
                patch.object(w, "_names", return_value={"owner.json", *w.DIRECTORIES}), \
                patch.object(w, "inventory", return_value=correct) as inventory, \
                patch.object(w.native, "_pin", pin):
            descriptor = cap.descriptor()
            with w.open_admitted(descriptor, binding, "a" * 64):
                pass
            inventory.return_value = changed
            with self.assertRaises(d.TrainingRunError):
                cap.check()
            with self.assertRaises(d.TrainingRunError):
                with w.open_admitted(descriptor, binding, "a" * 64):
                    self.fail("changed inputs admitted")


class ArtifactPolicyTests(unittest.TestCase):
    def base_request(self):
        from models.ultralytics.train import model_support
        from tests.models.ultralytics.train.test_worker_invocation_plan import request_for
        return request_for(model_support.enumerate_ultralytics_model_targets()[0])

    def policy_wire(self, request):
        from core.trainer import training_workspace as w
        value = request.to_dict()
        return {"schema_version": 1,
                "roles": {role: limit for role, _, limit in w.ARTIFACT_ROLES},
                "aggregate_bytes": 606208, "max_artifacts": 3,
                "required_roles": ["checkpoint", "metrics", "summary"],
                "checkpoint_selection": "opaque_bytes",
                "binding": {"plan_digest": value["plan"]["plan_digest"],
                            "publication_id": value["publication_id"],
                            "manifest_sha256": value["manifest_sha256"],
                            "checkpoint_sha256": value["plan"]["checkpoint_identity"]["sha256"]}}

    def with_policy(self, request, policy):
        from core.trainer import training_workspace as w
        value = request.to_dict()
        value["artifact_policy"] = policy
        return w.ExecutionRequest(d._canonical(value), request.inputs)

    def synthetic_broker(self, policy):
        import threading
        from unittest.mock import Mock
        from core.trainer.training_output_broker import OutputBroker
        from core.trainer import training_workspace as w
        broker = object.__new__(OutputBroker)
        broker._limits = {"roles": {role: limit for role, _, limit in w.ARTIFACT_ROLES}}
        broker._lock = threading.Lock()
        broker._current = Mock(return_value={"progress": {"completed": 10, "total": 10}})
        broker._artifact_policy = policy
        broker.sealed, broker.pending, broker.outputs = False, None, {}
        broker.used = broker.reserved = broker.sequence = 0
        broker.limit = policy.to_dict()["aggregate_bytes"] if policy is not None else 606208
        broker._record = Mock()
        broker.workspace, broker.artifacts = Mock(), Mock()
        broker.workspace.output_digest.return_value = "d" * 64
        broker.artifacts.file.side_effect = AssertionError("filesystem forbidden")
        return broker

    def test_retained_metadata_uses_one_reservation_and_commit(self):
        import tempfile
        import threading
        from pathlib import Path
        from unittest.mock import Mock
        from core.trainer.training_runtime import _pin

        payload = b"metric,other\n" * 550
        with tempfile.TemporaryDirectory() as root, _pin(Path(root).resolve()) as artifacts:
            broker = self.synthetic_broker(None)
            broker.artifacts = artifacts
            broker._thread = threading.get_ident()
            broker.closed = False
            check = Mock()
            broker._ingest_retained_bytes("metrics", payload, check=check)
            target = Path(root) / broker.outputs["metrics"]["name"]
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(broker.sequence, 2)
            self.assertEqual(broker._current.call_count, 2)
            self.assertEqual([call.args[0] for call in broker._record.call_args_list], ["reserved", "committed"])
            self.assertGreaterEqual(check.call_count, 2)

    def test_retained_metadata_checks_cancellation_before_commit(self):
        import tempfile
        import threading
        from pathlib import Path
        from unittest.mock import Mock
        from core.trainer.training_runtime import _pin

        with tempfile.TemporaryDirectory() as root, _pin(Path(root).resolve()) as artifacts:
            broker = self.synthetic_broker(None)
            broker.artifacts = artifacts
            broker._thread = threading.get_ident()
            broker.closed = False
            check = Mock(side_effect=[None, d.TrainingRunError("run_conflict")])
            try:
                with self.assertRaises(d.TrainingRunError) as failure:
                    broker._ingest_retained_bytes("metrics", b"fixture", check=check)
                self.assertEqual(failure.exception.code, "run_conflict")
                self.assertEqual(broker.outputs, {})
                self.assertEqual([call.args[0] for call in broker._record.call_args_list], ["reserved"])
                with self.assertRaises(d.TrainingRunError):
                    broker.accept({"transaction": 2, "operation": "seal", "value": {}})
            finally:
                if broker.pending is not None:
                    broker.pending["context"].__exit__(None, None, None)

    def test_exact_budget_policy_is_immutable_and_covered_by_request_digest(self):
        from dataclasses import FrozenInstanceError
        from core.trainer import training_workspace as w
        from core.trainer.training_output_broker import _admitted_policy
        base = self.base_request()
        request = self.with_policy(base, self.policy_wire(base))
        policy = _admitted_policy(request, request.sha256)
        self.assertIs(type(policy), w.ArtifactPolicy)
        self.assertEqual(policy.to_dict()["roles"], {"summary": 16384, "metrics": 65536, "checkpoint": 524288})
        self.assertEqual(policy.to_dict()["aggregate_bytes"], 606208)
        self.assertNotEqual(request.sha256, base.sha256)
        self.assertEqual(request.encoded, d._canonical(request.to_dict()))
        with self.assertRaises(FrozenInstanceError):
            policy.encoded = b"{}"
        detached = policy.to_dict()
        detached["roles"]["summary"] = 0
        self.assertEqual(policy.to_dict()["roles"]["summary"], 16384)
        self.assertEqual(policy, _admitted_policy(request, request.sha256))

    def test_unknown_duplicate_or_unsupported_policy_claims_are_rejected(self):
        from core.trainer import training_workspace as w
        base = self.base_request()
        valid = self.policy_wire(base)
        variants = [{**valid, "unknown": None}, {**valid, "roles": {**valid["roles"], "foreign": 1}},
                    {**valid, "roles": {}}, {**valid, "required_roles": ["summary", "summary"]},
                    {**valid, "required_roles": ["foreign"]}, {**valid, "required_roles": "summary"},
                    {**valid, "checkpoint_selection": "best_if_available_otherwise_last"},
                    {**valid, "binding": {**valid["binding"], "unknown": "a" * 64}}]
        variants.extend({key: value for key, value in valid.items() if key != missing} for missing in valid)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(d.TrainingRunError):
                w.ArtifactPolicy.from_dict(value)
        encoded = d._canonical(valid)
        duplicate = encoded.replace(b'"schema_version":1', b'"schema_version":1,"schema_version":1')
        with self.assertRaises(d.TrainingRunError):
            w.ArtifactPolicy(duplicate)
        duplicate_role = encoded.replace(b'"summary":16384', b'"summary":16384,"summary":16384')
        with self.assertRaises(d.TrainingRunError):
            w.ArtifactPolicy(duplicate_role)
        with self.assertRaises(d.TrainingRunError):
            w.ArtifactPolicy(b" " + encoded)

    def test_numeric_and_contradictory_caps_cannot_expand_authority(self):
        from core.trainer import training_workspace as w
        valid = self.policy_wire(self.base_request())
        variants = []
        for key in ("schema_version", "aggregate_bytes", "max_artifacts"):
            for number in (True, -1, 1.0, 10 ** 30):
                variants.append({**valid, key: number})
        for role, maximum in valid["roles"].items():
            for number in (True, -1, 1.0, maximum + 1, 10 ** 30):
                variants.append({**valid, "roles": {**valid["roles"], role: number}})
        variants.extend(({**valid, "aggregate_bytes": 606207},
                         {**valid, "aggregate_bytes": 606209},
                         {**valid, "schema_version": 4},
                         {**valid, "max_artifacts": 2}, {**valid, "max_artifacts": 4}))
        for value in variants:
            with self.subTest(value=value), self.assertRaises(d.TrainingRunError):
                w.ArtifactPolicy.from_dict(value)

    def test_policy_binding_request_reuse_and_post_admission_tampering_fail(self):
        from types import SimpleNamespace
        from core.trainer import training_workspace as w
        from core.trainer.training_output_broker import _admitted_policy, OutputBroker
        base = self.base_request()
        valid = self.policy_wire(base)
        for field in valid["binding"]:
            altered = copy.deepcopy(valid)
            altered["binding"][field] = "e" * 64
            with self.subTest(field=field), self.assertRaises(d.TrainingRunError):
                self.with_policy(base, altered).to_dict()
        request = self.with_policy(base, valid)
        changed = copy.deepcopy(valid)
        changed["required_roles"] = []
        swapped = self.with_policy(base, changed)
        with self.assertRaises(d.TrainingRunError):
            _admitted_policy(swapped, request.sha256)
        with self.assertRaises(d.TrainingRunError):
            _admitted_policy(request, base.sha256)
        broker = object.__new__(OutputBroker)
        broker._policy_request = request
        from core.trainer.training_capacity import resolve
        broker._capacity = None
        broker.workspace = None
        broker._limits = resolve(request, None, None)
        broker.runtime = SimpleNamespace(request_sha256=request.sha256)
        broker._artifact_policy = _admitted_policy(request, request.sha256)
        broker._check_policy()
        broker._artifact_policy = w.ArtifactPolicy.from_dict(changed)
        with self.assertRaises(d.TrainingRunError):
            broker._check_policy()
        broker._artifact_policy = None
        with self.assertRaises(d.TrainingRunError):
            broker._check_policy()

    def test_policy_request_roundtrips_through_existing_provider_bootstrap(self):
        base = self.base_request()
        request = self.with_policy(base, self.policy_wire(base))
        envelope = bootstrap().request()
        envelope["execution"] = request.to_dict()
        envelope["request_sha256"] = request.sha256
        authority = p.ProviderBootstrap.create(**envelope["binding"], request=envelope,
                                               _random_bytes=lambda count: b"x" * count)
        decoded = p.ProviderBootstrap.decode(authority._encoded).request()
        self.assertEqual(decoded, envelope)
        self.assertEqual(d._canonical(decoded["execution"]), request.encoded)

    def test_begin_enforces_admitted_roles_sizes_duplicates_and_reservations(self):
        from core.trainer import training_workspace as w
        value = self.policy_wire(self.base_request())
        value.update(roles={"summary": 8}, aggregate_bytes=8, max_artifacts=1,
                     required_roles=["summary"], checkpoint_selection="none")
        policy = w.ArtifactPolicy.from_dict(value)
        for role, size, used, outputs in (("checkpoint", 1, 0, {}), ("foreign", 1, 0, {}),
                                           ("summary", 9, 0, {}), ("summary", 1, 8, {}),
                                           ("summary", 1, 0, {"summary": {}}),
                                           ("summary", 1, 0, {"unexpected": {}})):
            broker = self.synthetic_broker(policy)
            broker.used, broker.outputs = used, outputs
            with self.subTest(role=role, size=size, used=used), self.assertRaises(d.TrainingRunError):
                broker.accept({"transaction": 1, "operation": "begin",
                               "value": {"role": role, "byte_count": size, "sha256": "a" * 64}})
            broker.artifacts.file.assert_not_called()
            broker._record.assert_not_called()
            self.assertEqual(broker.sequence, 0)

    def test_seal_requires_declared_roles_but_preserves_legacy_behavior(self):
        from core.trainer import training_workspace as w
        from core.trainer.training_output_broker import _admitted_policy
        base = self.base_request()
        policy = w.ArtifactPolicy.from_dict(self.policy_wire(base))
        broker = self.synthetic_broker(policy)
        for roles in ((), ("summary",), ("summary", "metrics")):
            broker.outputs = {role: {} for role in roles}
            with self.subTest(roles=roles), self.assertRaises(d.TrainingRunError):
                broker.accept({"transaction": 1, "operation": "seal", "value": {}})
            self.assertFalse(broker.sealed)
            broker._record.assert_not_called()
        broker.outputs = {role: {"identity": ("1", "2", 0)} for role in policy.to_dict()["required_roles"]}
        for role, size in (("foreign", 0), ("summary", 16385)):
            changed = self.synthetic_broker(policy)
            changed.outputs = {**broker.outputs, role: {"identity": ("1", "2", size)}}
            changed.used = size
            with self.subTest(role=role), self.assertRaises(d.TrainingRunError):
                changed.accept({"transaction": 1, "operation": "seal", "value": {}})
            changed._record.assert_not_called()
        limited = self.synthetic_broker(policy)
        limited.outputs = {**broker.outputs, "summary": {"identity": ("1", "2", 1)}}
        limited.used, limited.limit = 1, 0
        with self.assertRaises(d.TrainingRunError):
            limited.accept({"transaction": 1, "operation": "seal", "value": {}})
        limited._record.assert_not_called()
        self.assertEqual(broker.accept({"transaction": 1, "operation": "seal", "value": {}}),
                         {"transaction": 1, "output_sha256": "d" * 64})
        self.assertTrue(broker.sealed)
        self.assertIsNone(_admitted_policy(base, base.sha256))
        self.assertNotIn("artifact_policy", base.to_dict())
        legacy = self.synthetic_broker(None)
        legacy.accept({"transaction": 1, "operation": "seal", "value": {}})
        self.assertTrue(legacy.sealed)

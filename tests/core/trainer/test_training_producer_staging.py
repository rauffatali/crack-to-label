"""Portable refusal and transport checks, never native staging qualification."""

import copy
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from core.trainer import training_run as d
from core.trainer import training_executor_protocol as protocol
from core.trainer import training_linux_containment as containment
from core.trainer import training_producer_staging as staging
from core.trainer import training_provider_worker as child
from core.trainer import training_supervisor as supervisor
from core.trainer import training_workspace as workspace
from models.ultralytics.train import model_support, worker
from tests.core.trainer.test_provider_execution import bootstrap, provider_header
from tests.models.ultralytics.train.test_worker_invocation_plan import request_for


class ProducerStagingTests(unittest.TestCase):
    def test_init_rejects_named_writable_file_before_fork(self):
        import stat
        from types import SimpleNamespace
        resource = object.__new__(staging._DisposableResource)
        resource._verify_root = Mock()
        resource._init_pid = None
        entry = Mock()
        with patch("os.fstat", return_value=SimpleNamespace(st_mode=stat.S_IFREG | 0o600)):
            with self.assertRaisesRegex(RuntimeError, "filesystem authority"):
                resource.start_init(entry, inherited_fds=(17,))
        entry.assert_not_called()

    def fixture_protocol_scope(self):
        import ast
        import array
        import json
        from types import SimpleNamespace
        source = Path(__file__).with_name("test_training_producer_staging_native.py").read_text()
        tree = ast.parse(source)
        selected = [node for node in tree.body if getattr(node, "name", None) in
                    {"Block", "ProtocolFailure", "need", "recv"}]
        socket_api = SimpleNamespace(MSG_TRUNC=32, MSG_CTRUNC=8, CMSG_SPACE=lambda size: size,
                                     SOL_SOCKET=1, SCM_RIGHTS=1)
        scope = {"os": __import__("os"), "json": json, "socket": socket_api, "array": array}
        exec(compile(ast.Module(body=selected, type_ignores=[]), "native-fixture-contract", "exec"), scope)
        return scope

    def test_native_fixture_keeps_bootstrap_error_before_capability_count(self):
        scope = self.fixture_protocol_scope()
        channel = Mock()
        channel.recvmsg.return_value = (b'{"event":"error","phase":"init","errno":13}', [], 0, None)
        with self.assertRaisesRegex(scope["Block"], '"errno": 13'):
            scope["recv"](channel, 2)
        channel.recvmsg.return_value = (b"", [], 0, None)
        with self.assertRaisesRegex(scope["Block"], "closed_without_message"):
            scope["recv"](channel, 2)

    def test_native_fixture_closes_rights_on_decode_or_truncation(self):
        import array
        scope = self.fixture_protocol_scope()
        rights = [(1, 1, array.array("i", [17]).tobytes())]
        malformed = [(1, 1, array.array("i", [17]).tobytes() + b"!")]
        unexpected = rights + [(1, 999, b"")]
        for payload, ancillary, flags, reason in ((b"{}", rights, 8, "truncated_message"),
                                                 (b"!", rights, 0, "malformed_payload"),
                                                 (b"{}", malformed, 0, "malformed_ancillary"),
                                                 (b"{}", unexpected, 0, "malformed_ancillary")):
            channel = Mock()
            channel.recvmsg.return_value = (payload, ancillary, flags, None)
            with patch("os.close") as closed:
                with self.assertRaisesRegex(scope["ProtocolFailure"], reason):
                    scope["recv"](channel, 1)
            closed.assert_called_once_with(17)

    def test_native_fixture_rejects_missing_and_wrong_capabilities(self):
        import array
        scope = self.fixture_protocol_scope()
        channel = Mock()
        channel.recvmsg.return_value = (b'{"event":"family"}', [], 0, None)
        with self.assertRaisesRegex(scope["ProtocolFailure"], "capability_count"):
            scope["recv"](channel, 2)
        channel.recvmsg.return_value = (b'{"event":"family"}',
                                       [(1, 1, array.array("i", [17]).tobytes())], 0, None)
        with patch("os.close") as closed, patch("os.readlink", return_value="fixture-canary"):
            with self.assertRaisesRegex(scope["ProtocolFailure"], "wrong_capability_kind"):
                scope["recv"](channel, 1)
        closed.assert_called_once_with(17)

    def test_test_resource_checks_request_before_any_native_action(self):
        request = self.request()
        with patch.object(staging, "_DisposableResource", side_effect=AssertionError("native")) as native:
            for candidate, digest, acknowledgment in ((request, "a" * 64, True),
                                                      (request.to_dict(), request.sha256, True),
                                                      (request, request.sha256, False)):
                self.refused("provider_preflight_failed", lambda: staging.disposable_test_resource(
                    candidate, digest, "/synthetic", disposable_process=acknowledgment))
        native.assert_not_called()

    def test_test_resource_carries_exact_intent_and_digest_without_production_admission(self):
        request = self.request()
        resource = object()
        with patch.object(staging, "_DisposableResource", return_value=resource) as native:
            self.assertIs(staging.disposable_test_resource(request, request.sha256, "/synthetic",
                          disposable_process=True), resource)
        native.assert_called_once_with(staging.StagingIntent(65536, 16), request.sha256, "/synthetic")
        self.refused("executor_unavailable", lambda: staging.prepare(request, request.sha256))
        self.refused("executor_unavailable", lambda: staging.require_native(resource))

    def test_resource_refuses_readback_before_revocation_and_wrong_owner(self):
        resource = object.__new__(staging._DisposableResource)
        resource._owner, resource._closed, resource._revoked = -1, False, False
        with self.assertRaisesRegex(RuntimeError, "owner"):
            resource.read_artifact("artifact")
        import os
        resource._owner = os.getpid()
        with self.assertRaisesRegex(RuntimeError, "not revoked"):
            resource.read_artifact("artifact")

    def test_cleanup_does_not_release_any_handle_when_revocation_is_uncertain(self):
        resource = object.__new__(staging._DisposableResource)
        resource._closed = False
        resource._owner_only = Mock()
        resource.revoke = Mock(side_effect=RuntimeError("writer alive"))
        resource._artifacts = {"artifact": (11, (1, 2))}
        with patch("os.close", side_effect=AssertionError("released custody")) as closed:
            with self.assertRaisesRegex(RuntimeError, "writer alive"):
                resource.close()
        closed.assert_not_called()

    def request(self, *, staged=True):
        base = request_for(model_support.enumerate_ultralytics_model_targets()[0])
        if not staged:
            return base
        value = base.to_dict()
        value["producer_staging"] = {"schema_version": 1, "capacity_bytes": 65536, "inode_limit": 16}
        return workspace.ExecutionRequest(d._canonical(value), base.inputs)

    def envelope(self, request):
        value = bootstrap().request()
        value["execution"], value["request_sha256"] = request.to_dict(), request.sha256
        value["workspace"] = {"path": str(Path.cwd() / "synthetic-producer-workspace"),
                              "identity": {"platform": "linux", "device": "1", "inode": "2"},
                              "owner_sha256": "a" * 64, "inputs_sha256": "b" * 64}
        return value

    def refused(self, code, action):
        with self.assertRaises(d.TrainingRunError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def test_intent_is_immutable_and_rejects_paths_options_and_invalid_numbers(self):
        wire = {"schema_version": 1, "capacity_bytes": 65536, "inode_limit": 16}
        intent = staging.StagingIntent.from_dict(wire)
        with self.assertRaises(FrozenInstanceError):
            intent.capacity_bytes = 1
        for key in ("path", "fd", "mount_options", "namespace", "symlink", "device"):
            with self.subTest(key=key), self.assertRaises(d.TrainingRunError):
                staging.StagingIntent.from_dict({**wire, key: "untrusted"})
        for key in wire:
            for number in (True, -1, 0, 1.0, 2 ** 64):
                with self.subTest(key=key, number=number), self.assertRaises(d.TrainingRunError):
                    staging.StagingIntent.from_dict({**wire, key: number})

    def test_request_commitment_and_existing_workspace_budgets_are_preserved(self):
        base, request = self.request(staged=False), self.request()
        self.assertNotIn("producer_staging", base.to_dict())
        self.assertNotEqual(base.sha256, request.sha256)
        self.assertEqual(request.encoded, d._canonical(request.to_dict()))
        staging.prepare(base, base.sha256)
        self.refused("provider_preflight_failed", lambda: staging.prepare(request, base.sha256))
        for field, value in (("capacity_bytes", workspace.MAX_BYTES), ("inode_limit", workspace.MAX_OBJECTS + 1)):
            wire = request.to_dict()
            wire["producer_staging"][field] = value
            oversized = workspace.ExecutionRequest(d._canonical(wire), request.inputs)
            self.refused("provider_quota_exceeded", oversized.to_dict)
        for _ in range(2):
            self.refused("executor_unavailable", lambda: staging.prepare(request, request.sha256))

    def test_supervisor_refuses_before_native_probe_lease_or_child_creation(self):
        request = self.request()
        header = provider_header()
        header["plan"] = request.to_dict()["plan"]
        header["executor_identity"] = d.provider_executor(request.sha256)
        run = d._initial(header)
        controller = object.__new__(supervisor.TrainingRunSupervisor)
        controller._plan, controller._store, controller.availability = Mock(), Mock(), Mock()
        owner = supervisor._Owner(controller)
        owner.request = request
        with patch.object(sys, "platform", "linux"), \
                patch.object(containment, "probe", side_effect=AssertionError("native probe")) as probe, \
                patch.object(supervisor.runtime, "_prepare_lease", side_effect=AssertionError("lease")) as lease:
            self.refused("executor_unavailable", lambda: controller._drive(owner, run))
        probe.assert_not_called()
        lease.assert_not_called()
        controller.availability.assert_not_called()
        self.assertIsNone(owner.child)
        self.assertIsNone(owner.capability)
        self.assertIsNone(owner.stop())
        owner.stack.close()

    def test_legacy_provider_refuses_missing_pidfd_before_containment_or_runtime(self):
        from core.trainer import training_launch_linux as launcher

        staged = self.request()
        wire = staged.to_dict()
        del wire["producer_staging"]
        request = workspace.ExecutionRequest(d._canonical(wire), staged.inputs)
        header = provider_header()
        header["plan"] = request.to_dict()["plan"]
        header["executor_identity"] = d.provider_executor(request.sha256)
        run = d._initial(header)
        controller = object.__new__(supervisor.TrainingRunSupervisor)
        controller._plan, controller._store = Mock(), Mock()
        owner = supervisor._Owner(controller)
        owner.request = request
        with patch.object(sys, "platform", "linux"), \
                patch.object(launcher, "_spawn_api"), \
                patch.object(launcher.identity, "_supported", return_value=False), \
                patch.object(containment, "probe", side_effect=AssertionError("containment probe")) as probe, \
                patch.object(supervisor.runtime, "_prepare_lease", side_effect=AssertionError("runtime lease")) as lease:
            self.refused("executor_unavailable", lambda: controller._drive(owner, run))
        probe.assert_not_called()
        lease.assert_not_called()
        self.assertIsNone(owner.capability)

    def test_child_refuses_authenticated_staging_before_workspace_or_confinement(self):
        request = self.request()
        envelope = self.envelope(request)
        authority = protocol.ProviderBootstrap.create(**envelope["binding"], request=envelope,
                                                      _random_bytes=lambda count: b"x" * count)
        channel, execute = Mock(), Mock()
        channel.read.return_value = authority.frame()
        with patch.object(workspace, "open_admitted", side_effect=AssertionError("workspace")) as opened, \
                patch.object(containment, "enforce", side_effect=AssertionError("native confinement")) as enforce:
            self.refused("executor_unavailable", lambda: child._serve(channel, {}, execute))
        opened.assert_not_called()
        enforce.assert_not_called()
        channel.write.assert_not_called()
        execute.assert_not_called()
        altered = copy.deepcopy(envelope)
        altered["execution"]["producer_staging"]["capacity_bytes"] = 1
        self.refused("provider_preflight_failed", lambda: staging.receive(altered))

    def test_legacy_child_transport_still_uses_its_own_receive_function(self):
        request = self.request(staged=False)
        envelope = self.envelope(request)
        authority = protocol.ProviderBootstrap.create(**envelope["binding"], request=envelope,
                                                      _random_bytes=lambda count: b"x" * count)

        class Channel:
            def __init__(self):
                self.incoming = bytearray(authority.frame())
                self.decoder = protocol.FrameDecoder(provider=True)
                self.protocol = protocol.ProviderProtocol(authority)
                self.messages = []

            def read(self, size, deadline):
                if not self.incoming:
                    raise TimeoutError("synthetic empty channel")
                value = bytes(self.incoming[:size])
                del self.incoming[:size]
                return value

            def write(self, data, deadline):
                for value in self.decoder.feed(data):
                    self.protocol.accept(protocol.WORKER, d._canonical(value))
                    self.messages.append(value["kind"])
                    if value["kind"] == "ready":
                        self.incoming.extend(self.protocol.encode(protocol.CONTROLLER, "admit", {"admission_revision": 5}))

        def execute(wire, progress, cancelled, output):
            for epoch in range(1, wire["epochs"] + 1):
                progress(epoch)
            return {"kind": d.PROVIDER_KIND, "worker_protocol_version": 2,
                    "completed_epochs": wire["epochs"], "request_sha256": request.sha256,
                    "output_sha256": "d" * 64}

        channel = Channel()
        with patch.object(workspace, "open_admitted", return_value=nullcontext()), \
                patch.object(containment, "enforce", return_value={}) as enforce:
            child._serve(channel, {"platform": "linux", "pid": 17, "start_ticks": "123",
                                   "boot_id": "11111111-1111-4111-8111-111111111111"}, execute)
        enforce.assert_called_once()
        channel.protocol.eof()
        self.assertEqual(channel.messages[:2], ["ready", "admitted_ack"])
        self.assertEqual(channel.messages.count("progress"), 10)
        self.assertEqual(channel.messages[-1], "result")

    def test_launcher_keeps_only_named_pipes_and_rejects_extra_authority(self):
        self.assertEqual(staging.launch_channels(10, 11, 12), ((10, 3), (11, 4), (12, 2)))
        for channels in ((True, 11, 12), (-1, 11, 12), (10, 10, 12), (10, 11, 2 ** 31)):
            with self.subTest(channels=channels), self.assertRaises(d.TrainingRunError):
                staging.launch_channels(*channels)
        for capability in (5, "/untrusted", {"path": "untrusted", "fd": 5}, object()):
            self.refused("executor_unavailable", lambda: staging.launch_channels(10, 11, 12, staging=capability))

    def test_unqualified_staging_never_relaxes_default_containment(self):
        with patch.object(containment, "probe", side_effect=AssertionError("native probe")) as probe:
            for capability in (object(), {"capacity_bytes": 1}, "untrusted"):
                self.refused("executor_unavailable", lambda: containment.enforce(inputs=object(), code=(), staging=capability))
        probe.assert_not_called()

    def test_teardown_does_not_claim_revocation_when_child_close_is_uncertain(self):
        owner = supervisor._Owner(Mock())
        owner.child = Mock()
        owner.child._closed = False
        owner.child._native.closed = False
        self.refused("cancellation_requires_intervention", owner.stop)
        owner.child.close.assert_called_once()
        owner.stack.close()

    def test_staging_intent_does_not_enable_the_real_worker(self):
        callbacks = [Mock(side_effect=AssertionError("callback")) for _ in range(3)]
        self.refused("provider_preflight_failed", lambda: worker.execute(self.request(), *callbacks))
        for callback in callbacks:
            callback.assert_not_called()

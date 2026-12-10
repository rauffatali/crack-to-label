"""Canonical facts and lifecycle replay, without process or filesystem authority."""

import copy
from dataclasses import FrozenInstanceError
import hashlib
import json
import subprocess
import sys
import unittest

from core.trainer import training_run as d
from tests.core.trainer.test_training_plan import intent_values, wire_from_values


RUN_ID = "11111111111141118111111111111111"
STORE_ID = "22222222222242228222222222222222"
NONCE = "33333333333343338333333333333333"
CONTROLLER = "44444444444444448444444444444444"
STAMP = "2026-10-16T00:00:00.000000Z"
IDENTITY = {"platform": "windows", "device": "1", "inode": "2"}
WORKER = {"platform": "windows", "pid": 17, "creation_filetime": "123"}


def header():
    return {"schema_version": 1, "run_id": RUN_ID, "store_id": STORE_ID, "scope_id": "a" * 64,
            "created_at": STAMP, "plan": wire_from_values(intent_values()),
            "executor_identity": d.TrainingExecutorIdentity().to_dict(), "execution_kind": "contract_probe"}


def claimed():
    return d._reduce(d._initial(header()), "launch_claimed", {"nonce": NONCE, "controller_id": CONTROLLER}, STAMP)


def running():
    run = d._reduce(claimed(), "runtime_registered", {"runtime_identity": IDENTITY}, STAMP)
    run = d._reduce(run, "worker_ready", {"worker_identity": WORKER}, STAMP)
    return d._reduce(run, "worker_admitted", {}, STAMP)


class DomainTests(unittest.TestCase):
    def error(self, code, action):
        with self.assertRaises(d.TrainingRunError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), f"TrainingRun operation failed: {code}.")

    def test_initial_wire_and_defensive_immutable_values(self):
        run = d._initial(header())
        wire = run.to_dict()
        self.assertEqual(set(wire), set(d.HEADER_FIELDS + d.PROJECTION_FIELDS))
        self.assertEqual((wire["revision"], wire["last_event_sequence"], wire["updated_at"]), (1, 1, STAMP))
        self.assertEqual(run.plan_id, wire["plan"]["plan_id"])
        wire["plan"]["schema_version"] = 99
        self.assertEqual(run.to_dict()["plan"]["schema_version"], 1)
        self.assertEqual(d.training_run_from_json(run.to_json()), run)
        self.assertEqual(d.training_run_from_json(json.dumps(run.to_dict(), indent=2)), run)
        with self.assertRaises(FrozenInstanceError):
            run._encoded = b"{}"
        with self.assertRaises(TypeError):
            d.TrainingRun()
        with self.assertRaises(TypeError):
            type("Child", (d.TrainingRun,), {})
        self.assertFalse(hasattr(run, "__dict__"))

    def test_replay_revalidates_every_fact_without_reparsing_immutable_plan(self):
        from unittest.mock import patch
        h = header()
        h["execution_kind"] = d.PROVIDER_KIND
        h["executor_identity"] = d.provider_executor("d" * 64)
        facts = [
            ("launch_claimed", {"nonce": NONCE, "controller_id": CONTROLLER}),
            ("runtime_registered", {"runtime_identity": IDENTITY}),
            ("worker_ready", {"worker_identity": WORKER}),
            ("worker_admitted", {}),
            *[("progress_updated", {"progress": d.ProviderProgress(i, 10).to_dict()})
              for i in range(1, 11)],
            ("process_exit_observed", {"process_exit": {"observed_at": STAMP, "exit_code": 0}}),
            ("execution_terminal", {"state": "SUCCEEDED", "result": {
                "kind": d.PROVIDER_KIND, "worker_protocol_version": 2, "completed_epochs": 10,
                "request_sha256": "d" * 64, "output_sha256": "e" * 64}, "error": None}),
        ]
        expected = d._initial(h)
        for kind, payload in facts:
            expected = d._reduce(expected, kind, payload, STAMP)
        with patch.object(d._plan, "training_plan_from_dict", wraps=d._plan.training_plan_from_dict) as validate:
            replay = d._Replay(h)
            for seq, (kind, payload) in enumerate(facts, 2):
                replay.advance({"schema_version": 1, "run_id": RUN_ID, "sequence": seq,
                                "timestamp": STAMP, "kind": kind, "payload": payload})
            self.assertEqual(replay.finish(), expected)
            self.assertEqual(validate.call_count, 1)
        # Replaying a hash-valid but semantically invalid intermediate event
        # must fail even if a subsequent fact could make the final projection valid.
        for index, payload in [
            (1, {"runtime_identity": {"platform": "linux", "device": "1", "inode": "2"}}),
            (4, {"progress": d.ProviderProgress(2, 10).to_dict()}),
        ]:
            replay = d._Replay(h)
            with self.assertRaises(d.TrainingRunError):
                for seq, (kind, original) in enumerate(facts, 2):
                    replay.advance({"schema_version": 1, "run_id": RUN_ID, "sequence": seq,
                                    "timestamp": STAMP, "kind": kind,
                                    "payload": payload if seq == index + 2 else original})
        # The header and event dictionaries remain caller-owned.
        self.assertEqual(h["plan"], header()["plan"])
        self.assertEqual(facts[0][1], {"nonce": NONCE, "controller_id": CONTROLLER})

    def test_replay_combined_guard_matches_full_wire_guard(self):
        h = header()
        run = d._initial(h)
        value = run.to_dict()
        projection = {key: value[key] for key in d.PROJECTION_FIELDS}
        hb, hs = d._guard(h)
        pb, ps = d._guard(projection)
        self.assertEqual(d._guard(value), (hb + pb - 2, hs + ps - 1))
        with self.assertRaises(d.TrainingRunError):
            d._guard(value, limit=max(hb, hs, pb, ps))

    def test_exact_nested_goldens_and_hash_coverage(self):
        self.assertEqual(d.TrainingExecutorIdentity().to_json(),
            '{"executor_contract_version":1,"executor_kind":"local-process","worker_protocol_version":1}')
        self.assertEqual(d.TrainingRunProgress(completed=0).to_json(),
            '{"completed":0,"phase":"contract_probe","total":1}')
        event = {"schema_version": 1, "run_id": RUN_ID, "sequence": 1, "timestamp": STAMP,
                 "kind": "created", "payload": {"header_sha256": "a" * 64}}
        golden = ('{"kind":"created","payload":{"header_sha256":"' + "a" * 64 +
                  '"},"run_id":"' + RUN_ID + '","schema_version":1,"sequence":1,"timestamp":"' + STAMP + '"}')
        self.assertEqual(d._event_from_dict(event).to_json(), golden)
        self.assertEqual(d._event_hash(event, "0" * 64), hashlib.sha256(
            b"crack_to_label_training_run_event_v1\0" + bytes(32) + golden.encode()).hexdigest())
        h = header()
        self.assertEqual(d._header_hash(h), hashlib.sha256(
            b"crack_to_label_training_run_header_v1\0" + d._canonical(h)).hexdigest())

    def test_full_initial_run_wire_golden(self):
        golden = (
            '{"cancel_requested_at":null,"created_at":"2026-10-16T00:00:00.000000Z","error":null,'
            '"execution_kind":"contract_probe","executor_identity":{"executor_contract_version":1,'
            '"executor_kind":"local-process","worker_protocol_version":1},"finished_at":null,'
            '"last_event_sequence":1,"launch":null,"plan":{"adapter_identity":{"adapter_contract_version":1,'
            '"adapter_id":"ultralytics-yolo-detection","schema_version":1},"checkpoint_identity":{'
            '"artifact_kind":"opaque_checkpoint_file","byte_count":27,'
            '"checkpoint_content_digest":"37ce4cd1761dad040f5a87c69aad063b899ed5b2d393a73adae477639c174b05",'
            '"checkpoint_content_id":"37ce4cd1761dad040f5a87c69aad063b899ed5b2d393a73adae477639c174b05",'
            '"schema_version":1,"sha256":"3973ee265897cf092c038030d8d351cbdf8069330a82693efd7db06b3f985201"},'
            '"geometry_policy":{"policy_kind":"detection_boxes_and_polygon_envelopes","schema_version":1},'
            '"model_identity":{"architecture_head":"detect",'
            '"model_digest":"0dddb58c3f80793093819591567597f591e3dbec2986a0dd20175bdc9c9b7a0e",'
            '"model_family":"yolov8","model_id":"0dddb58c3f80793093819591567597f591e3dbec2986a0dd20175bdc9c9b7a0e",'
            '"model_scale":"n","provider_id":"ultralytics","schema_version":1},'
            '"plan_digest":"db6e4f4b5e2fa9c5e74cf2b36f89b5baadaa34fa441767fefb49abddf6721f2d",'
            '"plan_id":"db6e4f4b5e2fa9c5e74cf2b36f89b5baadaa34fa441767fefb49abddf6721f2d",'
            '"schema_version":1,"snapshot_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
            '"split_plan":{"class_map_digest":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",'
            '"schema_version":1,"snapshot_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
            '"spec_digest":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",'
            '"split_plan_digest":"4fbeb021d94534c4f7548d6b2140a7c9f6c1878e047a8a1251cb18b94d25e0ad",'
            '"split_plan_id":"4fbeb021d94534c4f7548d6b2140a7c9f6c1878e047a8a1251cb18b94d25e0ad",'
            '"split_policy":{"kind":"explicit","policy_version":1},"train_member_ids":['
            '"0000000000000000000000000000000000000000000000000000000000000001",'
            '"0000000000000000000000000000000000000000000000000000000000000002",'
            '"0000000000000000000000000000000000000000000000000000000000000003",'
            '"0000000000000000000000000000000000000000000000000000000000000004"],'
            '"validation_member_ids":["0000000000000000000000000000000000000000000000000000000000000005"]},'
            '"task_identity":{"schema_version":1,'
            '"task_digest":"cbf6fdd94c13934a6d24bfd90c969bdc69a3a6b0c404a73d638d3c3f1800d297",'
            '"task_id":"cbf6fdd94c13934a6d24bfd90c969bdc69a3a6b0c404a73d638d3c3f1800d297",'
            '"task_kind":"object_detection"},"training_config":{"adapter_identity":{"adapter_contract_version":1,'
            '"adapter_id":"ultralytics-yolo-detection","schema_version":1},"batch_size":2,"epochs":10,'
            '"schema_version":1,"training_seed":7}},"progress":{"completed":0,"phase":"contract_probe","total":1},'
            '"result":null,"revision":1,"run_id":"11111111111141118111111111111111","schema_version":1,'
            '"scope_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
            '"started_at":null,"state":"CREATED","store_id":"22222222222242228222222222222222",'
            '"updated_at":"2026-10-16T00:00:00.000000Z"') + '}'
        self.assertEqual(d._initial(header()).to_json(), golden)
        self.assertEqual(d.training_run_from_json(golden).to_json(), golden)

    def test_strict_wire_negative_corpus(self):
        base = d._initial(header()).to_dict()
        for field in base:
            wire = copy.deepcopy(base)
            del wire[field]
            self.error("invalid_training_run", lambda: d.training_run_from_dict(wire))
        for field, bad in (("extra", 1), ("revision", True), ("scope_id", "A" * 64),
                           ("created_at", "2026-02-30T00:00:00.000000Z"), ("state", "UNKNOWN"),
                           ("last_event_sequence", 2), ("run_id", "x" * 32)):
            wire = {**base, field: bad}
            self.error("invalid_training_run", lambda: d.training_run_from_dict(wire))
        for field in ("revision", "last_event_sequence"):
            for bad in (0, -1, 65536, 1.0, None):
                self.error("invalid_training_run", lambda: d.training_run_from_dict({**base, field: bad}))
        self.error("unsupported_training_run_schema", lambda: d.training_run_from_dict({**base, "schema_version": 2}))
        self.error("unsupported_execution_kind", lambda: d.training_run_from_dict({**base, "execution_kind": "train"}))
        bad = copy.deepcopy(base)
        bad["plan"]["plan_digest"] = "0" * 64
        self.error("plan_binding_mismatch", lambda: d.training_run_from_dict(bad))
        for value in (b"\xff", "{", "[]", '{"a":1,"a":2}', '{"a":NaN}', '{"a":1.2}',
                      '{"a":"\\ud800"}', "[" * 14 + "]" * 14, '{"a":' + "1" * 100 + '}'):
            self.error("invalid_training_run", lambda: d.training_run_from_json(value))
        self.error("training_run_too_large", lambda: d.training_run_from_json(" " * 2097153))
        for field in ("executor_contract_version", "worker_protocol_version"):
            bad = copy.deepcopy(base)
            bad["executor_identity"][field] = True
            self.error("executor_mismatch", lambda: d.training_run_from_dict(bad))

    def test_worker_identity_bounds_and_nested_corpus(self):
        for identity in (WORKER, {"platform": "linux", "pid": 1,
                "boot_id": "11111111-1111-1111-1111-111111111111", "start_ticks": "1"}):
            d._worker(identity)
            for field in identity:
                bad = dict(identity)
                del bad[field]
                self.error("invalid_training_run", lambda: d._worker(bad))
        for bad in ({**WORKER, "pid": True}, {**WORKER, "creation_filetime": "01"},
                    {**WORKER, "creation_filetime": str(2 ** 64)}, {**IDENTITY, "inode": "0"},
                    {**IDENTITY, "device": str(2 ** 128)}):
            self.error("invalid_training_run", lambda: d._worker(bad) if "pid" in bad else d._identity(bad))
        for bad in (True, -1, 2):
            self.error("invalid_training_run", lambda: d.TrainingRunProgress(completed=bad))

    def test_success_and_postterminal_exit_preserve_outcome(self):
        run = running()
        run = d._reduce(run, "progress_updated", {"progress": d.TrainingRunProgress(completed=1).to_dict()}, STAMP)
        payload = {"state": "SUCCEEDED", "result": dict(d._RESULT), "error": None}
        run = d._reduce(run, "execution_terminal", payload, STAMP)
        before = run.to_dict()
        later = "2026-10-16T00:00:01.000000Z"
        run = d._reduce(run, "process_exit_observed", {"process_exit": {"observed_at": later, "exit_code": 3}}, later)
        for field in ("state", "result", "error", "finished_at", "started_at"):
            self.assertEqual(run.to_dict()[field], before[field])
        self.assertEqual(run.revision, before["revision"] + 1)
        self.assertEqual(d._reduce(run, "execution_terminal", payload, later), run)

    def test_cancellation_and_terminal_graph(self):
        for start in (d._initial(header()), claimed(), running()):
            cancelled = d._reduce(start, "cancel_requested", {}, STAMP)
            self.assertEqual(cancelled.state, "CANCELLED" if start.state == "CREATED" else "CANCEL_REQUESTED")
            self.assertEqual(d._reduce(cancelled, "cancel_requested", {}, STAMP), cancelled)
            if cancelled.state == "CANCEL_REQUESTED":
                if start.to_dict()["started_at"] is None:
                    self.error("run_conflict", lambda: d._reduce(cancelled, "worker_admitted", {}, STAMP))
                else:
                    self.assertEqual(d._reduce(cancelled, "worker_admitted", {}, STAMP), cancelled)
                cancelled = d._reduce(cancelled, "execution_terminal",
                                      {"state": "CANCELLED", "result": None, "error": None}, STAMP)
            self.error("run_not_startable", lambda: d._reduce(cancelled, "launch_claimed",
                {"nonce": STORE_ID, "controller_id": CONTROLLER}, STAMP))
        for start in (claimed(), running(), d._reduce(claimed(), "cancel_requested", {}, STAMP)):
            for state, codes in (("FAILED", d.FAILURE_CODES), ("INTERRUPTED", d.INTERRUPTION_CODES)):
                for code in codes:
                    end = d._reduce(start, "execution_terminal", {"state": state, "result": None, "error": {"code": code}}, STAMP)
                    self.assertEqual(end.state, state)
                    self.error("run_conflict", lambda: d._reduce(end, "execution_terminal",
                        {"state": "CANCELLED", "result": None, "error": None}, STAMP))

    def test_illegal_operations_and_timestamp_order(self):
        initial = d._initial(header())
        for kind, payload in (("worker_admitted", {}), ("runtime_registered", {"runtime_identity": IDENTITY}),
            ("worker_ready", {"worker_identity": WORKER}),
            ("execution_terminal", {"state": "FAILED", "result": None, "error": {"code": "worker_start_failed"}})):
            self.error("run_conflict", lambda: d._reduce(initial, kind, payload, STAMP))
        self.error("invalid_training_run", lambda: d._reduce(running(), "cancel_requested", {}, "2020-01-01T00:00:00.000000Z"))
        self.error("run_conflict", lambda: d._reduce(running(), "execution_terminal",
            {"state": "SUCCEEDED", "result": dict(d._RESULT), "error": None}, STAMP))

    def test_event_unknown_shapes_and_limits(self):
        base = {"schema_version": 1, "run_id": RUN_ID, "sequence": 1, "timestamp": STAMP,
                "kind": "worker_admitted", "payload": {}}
        for field, value in (("kind", "unknown"), ("sequence", True), ("schema_version", 2),
                             ("payload", {"extra": True}), ("extra", 1)):
            self.error("invalid_training_run", lambda: d._event_from_dict({**base, field: value}))
        self.error("training_run_too_large", lambda: d._event_from_dict({**base, "payload": {"x": "a" * 16384}}))

    def test_fresh_imports_and_serialization_are_inert(self):
        script = r'''
import builtins,io,os,pathlib,sqlite3,socket,subprocess,time,uuid
from contextlib import ExitStack
from unittest.mock import patch
wire = WIRE
with ExitStack() as stack:
 for name in ('builtins.open','io.open','os.open','os.stat','os.lstat','os.scandir','os.listdir',
              'pathlib.Path.home','os.urandom','uuid.uuid4','sqlite3.connect','socket.socket',
              'subprocess.Popen','time.time'):
  stack.enter_context(patch(name,side_effect=AssertionError(name)))
 from core.trainer import training_run as d
 from core.trainer import training_run_paths,training_run_store,training_run_service
 run=d.training_run_from_json(wire)
 d.validate_training_run_value(run)
 assert run.to_json() == wire
'''.replace("WIRE", repr(d._initial(header()).to_json()))
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

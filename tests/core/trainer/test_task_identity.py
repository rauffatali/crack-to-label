"""Strict, inert prediction-semantic identity regressions."""

import ast
from collections import UserDict
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields
from enum import IntEnum
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.trainer import task_identity as module
from core.trainer.task_identity import (
    TrainingTaskIdentity, TrainingTaskIdentityError, create_training_task_identity,
    training_task_identity_from_dict, training_task_identity_from_json,
)


GOLDENS = {
    "object_detection": (96, "cbf6fdd94c13934a6d24bfd90c969bdc69a3a6b0c404a73d638d3c3f1800d297"),
    "instance_segmentation": (101, "b9b386dc0355dc36220dd8602ce05b0b1d6b81202c883f3a0b13b00a305551b5"),
    "semantic_segmentation": (101, "6640fed1aa478cc656b4ebf065f5e14eab33909601f10bf4dfd32ead2d939a8a"),
}
ROOT = Path(__file__).resolve().parents[3]


def independent(task):
    payload = {"domain": "trainer_training_task_identity_v1", "schema_version": 1, "task_kind": task}
    canonical = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                           sort_keys=True, separators=(",", ":")).encode("utf-8")
    return canonical, hashlib.sha256(canonical).hexdigest()


class TrainingTaskIdentityTests(unittest.TestCase):
    def wire(self, **changes):
        value = create_training_task_identity("object_detection").to_dict()
        value.update(changes)
        return value

    def error(self, code, callback, value):
        with self.assertRaises(TrainingTaskIdentityError) as raised:
            callback(value)
        self.assertEqual(raised.exception.code, code)
        self.assertEqual(str(raised.exception), module._MESSAGES[code])
        return raised.exception

    def invalid(self, callback, value):
        return self.error("invalid_training_task_identity", callback, value)

    def exercise(self):
        for task in GOLDENS:
            value = create_training_task_identity(task)
            self.assertEqual(training_task_identity_from_dict(value.to_dict()), value)
            self.assertEqual(training_task_identity_from_json(json.dumps(value.to_dict())), value)
            self.assertEqual(TrainingTaskIdentity(**value.to_dict()), value)

    def test_exact_vocabulary_and_semantics(self):
        self.assertEqual(module._TASKS, frozenset(GOLDENS))
        for phrase in ("bounding boxes", "individual instance", "without\nrequired instance distinction"):
            self.assertIn(phrase, module.__doc__)
        tree = ast.parse((ROOT / "core/models/config.py").read_text(encoding="utf-8"))
        assignments = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
                       and any(isinstance(t, ast.Name) and t.id == "MODEL_TASK_BY_CATEGORY"
                               for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
        self.assertEqual(len(assignments), 1)
        self.assertEqual(set(ast.literal_eval(assignments[0].value).values()), set(GOLDENS))

    def test_builder_all_tasks(self):
        for task, (_, digest) in GOLDENS.items():
            with self.subTest(task=task):
                value = create_training_task_identity(task)
                self.assertEqual((value.schema_version, value.task_kind, value.task_id, value.task_digest),
                                 (1, task, digest, digest))

    def test_frozen(self):
        value = create_training_task_identity("object_detection")
        for field in fields(value):
            with self.assertRaises(FrozenInstanceError):
                setattr(value, field.name, None)

    def test_direct_constructor(self):
        for task in GOLDENS:
            digest = independent(task)[1]
            self.assertEqual(TrainingTaskIdentity(1, task, digest, digest), create_training_task_identity(task))
        self.invalid(lambda w: TrainingTaskIdentity(**w), self.wire(schema_version=True))
        self.error("training_task_digest_mismatch", lambda w: TrainingTaskIdentity(**w),
                   self.wire(task_id="0" * 64, task_digest="0" * 64))

    def test_fresh_exact_exports(self):
        value = create_training_task_identity("object_detection")
        self.assertEqual(set(value.to_dict()), {"schema_version", "task_kind", "task_id", "task_digest"})
        self.assertIsNot(value.to_dict(), value.to_dict())
        self.assertIsNot(value.semantic_payload(), value.semantic_payload())
        self.assertEqual(value.semantic_payload(), {"domain": "trainer_training_task_identity_v1",
                                                   "schema_version": 1, "task_kind": "object_detection"})

    def test_dict_roundtrip(self):
        for task in GOLDENS:
            value = create_training_task_identity(task)
            self.assertEqual(training_task_identity_from_dict(value.to_dict()), value)

    def test_json_roundtrip(self):
        for task in GOLDENS:
            value = create_training_task_identity(task)
            encoded = json.dumps(value.to_dict())
            for raw in (encoded, encoded.encode("utf-8")):
                self.assertEqual(training_task_identity_from_json(raw), value)

    def test_key_order_independence(self):
        wire = self.wire()
        self.assertEqual(training_task_identity_from_json(json.dumps(dict(reversed(list(wire.items()))))),
                         training_task_identity_from_dict(wire))

    def test_whitespace_independence(self):
        self.assertEqual(training_task_identity_from_json(" \n" + json.dumps(self.wire(), indent=4) + "\t "),
                         training_task_identity_from_dict(self.wire()))

    def test_distinct_hashes(self):
        self.assertEqual(len({create_training_task_identity(task).task_digest for task in GOLDENS}), 3)

    def test_hash_seed_processes(self):
        script = ("import json; from core.trainer.task_identity import create_training_task_identity as c; "
                  "print(json.dumps({t:c(t).task_id for t in " + repr(tuple(GOLDENS)) + "},sort_keys=True))")
        expected = {task: value[1] for task, value in GOLDENS.items()}
        for seed in ("17", "923"):
            result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                                    env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(json.loads(result.stdout), expected)

    def test_independent_goldens(self):
        for task, (size, digest) in GOLDENS.items():
            canonical, actual = independent(task)
            self.assertEqual((len(canonical), actual), (size, digest))
            self.assertEqual(create_training_task_identity(task).task_digest, actual)
            self.assertFalse(canonical.startswith(b"\xef\xbb\xbf"))
            self.assertFalse(canonical.endswith(b"\n"))

    def test_missing_fields(self):
        for field in self.wire():
            wire = self.wire()
            del wire[field]
            self.invalid(training_task_identity_from_dict, wire)

    def test_extra_fields(self):
        for field in ("domain", "model", "adapter", "capability", "device", "dataset", "authorization"):
            self.invalid(training_task_identity_from_dict, self.wire(**{field: "injected"}))

    def test_top_level_and_mapping_types(self):
        class DictSubclass(dict):
            pass
        for value in (None, True, 1, [], (), "{}", UserDict(self.wire()), DictSubclass(self.wire())):
            self.invalid(training_task_identity_from_dict, value)
        for raw in ("[]", "null", "1", "true", '"text"'):
            self.invalid(training_task_identity_from_json, raw)
        for value in (None, {}, bytearray(b"{}"), memoryview(b"{}")):
            self.invalid(training_task_identity_from_json, value)
        class StrSubclass(str):
            pass
        class BytesSubclass(bytes):
            pass
        for value in (StrSubclass("{}"), BytesSubclass(b"{}")):
            self.invalid(training_task_identity_from_json, value)

    def test_schema_primitive_types(self):
        class Schema(IntEnum):
            ONE = 1
        for value in (True, False, 1.0, "1", None, Schema.ONE):
            self.invalid(training_task_identity_from_dict, self.wire(schema_version=value))

    def test_unsupported_integer_schemas(self):
        for value in (0, -1, 2, 10 ** 10000):
            self.error("unsupported_training_task_schema", training_task_identity_from_dict,
                       self.wire(schema_version=value))

    def test_task_primitive_types(self):
        class Task(str):
            pass
        for value in (None, True, 1, [], {}, b"object_detection", Task("object_detection")):
            self.invalid(create_training_task_identity, value)
            self.invalid(training_task_identity_from_dict, self.wire(task_kind=value))

    def test_unknown_task_strings(self):
        for value in ("", "Object_Detection", "object detection", "object-detection", " detection ",
                      "yolo_detection", "detection", "YOLO", "ultralytics", "torch", "object_detection ",
                      " semantic_segmentation", "x" * 64):
            self.error("unsupported_training_task", create_training_task_identity, value)
            self.error("unsupported_training_task", training_task_identity_from_dict, self.wire(task_kind=value))

    def test_hash_shape_and_types(self):
        class Digest(str):
            pass
        for field in ("task_id", "task_digest"):
            for value in (None, 1, True, b"0" * 64, "", "0" * 63, "0" * 65, "A" * 64,
                          "g" * 64, "0" * 64 + "\n", Digest("0" * 64)):
                self.invalid(training_task_identity_from_dict, self.wire(**{field: value}))

    def test_digest_mismatches(self):
        swapped = GOLDENS["instance_segmentation"][1]
        for wire in (self.wire(task_id="0" * 64), self.wire(task_digest="0" * 64),
                     self.wire(task_id="0" * 64, task_digest="0" * 64),
                     self.wire(task_id=swapped, task_digest=swapped),
                     self.wire(task_kind="semantic_segmentation")):
            self.error("training_task_digest_mismatch", training_task_identity_from_dict, wire)

    def test_duplicate_keys_all_depths(self):
        with patch.object(module, "training_task_identity_from_dict", side_effect=AssertionError("wire decoder reached")):
            for raw in ('{"schema_version":1,"schema_version":2}',
                        '{"extra":{"a":1,"a":2}}', '{"extra":[{"nested":{"a":1,"a":2}}]}'):
                self.invalid(training_task_identity_from_json, raw)
        raw = json.dumps(self.wire())[:-1] + ',"task_kind":"object_detection"}'
        self.invalid(training_task_identity_from_json, raw)

    def test_malformed_and_trailing_json(self):
        for raw in ("", "{", "{bad}", '{"a":}', json.dumps(self.wire()) + "{}",
                    json.dumps(self.wire()) + " text", '{"a":"\\x00"}'):
            self.invalid(training_task_identity_from_json, raw)

    def test_utf8_bom_and_surrogates(self):
        for raw in (b"\xff", b"\xc0\xaf", b"\xef\xbb\xbf{}", "\ufeff{}", "\ud800", "\udfff"):
            self.invalid(training_task_identity_from_json, raw)
        raw = json.dumps(self.wire(task_kind="\ud800"))
        self.error("unsupported_training_task", training_task_identity_from_json, raw)

    def test_nonfinite_and_numeric_overflow(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            raw = json.dumps(self.wire()).replace('"schema_version": 1', '"schema_version": ' + token)
            self.invalid(training_task_identity_from_json, raw)
        for token in ("NaN", "Infinity", "-Infinity"):
            self.invalid(training_task_identity_from_json, '{"extra":[' + token + "]}")

    def test_size_depth_and_giant_tokens(self):
        for raw in (" " * 4097, b" " * 4097, "é" * 2049, "[" * 1500 + "0" + "]" * 1500,
                    '{"schema_version":' + "9" * 5000 + "}", json.dumps(self.wire(task_kind="x" * 4000))):
            self.invalid(training_task_identity_from_json, raw)
        self.invalid(create_training_task_identity, "x" * 65)
        self.invalid(training_task_identity_from_dict, self.wire(task_kind="x" * 100000))
        raw = json.dumps(self.wire()).replace('"schema_version": 1', '"schema_version": ' + "9" * 1000)
        self.error("unsupported_training_task_schema", training_task_identity_from_json, raw)
        previous_limit = sys.get_int_max_str_digits()
        try:
            sys.set_int_max_str_digits(640)
            self.invalid(training_task_identity_from_json, raw)
        finally:
            sys.set_int_max_str_digits(previous_limit)
        padded = json.dumps(self.wire())
        self.assertEqual(training_task_identity_from_json(padded + " " * (4096 - len(padded))),
                         training_task_identity_from_dict(self.wire()))

    def test_precedence_privacy_and_error_propagation(self):
        cases = [(self.wire(schema_version=2, extra="secret"), "invalid_training_task_identity"),
                 (self.wire(schema_version=True, task_kind="unknown"), "invalid_training_task_identity"),
                 (self.wire(schema_version=2, task_kind=None), "unsupported_training_task_schema"),
                 (self.wire(task_kind=None, task_id=None), "invalid_training_task_identity"),
                 (self.wire(task_kind="x" * 65, task_id=None), "invalid_training_task_identity"),
                 (self.wire(task_kind="private-path-secret", task_id=None), "unsupported_training_task"),
                 (self.wire(task_id="0" * 64, task_digest=None), "invalid_training_task_identity"),
                 (self.wire(task_id="0" * 64), "training_task_digest_mismatch")]
        for wire, code in cases:
            error = self.error(code, training_task_identity_from_dict, wire)
            self.assertNotIn("secret", str(error))
            self.error(code, training_task_identity_from_json, json.dumps(wire))
            if "extra" not in wire:
                self.error(code, lambda w: TrainingTaskIdentity(**w), wire)
        with patch.object(module.json, "loads", side_effect=RuntimeError("programmer defect")):
            with self.assertRaisesRegex(RuntimeError, "programmer defect"):
                training_task_identity_from_json("{}")

    def test_mutation_independence(self):
        original = self.wire()
        value = training_task_identity_from_dict(original)
        original["task_kind"] = "semantic_segmentation"
        exported = value.to_dict()
        exported.clear()
        payload = value.semantic_payload()
        payload["schema_version"] = 200
        self.assertEqual(value.to_dict(), self.wire())
        self.assertEqual(value.semantic_payload()["schema_version"], 1)

    def test_nonclaims(self):
        value = create_training_task_identity("object_detection")
        self.assertEqual([f.name for f in fields(value)], ["schema_version", "task_kind", "task_id", "task_digest"])
        for name in ("can_train", "is_compatible", "adapter", "model", "checkpoint", "dataset", "device", "authorization"):
            self.assertFalse(hasattr(value, name))
        for phrase in ("annotation sufficiency", "class coverage", "adapter support", "executability",
                       "training readiness/authorization", "full-run reproducibility", "model authenticity",
                       "checkpoint validity/provenance"):
            self.assertIn(phrase, module.__doc__)

    def test_production_imports_stdlib_only(self):
        tree = ast.parse((ROOT / "core/trainer/task_identity.py").read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module)
        self.assertEqual(imports, {"dataclasses", "hashlib", "json", "re"})
        script = """import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch','ultralytics','transformers','numpy','cv2','gui'} or name.startswith('core.models'):
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from core.trainer.task_identity import create_training_task_identity
create_training_task_identity('object_detection')
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True,
                       capture_output=True, text=True, timeout=30)

    def test_no_io_network_process_or_environment_effects(self):
        before = dict(os.environ)
        with ExitStack() as stack:
            for target in ("builtins.open", "pathlib.Path.open", "pathlib.Path.write_text", "pathlib.Path.write_bytes",
                           "pathlib.Path.mkdir", "os.makedirs", "os.getenv", "subprocess.Popen",
                           "socket.socket", "socket.create_connection"):
                stack.enter_context(patch(target, side_effect=AssertionError(target)))
            self.exercise()
        self.assertEqual(dict(os.environ), before)

    def test_no_authority_resolution(self):
        original = __import__
        allowed = {"dataclasses", "hashlib", "json", "re"}
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] not in allowed:
                raise AssertionError("Unexpected authority import: " + name)
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded):
            self.exercise()


if __name__ == "__main__":
    unittest.main()

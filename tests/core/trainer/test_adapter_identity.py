"""Adversarial tests for inert nominal adapter references."""

import ast
from collections import UserDict
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields
from enum import IntEnum, StrEnum
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, ModuleType
import unittest
from unittest.mock import patch

from core.trainer import adapter_identity as module
from core.trainer.adapter_identity import (
    TrainingAdapterIdentity, TrainingAdapterIdentityError,
    create_training_adapter_identity, training_adapter_identity_from_dict,
    training_adapter_identity_from_json,
)


ROOT = Path(__file__).resolve().parents[3]
ADAPTERS = ("ultralytics-yolo-detection", "ultralytics-yolo-segmentation")
MESSAGES = {
    "invalid_training_adapter_identity": "The training adapter identity is invalid.",
    "unsupported_training_adapter_schema": "The training adapter schema is unsupported.",
    "unsupported_training_adapter": "The training adapter is unsupported.",
    "unsupported_training_adapter_contract_version": "The training adapter contract version is unsupported.",
}
CANONICAL = '{"adapter_contract_version":1,"adapter_id":"ultralytics-yolo-detection","schema_version":1}'


class TextSubclass(str):
    pass


class IntegerSubclass(int):
    pass


class IntegerEnum(IntEnum):
    ONE = 1


class AdapterEnum(StrEnum):
    DETECTION = ADAPTERS[0]


class TrainingAdapterIdentityTests(unittest.TestCase):
    def wire(self, **changes):
        value = {"schema_version": 1, "adapter_id": ADAPTERS[0], "adapter_contract_version": 1}
        value.update(changes)
        return value

    def error(self, code, callback, value):
        with self.assertRaises(TrainingAdapterIdentityError) as raised:
            callback(value)
        self.assertEqual(raised.exception.code, code)
        self.assertEqual(str(raised.exception), MESSAGES[code])
        return raised.exception

    def invalid(self, callback, value):
        return self.error("invalid_training_adapter_identity", callback, value)

    def all_paths(self, wire, code):
        self.error(code, training_adapter_identity_from_dict, wire)
        self.error(code, lambda w: TrainingAdapterIdentity(**w), wire)
        if wire["schema_version"] == 1 and type(wire["schema_version"]) is int:
            self.error(code, lambda w: create_training_adapter_identity(
                w["adapter_id"], adapter_contract_version=w["adapter_contract_version"]), wire)

    def exercise(self, api=module):
        for adapter in ADAPTERS:
            value = api.create_training_adapter_identity(adapter)
            self.assertEqual(api.training_adapter_identity_from_dict(value.to_dict()), value)
            self.assertEqual(api.training_adapter_identity_from_json(value.to_json()), value)
            self.assertEqual(api.training_adapter_identity_from_json(value.to_json().encode("utf-8")), value)
            self.assertEqual(api.TrainingAdapterIdentity(**value.to_dict()), value)

    def test_exact_nominal_vocabulary_and_nonclaims(self):
        self.assertEqual(module._ADAPTER_IDS, frozenset(ADAPTERS))
        self.assertIs(type(module._ADAPTER_IDS), frozenset)
        self.assertEqual(module.TRAINING_ADAPTER_IDENTITY_SCHEMA_VERSION, 1)
        self.assertEqual([f.name for f in fields(TrainingAdapterIdentity)],
                         ["schema_version", "adapter_id", "adapter_contract_version"])
        public = {name for name in vars(module) if not name.startswith("_")}
        self.assertEqual(public, {"dataclass", "json", "TRAINING_ADAPTER_IDENTITY_SCHEMA_VERSION",
                                 "TrainingAdapterIdentityError", "TrainingAdapterIdentity",
                                 "create_training_adapter_identity", "training_adapter_identity_from_dict",
                                 "training_adapter_identity_from_json"})
        for adapter in ADAPTERS:
            value = create_training_adapter_identity(adapter)
            for name in ("task", "task_kind", "family", "model", "framework", "package_version",
                         "implementation_revision", "config", "capability", "can_train", "is_compatible",
                         "digest", "domain", "to_bytes", "register", "backend", "__dict__"):
                self.assertFalse(hasattr(value, name), name)
        for phrase in ("no task/model/family compatibility", "framework installation",
                       "runtime capability", "config validity", "training readiness",
                       "not a package version", "do not instantiate executable"):
            self.assertIn(phrase, module.__doc__)

    def test_exact_supported_pairs(self):
        self.assertEqual(module._SUPPORTED_PAIRS, frozenset((name, 1) for name in ADAPTERS))
        self.assertIs(type(module._SUPPORTED_PAIRS), frozenset)
        for name in ADAPTERS:
            value = create_training_adapter_identity(name, adapter_contract_version=1)
            self.assertEqual((value.adapter_id, value.adapter_contract_version), (name, 1))

    def test_builder_constructor_parity_and_call_errors(self):
        self.exercise()
        for wire, code in ((self.wire(schema_version=2), "unsupported_training_adapter_schema"),
                           (self.wire(adapter_id="unavailable"), "unsupported_training_adapter"),
                           (self.wire(adapter_contract_version=2), "unsupported_training_adapter_contract_version")):
            self.all_paths(wire, code)
        for call in (lambda: TrainingAdapterIdentity(),
                     lambda: TrainingAdapterIdentity(**self.wire(extra=True)),
                     lambda: create_training_adapter_identity(),
                     lambda: create_training_adapter_identity(ADAPTERS[0], 1),
                     lambda: create_training_adapter_identity(ADAPTERS[0], task="object_detection")):
            with self.assertRaises(TypeError) as raised:
                call()
            self.assertNotIsInstance(raised.exception, TrainingAdapterIdentityError)

    def test_adapter_primitive_subclass_rejection(self):
        for value in (None, True, 1, 1.0, [], {}, b"ultralytics-yolo-detection",
                      TextSubclass(ADAPTERS[0]), AdapterEnum.DETECTION):
            with self.subTest(kind=type(value).__name__):
                self.all_paths(self.wire(adapter_id=value), "invalid_training_adapter_identity")

    def test_alias_case_whitespace_rejection(self):
        for value in (ADAPTERS[0].upper(), ADAPTERS[0].title(), " " + ADAPTERS[0], ADAPTERS[0] + " ",
                      ADAPTERS[0] + "\n", "ultralytics_yolo_detection", "yolo-detection", "detection",
                      "object_detection", "instance_segmentation", "semantic_segmentation"):
            with self.subTest(alias=value):
                self.all_paths(self.wire(adapter_id=value), "unsupported_training_adapter")

    def test_unknown_and_oversized_ids(self):
        for value in ("", "unknown", "é" * 64, "x" * 64):
            self.all_paths(self.wire(adapter_id=value), "unsupported_training_adapter")
        for value in ("x" * 65, "é" * 65, "x" * 100000):
            self.all_paths(self.wire(adapter_id=value), "invalid_training_adapter_identity")

    def test_exact_dict_container(self):
        class DictSubclass(dict):
            pass
        for value in (None, True, 1, "{}", [], tuple(self.wire().items()), UserDict(self.wire()),
                      DictSubclass(self.wire()), MappingProxyType(self.wire())):
            self.invalid(training_adapter_identity_from_dict, value)

    def test_exact_string_keys(self):
        for field in self.wire():
            wire = self.wire()
            wire[TextSubclass(field)] = wire.pop(field)
            self.invalid(training_adapter_identity_from_dict, wire)
        for key in (None, True, 1, b"schema_version"):
            wire = self.wire()
            wire[key] = wire.pop("schema_version")
            self.invalid(training_adapter_identity_from_dict, wire)

    def test_all_missing_fields(self):
        for field in self.wire():
            wire = self.wire()
            del wire[field]
            self.invalid(training_adapter_identity_from_dict, wire)
            self.invalid(training_adapter_identity_from_json, json.dumps(wire))

    def test_extra_authority_fields(self):
        for field in ("task", "task_kind", "framework", "family", "model", "support", "capability",
                      "config", "implementation", "module", "package_version", "digest", "domain"):
            with self.subTest(field=field):
                wire = self.wire(**{field: "private-value"})
                self.invalid(training_adapter_identity_from_dict, wire)
                self.invalid(training_adapter_identity_from_json, json.dumps(wire))

    def test_schema_primitives(self):
        for value in (True, False, 1.0, "1", None, [], {}, IntegerSubclass(1), IntegerEnum.ONE):
            self.all_paths(self.wire(schema_version=value), "invalid_training_adapter_identity")

    def test_unsupported_schema_and_direct_integer_bounds(self):
        for value in (0, -1, 2, 9_999_999_999, -9_999_999_999):
            self.all_paths(self.wire(schema_version=value), "unsupported_training_adapter_schema")
        for value in (10_000_000_000, -10_000_000_000, 10 ** 10000):
            self.all_paths(self.wire(schema_version=value), "invalid_training_adapter_identity")

    def test_contract_version_primitives(self):
        for value in (True, False, 1.0, "1", None, [], {}, IntegerSubclass(1), IntegerEnum.ONE):
            self.all_paths(self.wire(adapter_contract_version=value), "invalid_training_adapter_identity")

    def test_unsupported_contract_epoch_and_bounds(self):
        for adapter in ADAPTERS:
            for epoch in (0, -1, 2, 9_999_999_999, -9_999_999_999):
                self.all_paths(self.wire(adapter_id=adapter, adapter_contract_version=epoch),
                               "unsupported_training_adapter_contract_version")
            for epoch in (10_000_000_000, -10_000_000_000, 10 ** 10000):
                self.all_paths(self.wire(adapter_id=adapter, adapter_contract_version=epoch),
                               "invalid_training_adapter_identity")

    def test_equality_and_local_hash(self):
        first = create_training_adapter_identity(ADAPTERS[0])
        equal = training_adapter_identity_from_dict(self.wire())
        other = create_training_adapter_identity(ADAPTERS[1])
        self.assertEqual(first, equal)
        self.assertEqual(hash(first), hash(equal))
        self.assertNotEqual(first, other)
        self.assertEqual(len({first, equal, other}), 2)

    def test_frozen_assignment(self):
        value = create_training_adapter_identity(ADAPTERS[0])
        for field in fields(value):
            with self.assertRaises(FrozenInstanceError):
                setattr(value, field.name, None)
            with self.assertRaises(FrozenInstanceError):
                delattr(value, field.name)

    def test_fresh_exports_and_input_mutation(self):
        wire = self.wire()
        value = training_adapter_identity_from_dict(wire)
        first, second = value.to_dict(), value.to_dict()
        self.assertIs(type(first), dict)
        self.assertIsNot(first, second)
        first.clear()
        wire["adapter_id"] = ADAPTERS[1]
        self.assertEqual(second, self.wire())
        self.assertEqual(value.to_dict(), self.wire())

    def test_dict_roundtrip(self):
        for name in ADAPTERS:
            value = create_training_adapter_identity(name)
            wire = value.to_dict()
            self.assertEqual(set(wire), {"schema_version", "adapter_id", "adapter_contract_version"})
            self.assertEqual(training_adapter_identity_from_dict(wire), value)
            self.assertEqual(training_adapter_identity_from_dict(dict(reversed(list(wire.items())))), value)

    def test_exact_canonical_json(self):
        for adapter in ADAPTERS:
            value = create_training_adapter_identity(adapter)
            expected = CANONICAL.replace(ADAPTERS[0], adapter)
            self.assertIs(type(value.to_json()), str)
            self.assertEqual(value.to_json(), expected)
            self.assertEqual(value.to_json().encode("utf-8"), expected.encode("utf-8"))
            for raw in (expected, expected.encode("utf-8"), " \n" + json.dumps(value.to_dict(), indent=4) + "\t",
                        json.dumps(dict(reversed(list(value.to_dict().items()))))):
                self.assertEqual(training_adapter_identity_from_json(raw).to_json(), expected)
            with patch.object(module.json, "dumps", wraps=json.dumps) as dumps:
                value.to_json()
                self.assertEqual(dumps.call_args.kwargs, {"sort_keys": True, "ensure_ascii": False,
                                                         "allow_nan": False, "separators": (",", ":")})

    def test_json_exact_input_and_top_level_shapes(self):
        class BytesSubclass(bytes):
            pass
        class PretendTextMeta(type):
            def __eq__(cls, other):
                return other is str
        class PretendText(str, metaclass=PretendTextMeta):
            pass
        for value in (None, {}, 1, True, bytearray(CANONICAL.encode()), memoryview(CANONICAL.encode()),
                      TextSubclass(CANONICAL), BytesSubclass(CANONICAL.encode()), PretendText(CANONICAL)):
            self.invalid(training_adapter_identity_from_json, value)
        for raw in ("[]", "null", "1", "true", '"text"', "1.0"):
            self.invalid(training_adapter_identity_from_json, raw)
        for field in self.wire():
            for value in ([], {}, [1], {"nested": 1}):
                self.invalid(training_adapter_identity_from_json, json.dumps(self.wire(**{field: value})))

    def test_duplicate_keys_every_depth(self):
        with patch.object(module, "training_adapter_identity_from_dict", side_effect=AssertionError("decoded")):
            for raw in ('{"schema_version":1,"schema_version":2}',
                        '{"extra":{"a":1,"a":2}}', '{"extra":[{"nested":{"a":1,"a":2}}]}'):
                self.invalid(training_adapter_identity_from_json, raw)
        for field, value in self.wire().items():
            raw = CANONICAL[:-1] + "," + json.dumps(field) + ":" + json.dumps(value) + "}"
            self.invalid(training_adapter_identity_from_json, raw)

    def test_malformed_trailing_and_nonfinite_json(self):
        for raw in ("", "{", "{bad}", '{"a":}', CANONICAL + "{}", CANONICAL + " trailing",
                    '{"a":"\\x00"}', '{"schema_version":+1}'):
            self.invalid(training_adapter_identity_from_json, raw)
        for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1.0"):
            self.invalid(training_adapter_identity_from_json, '{"extra":[' + token + "]}")
            self.invalid(training_adapter_identity_from_json, CANONICAL.replace('"schema_version":1',
                         '"schema_version":' + token))

    def test_utf8_bom_literal_and_escaped_surrogates(self):
        for raw in (b"\xff", b"\xc0\xaf", b"\xed\xa0\x80", b"\xef\xbb\xbf" + CANONICAL.encode(),
                    "\ufeff" + CANONICAL, "\ud800", "\udfff"):
            self.invalid(training_adapter_identity_from_json, raw)
        for surrogate in ("\ud800", "\udfff", "\ud800x", "x\udfff"):
            wire = self.wire(adapter_id=surrogate)
            self.invalid(training_adapter_identity_from_dict, wire)
            for raw in (json.dumps(wire), json.dumps(wire).encode("utf-8")):
                self.invalid(training_adapter_identity_from_json, raw)
            self.invalid(training_adapter_identity_from_json, json.dumps(wire, ensure_ascii=False))
        self.error("unsupported_training_adapter", training_adapter_identity_from_json,
                   json.dumps(self.wire(adapter_id="\U0001f600")))

    def test_json_byte_character_boundaries_before_parse(self):
        padded = CANONICAL + " " * (4096 - len(CANONICAL))
        for raw in (padded, padded.encode("utf-8")):
            self.assertEqual(training_adapter_identity_from_json(raw).to_json(), CANONICAL)
        with patch.object(module.json, "loads", side_effect=AssertionError("parsed before bounds")):
            for raw in (padded + " ", (padded + " ").encode("utf-8"), "é" * 2049, " " * 4097):
                self.invalid(training_adapter_identity_from_json, raw)
        # An unknown multibyte ID is still within the parser byte limit here.
        base = json.dumps(self.wire(adapter_id="é"), ensure_ascii=False)
        at_limit = base + " " * (4096 - len(base.encode("utf-8")))
        self.error("unsupported_training_adapter", training_adapter_identity_from_json, at_limit)
        with patch.object(module.json, "loads", side_effect=AssertionError("parsed before bounds")):
            self.invalid(training_adapter_identity_from_json, at_limit + " ")

    def test_signed_integer_token_bound_before_conversion(self):
        for field, code in (("schema_version", "unsupported_training_adapter_schema"),
                            ("adapter_contract_version", "unsupported_training_adapter_contract_version")):
            for token in ("9999999999", "-9999999999"):
                raw = CANONICAL.replace('"' + field + '":1', '"' + field + '":' + token)
                self.error(code, training_adapter_identity_from_json, raw)
            for token in ("10000000000", "-10000000000", "9" * 1000):
                raw = CANONICAL.replace('"' + field + '":1', '"' + field + '":' + token)
                def bounded_int(parsed_token):
                    self.assertLessEqual(len(parsed_token.lstrip("-+")), 10)
                    return int(parsed_token)
                with patch.object(module, "int", side_effect=bounded_int, create=True):
                    self.invalid(training_adapter_identity_from_json, raw)
        self.invalid(training_adapter_identity_from_json, '{"extra":[' + "9" * 1000 + "]}")
        for token in ("+9999999999", "+10000000000"):
            self.invalid(training_adapter_identity_from_json, '{"schema_version":' + token + "}")

    def test_excessive_nesting(self):
        self.invalid(training_adapter_identity_from_json, "[" * 1500 + "0" + "]" * 1500)
        with patch.object(module.json, "loads", side_effect=RecursionError("private nested payload")):
            self.invalid(training_adapter_identity_from_json, CANONICAL)

    def test_error_privacy_precedence_and_programmer_defects(self):
        self.assertEqual(module._MESSAGES, MESSAGES)
        cases = (
            (self.wire(schema_version=2, extra="private-path"), "invalid_training_adapter_identity"),
            (self.wire(schema_version=True, adapter_id="private-path"), "invalid_training_adapter_identity"),
            (self.wire(schema_version=2, adapter_id=None), "invalid_training_adapter_identity"),
            (self.wire(schema_version=2, adapter_contract_version=True), "invalid_training_adapter_identity"),
            (self.wire(adapter_id="private-path", adapter_contract_version=None), "invalid_training_adapter_identity"),
            (self.wire(schema_version=2, adapter_id="private-path", adapter_contract_version=2),
             "unsupported_training_adapter_schema"),
            (self.wire(adapter_id="private-path", adapter_contract_version=2), "unsupported_training_adapter"),
            (self.wire(adapter_contract_version=2), "unsupported_training_adapter_contract_version"),
        )
        for wire, code in cases:
            self.error(code, training_adapter_identity_from_dict, wire)
            self.error(code, training_adapter_identity_from_json, json.dumps(wire))
            if "extra" not in wire:
                self.all_paths(wire, code)
        for defect in (RuntimeError("private programmer defect"), ValueError("private programmer defect")):
            with patch.object(module.json, "loads", side_effect=defect):
                with self.assertRaises(type(defect)) as raised:
                    training_adapter_identity_from_json(CANONICAL)
                self.assertIs(raised.exception, defect)
            with patch.object(module, "training_adapter_identity_from_dict", side_effect=defect):
                with self.assertRaises(type(defect)) as raised:
                    training_adapter_identity_from_json(CANONICAL)
                self.assertIs(raised.exception, defect)

    def test_fresh_process_import_isolation(self):
        tree = ast.parse((ROOT / "core/trainer/adapter_identity.py").read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module)
        self.assertEqual(imports, {"dataclasses", "json"})
        script = """import builtins, dataclasses, json, os, pathlib, socket, subprocess
from contextlib import ExitStack
from unittest.mock import patch
import core.trainer
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch','ultralytics','numpy','cv2','fastapi','gui','models'}:
        raise AssertionError(name)
    if name.startswith('core.models') or name.startswith(('core.trainer.task_', 'core.trainer.snapshot',
        'core.trainer.materialized', 'core.trainer.dataset', 'core.trainer.checkpoint')):
        raise AssertionError(name)
    return original(name, *args, **kwargs)
def forbidden(*args, **kwargs):
    raise AssertionError('Unexpected effect')
before = dict(os.environ)
with ExitStack() as stack:
    stack.enter_context(patch('builtins.__import__', side_effect=guarded))
    for target in ('builtins.open', 'pathlib.Path.open', 'pathlib.Path.mkdir', 'os.makedirs',
                   'socket.socket', 'socket.create_connection', 'subprocess.Popen', 'os.getenv'):
        stack.enter_context(patch(target, side_effect=forbidden))
    from core.trainer.adapter_identity import create_training_adapter_identity, training_adapter_identity_from_json
    value = create_training_adapter_identity('ultralytics-yolo-detection')
    assert training_adapter_identity_from_json(value.to_json()) == value
assert dict(os.environ) == before
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                       check=True, capture_output=True, text=True, timeout=30)

    def test_no_effects_import_build_decode_export(self):
        source = (ROOT / "core/trainer/adapter_identity.py").read_text(encoding="utf-8")
        code = compile(source, "<adapter-identity-isolation>", "exec")
        isolated = ModuleType("_adapter_identity_isolation")
        before = dict(os.environ)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {isolated.__name__: isolated}))
            for target in ("builtins.open", "pathlib.Path.open", "pathlib.Path.write_text", "pathlib.Path.write_bytes",
                           "pathlib.Path.mkdir", "os.makedirs", "os.mkdir", "os.stat", "os.listdir", "os.scandir",
                           "os.getenv", "os.putenv", "os.unsetenv", "socket.socket", "socket.create_connection",
                           "subprocess.Popen", "os.system"):
                stack.enter_context(patch(target, side_effect=AssertionError(target)))
            exec(code, isolated.__dict__)
            self.exercise(isolated)
            self.exercise()
            for api in (isolated, module):
                with self.assertRaises(api.TrainingAdapterIdentityError):
                    api.create_training_adapter_identity("private-value")
                with self.assertRaises(api.TrainingAdapterIdentityError):
                    api.training_adapter_identity_from_json("{}")
        self.assertEqual(dict(os.environ), before)

    def test_two_process_canonical_json_determinism(self):
        script = ("import json; from core.trainer.adapter_identity import create_training_adapter_identity as c; "
                  "print(json.dumps([[c(n).to_json(),c(n).to_json().encode('utf-8').hex()] for n in "
                  + repr(ADAPTERS) + "]))")
        expected = [[CANONICAL.replace(ADAPTERS[0], name),
                     CANONICAL.replace(ADAPTERS[0], name).encode("utf-8").hex()] for name in ADAPTERS]
        for seed in ("17", "923"):
            result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                                    env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(json.loads(result.stdout), expected)


if __name__ == "__main__":
    unittest.main()

"""Strict semantic identity, canonical fixtures and pure import boundaries."""

import ast
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from core.trainer import model_identity as module


ROOT = Path(__file__).resolve().parents[3]
TOKENS = ("provider_id", "model_family", "model_scale", "architecture_head")
FIELDS = ("schema_version", *TOKENS, "model_id", "model_digest")
VALUES = dict(provider_id="ultralytics", model_family="yolov8", model_scale="n", architecture_head="detect")
GOLDENS = (
    ('{"architecture_head":"detect","domain":"trainer_training_model_identity_v1","model_family":"yolov8","model_scale":"n","provider_id":"ultralytics","schema_version":1}',
     "0dddb58c3f80793093819591567597f591e3dbec2986a0dd20175bdc9c9b7a0e"),
    ('{"architecture_head":"detect","domain":"trainer_training_model_identity_v1","model_family":"yolo11","model_scale":"m","provider_id":"ultralytics","schema_version":1}',
     "683288683dbdafc14a93a46577a2689b066be65746a6f2c5b55dfda92b7575f0"),
    ('{"architecture_head":"instance_segment","domain":"trainer_training_model_identity_v1","model_family":"yolo26","model_scale":"x","provider_id":"ultralytics","schema_version":1}',
     "f48b8d08b75abe4c1dfa6e049ef882a4ea04d281f5ab6c14964e8e6a1bc1c7db"),
)


class String(str):
    pass


class Integer(int):
    pass


class Dictionary(dict):
    pass


def run_script(script, seed=None):
    env = dict(os.environ)
    if seed is not None:
        env["PYTHONHASHSEED"] = str(seed)
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                            env=env, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout


def check_import_isolation(test, target, allowed_imports, provider=False):
    path = ROOT / (target.replace(".", "/") + ".py")
    imports = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.update(node.module + "." + alias.name
                           if node.module in ("core.trainer", "models.ultralytics.train")
                           else node.module for alias in node.names)
    test.assertEqual(imports, allowed_imports)
    script = '''import importlib.abc, sys
ALLOWED = {'models', 'models.ultralytics', 'models.ultralytics.train',
           'models.ultralytics.train.training_config', 'models.ultralytics.train.model_support'}
def forbidden(name):
    return (name.split('.')[0] in {'ultralytics','torch','numpy','PIL','cv2','gui','fastapi','backend'}
            or name.startswith('core.models')
            or (name.split('.')[0] == 'models' and (not PROVIDER or name not in ALLOWED)))
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if forbidden(fullname):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import importlib
importlib.import_module(TARGET)
assert not any(forbidden(name) for name in sys.modules)
'''.replace("PROVIDER", repr(provider)).replace("TARGET", repr(target))
    run_script(script)


def check_no_effects(test, target, exercise):
    source = (ROOT / (target.replace(".", "/") + ".py")).read_text(encoding="utf-8")
    code = compile(source, "<pure-contract>", "exec")
    isolated = ModuleType("_pure_model_contract")
    before = dict(os.environ)

    class ForbiddenEnvironment:
        def forbidden(self, *args, **kwargs):
            raise AssertionError("Environment access")
        __getitem__ = __setitem__ = __delitem__ = __iter__ = __len__ = get = forbidden

    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {isolated.__name__: isolated}))
        for name in ("builtins.open", "pathlib.Path.open", "pathlib.Path.read_bytes",
                     "pathlib.Path.read_text", "pathlib.Path.write_text", "pathlib.Path.write_bytes",
                     "pathlib.Path.mkdir", "os.makedirs", "os.mkdir", "os.stat", "os.listdir",
                     "os.scandir", "os.getenv", "os.putenv", "os.unsetenv", "socket.socket",
                     "socket.create_connection", "subprocess.Popen", "os.system"):
            stack.enter_context(patch(name, side_effect=AssertionError(name)))
        stack.enter_context(patch("os.environ", ForbiddenEnvironment()))
        exec(code, isolated.__dict__)
        exercise(isolated)
    test.assertEqual(dict(os.environ), before)


class TrainingModelIdentityTests(unittest.TestCase):
    def build(self, **changes):
        return module.create_training_model_identity(**{**VALUES, **changes})

    def wire(self, **changes):
        return {**self.build().to_dict(), **changes}

    def reject(self, callback, code="invalid_training_model_identity"):
        with self.assertRaises(module.TrainingModelIdentityError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def reject_wire(self, **changes):
        return self.reject(lambda: module.training_model_identity_from_dict(self.wire(**changes)))

    def golden(self, index):
        payload, digest = GOLDENS[index]
        semantics = json.loads(payload)
        value = self.build(**{key: semantics[key] for key in TOKENS})
        canonical = json.dumps(value.semantic_payload(), ensure_ascii=False, allow_nan=False,
                               sort_keys=True, separators=(",", ":"))
        self.assertEqual(canonical, payload)
        self.assertEqual(hashlib.sha256(payload.encode("utf-8")).hexdigest(), digest)
        self.assertEqual((value.model_id, value.model_digest), (digest, digest))
        self.assertEqual(module.training_model_identity_from_dict(value.to_dict()), value)

    def test_golden_yolov8_n_detect(self):
        self.golden(0)

    def test_golden_yolo11_m_detect(self):
        self.golden(1)

    def test_golden_yolo26_x_instance_segment(self):
        self.golden(2)

    def test_generic_namespace_tokens(self):
        value = self.build(provider_id="other-provider", model_family="future_2",
                           model_scale="default", architecture_head="semantic_segment")
        self.assertEqual(module.training_model_identity_from_json(value.to_json()), value)

    def test_exact_wire_and_payload_fields(self):
        self.assertEqual(tuple(field.name for field in fields(module.TrainingModelIdentity)), FIELDS)
        self.assertEqual(set(self.build().to_dict()), set(FIELDS))
        self.assertEqual(set(self.build().semantic_payload()), {"domain", "schema_version", *TOKENS})
        self.assertEqual(self.build().to_json(), json.dumps(self.wire(), sort_keys=True,
                                                         separators=(",", ":")))
        with self.assertRaises(TypeError):
            module.TrainingModelIdentity()
        for key in TOKENS:
            with self.subTest(key=key), self.assertRaises(TypeError):
                module.create_training_model_identity(**{k: v for k, v in VALUES.items() if k != key})

    def test_each_semantic_field_changes_digest(self):
        for key in TOKENS:
            with self.subTest(key=key):
                self.assertNotEqual(self.build(**{key: "other"}).model_digest, self.build().model_digest)

    def test_repeated_construction_equality(self):
        self.assertEqual(self.build(), self.build())
        self.assertEqual(hash(self.build()), hash(self.build()))

    def test_domain_and_schema_in_digest(self):
        original = self.build().semantic_payload()
        for key, value in (("domain", "other"), ("schema_version", 2)):
            encoded = json.dumps({**original, key: value}, sort_keys=True, separators=(",", ":")).encode()
            self.assertNotEqual(hashlib.sha256(encoded).hexdigest(), self.build().model_digest)

    def test_frozen_assignment(self):
        with self.assertRaises(FrozenInstanceError):
            self.build().model_scale = "s"

    def test_slots_no_dynamic_attributes(self):
        self.assertFalse(hasattr(self.build(), "__dict__"))
        with self.assertRaises((TypeError, AttributeError)):
            self.build().extra = 1

    def test_subclass_rejected(self):
        with self.assertRaises(TypeError):
            type("Child", (module.TrainingModelIdentity,), {})

    def test_semantic_payload_detached(self):
        value = self.build()
        result = value.semantic_payload()
        result.clear()
        self.assertEqual(value, self.build())
        self.assertIsNot(value.semantic_payload(), value.semantic_payload())

    def test_wire_dict_detached(self):
        wire = self.wire()
        value = module.training_model_identity_from_dict(wire)
        wire.clear()
        exported = value.to_dict()
        exported.clear()
        self.assertEqual(value, self.build())

    def test_schema_builtin_integer_only(self):
        for value in (True, False, 1.0, "1", None, Integer(1), 10**10, -(10**10)):
            with self.subTest(value=value):
                self.reject_wire(schema_version=value)

    def test_semantic_tokens_builtin_strings_only(self):
        for key in TOKENS:
            for value in (None, True, 1, 1.0, b"n", [], {}, String(VALUES[key])):
                with self.subTest(key=key, value=value):
                    self.reject(lambda: self.build(**{key: value}))
                    self.reject_wire(**{key: value})

    def test_token_length_boundaries(self):
        for key in TOKENS:
            for length in (0, 1, 64, 65):
                with self.subTest(key=key, length=length):
                    if length in (1, 64):
                        self.assertEqual(getattr(self.build(**{key: "a" * length}), key), "a" * length)
                    else:
                        self.reject(lambda: self.build(**{key: "a" * length}))

    def test_token_grammar_case_and_alias_noncoercion(self):
        bad = ("N", " n", "n ", "a.b", "a/b", "a\\b", "é", "a--b", "a__b", "a-_b", "-a", "a_", "1a", "a\n")
        for key in TOKENS:
            for value in bad:
                with self.subTest(key=key, value=value):
                    self.reject(lambda: self.build(**{key: value}))
        self.assertEqual(self.build(model_family="yolov11").model_family, "yolov11")

    def test_digest_builtin_strings_only(self):
        for key in ("model_id", "model_digest"):
            for value in (None, 1, True, b"a" * 64, String("a" * 64)):
                with self.subTest(key=key, value=value):
                    self.reject_wire(**{key: value})

    def test_digest_lower_hex_format(self):
        for key in ("model_id", "model_digest"):
            for value in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n"):
                with self.subTest(key=key, value=value):
                    self.reject_wire(**{key: value})

    def test_unsupported_schema(self):
        for schema in (-9_999_999_999, -1, 0, 2, 9_999_999_999):
            with self.subTest(schema=schema):
                self.reject(lambda: module.training_model_identity_from_dict(self.wire(schema_version=schema)),
                            "unsupported_training_model_schema")

    def test_id_digest_disagreement(self):
        for key in ("model_id", "model_digest"):
            self.reject(lambda: module.training_model_identity_from_dict(self.wire(**{key: "0" * 64})),
                        "training_model_digest_mismatch")

    def test_digest_recomputation_mismatch(self):
        self.reject(lambda: module.training_model_identity_from_dict(
            self.wire(model_id="0" * 64, model_digest="0" * 64)), "training_model_digest_mismatch")

    def test_semantic_field_tampering(self):
        for key in TOKENS:
            self.reject(lambda: module.training_model_identity_from_dict(self.wire(**{key: "other"})),
                        "training_model_digest_mismatch")

    def test_dict_builtin_root_only(self):
        for value in (Dictionary(self.wire()), [], (), None, self.build()):
            self.reject(lambda: module.training_model_identity_from_dict(value))

    def test_dict_builtin_keys_only(self):
        wire = {String(key): value for key, value in self.wire().items()}
        self.reject(lambda: module.training_model_identity_from_dict(wire))
        self.reject(lambda: module.training_model_identity_from_dict({**self.wire(), 1: "x"}))

    def test_dict_missing_extra_and_nested_fields(self):
        for key in FIELDS:
            wire = self.wire()
            del wire[key]
            self.reject(lambda: module.training_model_identity_from_dict(wire))
            self.reject_wire(**{key: {"nested": 1}})
        self.reject_wire(domain=module.TRAINING_MODEL_IDENTITY_DOMAIN)

    def test_json_builtin_input_only(self):
        for value in (None, self.wire(), bytearray(b"{}"), String("{}"), type("Bytes", (bytes,), {})(b"{}")):
            self.reject(lambda: module.training_model_identity_from_json(value))

    def test_json_str_bytes_roundtrip(self):
        for value in (self.build().to_json(), self.build().to_json().encode()):
            self.assertEqual(module.training_model_identity_from_json(value), self.build())

    def test_json_whitespace_key_order_canonicalizes(self):
        encoded = json.dumps(dict(reversed(list(self.wire().items()))), indent=2)
        self.assertEqual(module.training_model_identity_from_json(encoded).to_json(), self.build().to_json())

    def test_json_malformed_and_trailing_data(self):
        for value in ("", "{", "[]", "null", "true", "{}{}", self.build().to_json() + "x", '{"x":01}'):
            self.reject(lambda: module.training_model_identity_from_json(value))

    def test_json_duplicate_keys_all_depths(self):
        for value in ('{"schema_version":1,' + self.build().to_json()[1:],
                      '{"x":{"a":1,"a":2}}', '{"x":[{"a":1,"a":2}]}'):
            self.reject(lambda: module.training_model_identity_from_json(value))

    def test_json_invalid_utf8(self):
        for value in (b"\xff", b'{"x":"\xc0\xaf"}', b'{"x":"\xed\xa0\x80"}'):
            self.reject(lambda: module.training_model_identity_from_json(value))

    def test_json_bom_rejected(self):
        for value in ("\ufeff" + self.build().to_json(), b"\xef\xbb\xbf" + self.build().to_json().encode()):
            self.reject(lambda: module.training_model_identity_from_json(value))
        self.reject_wire(provider_id="\ufeffultralytics")

    def test_json_literal_escaped_surrogates(self):
        for value in ('{"x":"\ud800"}', '{"x":"\\ud800"}', '{"\\udfff":1}',
                      json.dumps(self.wire(provider_id="\ud800"))):
            self.reject(lambda: module.training_model_identity_from_json(value))

    def test_json_nonfinite_numbers(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            self.reject(lambda: module.training_model_identity_from_json('{"x":' + value + '}'))

    def test_json_float_numbers(self):
        for value in ("1.0", "1e0", "1e999", "-0.0"):
            self.reject(lambda: module.training_model_identity_from_json('{"schema_version":' + value + '}'))

    def test_json_integer_token_limit(self):
        for value in ("9999999999", "-9999999999"):
            encoded = self.build().to_json().replace('"schema_version":1', '"schema_version":' + value)
            self.reject(lambda: module.training_model_identity_from_json(encoded), "unsupported_training_model_schema")
        for value in ("99999999999", "-99999999999", "9" * 500):
            self.reject(lambda: module.training_model_identity_from_json('{"x":' + value + '}'))

    def test_json_byte_cap_boundary(self):
        value = self.build().to_json()
        for binary in (False, True):
            padded = value + " " * (4096 - len(value))
            if binary:
                padded = padded.encode()
            self.assertEqual(module.training_model_identity_from_json(padded), self.build())
            with patch.object(module.json, "loads", side_effect=AssertionError("parsed oversized input")):
                self.reject(lambda: module.training_model_identity_from_json(padded + (b" " if binary else " ")))
        with patch.object(module.json, "loads", side_effect=AssertionError("parsed oversized UTF-8")):
            self.reject(lambda: module.training_model_identity_from_json("é" * 2049))

    def test_json_depth_cap_before_parse(self):
        parser = module.json.loads
        with patch.object(module.json, "loads", wraps=parser) as called:
            self.reject(lambda: module.training_model_identity_from_json("[" * 8 + "0" + "]" * 8))
            self.assertEqual(called.call_count, 1)
        with patch.object(module.json, "loads", side_effect=AssertionError("parsed depth nine")):
            self.reject(lambda: module.training_model_identity_from_json("[" * 9 + "0" + "]" * 9))

    def test_json_depth_scanner_quote_escapes(self):
        parser = module.json.loads
        for text in ("[" * 20, 'a\\"' + "[" * 20, 'a"' + "}" * 20):
            with patch.object(module.json, "loads", wraps=parser) as called:
                self.reject(lambda: module.training_model_identity_from_json(json.dumps(self.wire(model_family=text))))
                self.assertEqual(called.call_count, 1)

    def test_fixed_non_echoing_errors(self):
        error = self.reject(lambda: self.build(model_family="PRIVATE/path"))
        self.assertEqual(str(error), "The training model identity is invalid.")
        self.assertIsNone(error.__cause__)
        for code, message in (("unsupported_training_model_schema", "The training model identity schema is unsupported."),
                              ("training_model_digest_mismatch", "The training model identity digest does not match.")):
            self.assertEqual(str(module.TrainingModelIdentityError(code)), message)

    def test_validation_error_precedence(self):
        self.reject_wire(schema_version=2, model_id="wrong")
        self.reject_wire(schema_version=2, model_family=[])
        self.reject(lambda: module.training_model_identity_from_dict(self.wire(schema_version=2, model_id="0" * 64)),
                    "unsupported_training_model_schema")

    def test_forged_objects_export_revalidation(self):
        for name in FIELDS:
            forged = object.__new__(module.TrainingModelIdentity)
            for key, value in self.wire().items():
                if key != name:
                    object.__setattr__(forged, key, value)
            for method in ("semantic_payload", "to_dict", "to_json"):
                self.reject(lambda: getattr(forged, method)())
        mutated = self.build()
        object.__setattr__(mutated, "model_scale", "s")
        for method in ("semantic_payload", "to_dict", "to_json"):
            self.reject(lambda: getattr(mutated, method)(), "training_model_digest_mismatch")
        for method in (module.TrainingModelIdentity.semantic_payload, module.TrainingModelIdentity.to_dict,
                       module.TrainingModelIdentity.to_json):
            self.reject(lambda: method(object()))

    def test_excluded_authorities_absent(self):
        for name in ("checkpoint", "path", "task_kind", "adapter_identity", "epochs", "batch_size", "seed",
                     "dataset", "split", "geometry", "device", "precision", "framework_version", "url",
                     "pretrained", "display_name", "model_lake", "evaluation", "training_supported", "can_train"):
            self.assertFalse(hasattr(self.build(), name))

    def test_hash_seed_determinism(self):
        script = '''import json
from core.trainer.model_identity import create_training_model_identity as b
values = [b(provider_id='ultralytics',model_family=f,model_scale=s,architecture_head=h)
          for f,s,h in [('yolov8','n','detect'),('yolo11','m','detect'),('yolo26','x','instance_segment')]]
print(json.dumps([[v.semantic_payload(),v.model_digest,v.to_json()] for v in values]))
'''
        results = [json.loads(run_script(script, seed)) for seed in (37, 997)]
        self.assertEqual(results[0], results[1])
        self.assertEqual([x[1] for x in results[0]], [x[1] for x in GOLDENS])
        self.assertEqual([json.dumps(x[0], sort_keys=True, separators=(",", ":")) for x in results[0]],
                         [x[0] for x in GOLDENS])

    def test_core_import_allowlist_and_isolation(self):
        check_import_isolation(self, "core.trainer.model_identity", {"dataclasses", "hashlib", "json", "re"})

    def test_no_io_process_network_or_device_effects(self):
        def exercise(api):
            value = api.create_training_model_identity(**VALUES)
            self.assertEqual(api.training_model_identity_from_dict(value.to_dict()), value)
            self.assertEqual(api.training_model_identity_from_json(value.to_json()), value)
            value.semantic_payload()
            with self.assertRaises(api.TrainingModelIdentityError):
                api.training_model_identity_from_json("{}")
        check_no_effects(self, "core.trainer.model_identity", exercise)

    def test_unexpected_programmer_errors_propagate(self):
        for defect in (RuntimeError("PRIVATE"), TypeError("PRIVATE"), MemoryError("PRIVATE"), AssertionError("PRIVATE")):
            with patch.object(module.json, "loads", side_effect=defect):
                with self.assertRaises(type(defect)) as caught:
                    module.training_model_identity_from_json(self.build().to_json())
                self.assertIs(caught.exception, defect)
            with patch.object(module.hashlib, "sha256", side_effect=defect):
                with self.assertRaises(type(defect)) as caught:
                    self.build()
                self.assertIs(caught.exception, defect)


if __name__ == "__main__":
    unittest.main()

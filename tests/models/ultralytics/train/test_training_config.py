"""Adversarial tests for explicit training intent. NO STANDALONE DIGEST JUSTIFIED."""

import ast
from collections import UserDict
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, MISSING, fields
from enum import IntEnum
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from core.trainer import adapter_identity as child
from models.ultralytics.train import training_config as module
from models.ultralytics.train.training_config import (
    UltralyticsYoloTrainingConfig, UltralyticsYoloTrainingConfigError,
    create_ultralytics_yolo_training_config,
    ultralytics_yolo_training_config_from_dict,
    ultralytics_yolo_training_config_from_json,
)


ROOT = Path(__file__).resolve().parents[4]
ADAPTERS = ("ultralytics-yolo-detection", "ultralytics-yolo-segmentation")
CANONICAL = ('{"adapter_identity":{"adapter_contract_version":1,"adapter_id":'
             '"ultralytics-yolo-detection","schema_version":1},"batch_size":4,'
             '"epochs":100,"schema_version":1,"training_seed":42}')
MESSAGES = {
    "invalid_training_config": "The training configuration is invalid.",
    "unsupported_training_config_schema": "The training configuration schema is unsupported.",
    "unsupported_training_config_adapter": "The training configuration adapter is unsupported.",
    "unsupported_training_config_adapter_contract_version": "The training configuration adapter contract version is unsupported.",
    "unsupported_training_config_value": "The training configuration value is unsupported.",
}
LEAKAGE = ("task", "task_kind", "family", "scale", "architecture_head", "checkpoint", "model", "model_family", "model_size", "architecture",
           "geometry_mode", "mask_policy", "image_size", "device", "workers", "amp",
           "pretrained", "patience", "optimizer", "lr", "learning_rate", "augmentation",
           "validation_percent", "seed", "command", "env", "module", "path", "framework",
           "package_version", "capability", "digest", "domain", "config_id")


class IntegerSubclass(int):
    pass


class IntegerEnum(IntEnum):
    ONE = 1


class TextSubclass(str):
    pass


class DictSubclass(dict):
    pass


class BytesSubclass(bytes):
    pass


def raw_adapter(wire):
    """Exact child type with unchecked fields, for consumer revalidation tests."""
    value = object.__new__(child.TrainingAdapterIdentity)
    for name, item in wire.items():
        object.__setattr__(value, name, item)
    return value


class UltralyticsYoloTrainingConfigTests(unittest.TestCase):
    def wire(self, **changes):
        value = {"schema_version": 1, "adapter_identity": {
            "schema_version": 1, "adapter_id": ADAPTERS[0], "adapter_contract_version": 1},
            "epochs": 100, "batch_size": 4, "training_seed": 42}
        value.update(changes)
        return value

    def build(self, api=module, adapter=ADAPTERS[0]):
        return api.create_ultralytics_yolo_training_config(
            child.create_training_adapter_identity(adapter), epochs=100, batch_size=4, training_seed=42)

    def error(self, code, callback, value):
        with self.assertRaises(UltralyticsYoloTrainingConfigError) as raised:
            callback(value)
        error = raised.exception
        self.assertEqual(error.code, code)
        self.assertEqual(str(error), MESSAGES[code])
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__)
        return error

    def invalid(self, callback, value):
        return self.error("invalid_training_config", callback, value)

    def all_paths(self, wire, code):
        self.error(code, ultralytics_yolo_training_config_from_dict, wire)
        obj = {**wire, "adapter_identity": raw_adapter(wire["adapter_identity"])}
        self.error(code, lambda v: UltralyticsYoloTrainingConfig(**v), obj)
        if type(wire["schema_version"]) is int and wire["schema_version"] == 1:
            self.error(code, lambda v: create_ultralytics_yolo_training_config(
                v["adapter_identity"], epochs=v["epochs"], batch_size=v["batch_size"],
                training_seed=v["training_seed"]), obj)

    def exercise(self, api):
        for name in ADAPTERS:
            value = self.build(api, name)
            self.assertEqual(api.ultralytics_yolo_training_config_from_dict(value.to_dict()), value)
            self.assertEqual(api.ultralytics_yolo_training_config_from_json(value.to_json()), value)
            self.assertEqual(api.ultralytics_yolo_training_config_from_json(value.to_json().encode()), value)
            direct = api.UltralyticsYoloTrainingConfig(1, value.adapter_identity, 100, 4, 42)
            self.assertEqual(direct, value)

    def test_public_surface_and_no_defaults(self):
        self.assertEqual(module.ULTRALYTICS_YOLO_TRAINING_CONFIG_SCHEMA_VERSION, 1)
        self.assertEqual([f.name for f in fields(UltralyticsYoloTrainingConfig)],
                         ["schema_version", "adapter_identity", "epochs", "batch_size", "training_seed"])
        for field in fields(UltralyticsYoloTrainingConfig):
            self.assertIs(field.default, MISSING)
            self.assertIs(field.default_factory, MISSING)
        parameters = inspect.signature(create_ultralytics_yolo_training_config).parameters
        self.assertEqual(list(parameters), ["adapter_identity", "epochs", "batch_size", "training_seed"])
        for name, parameter in parameters.items():
            self.assertIs(parameter.default, inspect.Parameter.empty)
            if name != "adapter_identity":
                self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual({name for name in vars(module) if not name.startswith("_")}, {
            "dataclass", "json", "ULTRALYTICS_YOLO_TRAINING_CONFIG_SCHEMA_VERSION",
            "UltralyticsYoloTrainingConfigError", "UltralyticsYoloTrainingConfig",
            "create_ultralytics_yolo_training_config", "ultralytics_yolo_training_config_from_dict",
            "ultralytics_yolo_training_config_from_json"})

    def test_both_exact_owner_pairs(self):
        for name in ADAPTERS:
            value = self.build(adapter=name)
            self.assertEqual(value.adapter_identity, child.create_training_adapter_identity(name))
        self.assertNotEqual(self.build(adapter=ADAPTERS[0]), self.build(adapter=ADAPTERS[1]))

    def test_direct_builder_decoder_parity(self):
        self.exercise(module)
        first, equal = self.build(), ultralytics_yolo_training_config_from_dict(self.wire())
        self.assertEqual(hash(first), hash(equal))
        self.assertEqual(len({first, equal, self.build(adapter=ADAPTERS[1])}), 2)
        for name in ("epochs", "batch_size", "training_seed"):
            wire = self.wire(**{name: self.wire()[name] + 1})
            self.assertNotEqual(first, ultralytics_yolo_training_config_from_dict(wire))

    def test_required_constructor_and_builder_arguments(self):
        obj = {**self.wire(), "adapter_identity": child.create_training_adapter_identity(ADAPTERS[0])}
        for name in obj:
            missing = {key: value for key, value in obj.items() if key != name}
            with self.assertRaises(TypeError):
                UltralyticsYoloTrainingConfig(**missing)
        builder = {key: value for key, value in obj.items() if key != "schema_version"}
        for name in builder:
            with self.assertRaises(TypeError):
                create_ultralytics_yolo_training_config(**{k: v for k, v in builder.items() if k != name})
        for call in (lambda: UltralyticsYoloTrainingConfig(**obj, extra=True),
                     lambda: create_ultralytics_yolo_training_config(**builder, seed=42),
                     lambda: create_ultralytics_yolo_training_config(obj["adapter_identity"], 100, 4, 42)):
            with self.assertRaises(TypeError) as raised:
                call()
            self.assertNotIsInstance(raised.exception, UltralyticsYoloTrainingConfigError)

    def test_epochs_bounds(self):
        for number in (1, 500):
            value = ultralytics_yolo_training_config_from_dict(self.wire(epochs=number))
            self.assertEqual(value.epochs, number)
        for number in (0, -1, 501, 9_999_999_999, -9_999_999_999):
            self.all_paths(self.wire(epochs=number), "unsupported_training_config_value")

    def test_batch_size_bounds(self):
        for number in (1, 64):
            self.assertEqual(ultralytics_yolo_training_config_from_dict(self.wire(batch_size=number)).batch_size, number)
        for number in (-1, 0, 65, 9_999_999_999, -9_999_999_999):
            self.all_paths(self.wire(batch_size=number), "unsupported_training_config_value")
        self.all_paths(self.wire(batch_size="auto"), "invalid_training_config")

    def test_training_seed_bounds(self):
        for number in (0, 2_147_483_647):
            self.assertEqual(ultralytics_yolo_training_config_from_dict(self.wire(training_seed=number)).training_seed, number)
        for number in (-1, 2_147_483_648, 9_999_999_999, -9_999_999_999):
            self.all_paths(self.wire(training_seed=number), "unsupported_training_config_value")

    def test_exact_numeric_primitives(self):
        for name in ("schema_version", "epochs", "batch_size", "training_seed"):
            for value in (True, False, 1.0, "1", None, [], {}, IntegerSubclass(1), IntegerEnum.ONE):
                with self.subTest(field=name, kind=type(value).__name__):
                    self.all_paths(self.wire(**{name: value}), "invalid_training_config")

    def test_huge_direct_integer_envelope(self):
        for name in ("schema_version", "epochs", "batch_size", "training_seed"):
            for value in (10_000_000_000, -10_000_000_000, 10 ** 10000, -(10 ** 10000)):
                self.all_paths(self.wire(**{name: value}), "invalid_training_config")

    def test_outer_schema_support(self):
        for number in (0, -1, 2, 9_999_999_999, -9_999_999_999):
            self.all_paths(self.wire(schema_version=number), "unsupported_training_config_schema")

    def test_exact_adapter_object_type(self):
        class AdapterSubclass(child.TrainingAdapterIdentity):
            pass
        for adapter in (None, self.wire()["adapter_identity"], ADAPTERS[0],
                        SimpleNamespace(**self.wire()["adapter_identity"]), AdapterSubclass(1, ADAPTERS[0], 1)):
            obj = {**self.wire(), "adapter_identity": adapter}
            self.invalid(lambda v: UltralyticsYoloTrainingConfig(**v), obj)
            self.invalid(lambda v: create_ultralytics_yolo_training_config(
                v["adapter_identity"], epochs=100, batch_size=4, training_seed=42), obj)

    def test_low_level_invalid_child_revalidated_and_detached(self):
        adapter = raw_adapter(self.wire()["adapter_identity"])
        value = create_ultralytics_yolo_training_config(adapter, epochs=100, batch_size=4, training_seed=42)
        object.__setattr__(adapter, "adapter_id", "unknown")
        self.assertEqual(value.to_json(), CANONICAL)
        for name in self.wire()["adapter_identity"]:
            incomplete = raw_adapter(self.wire()["adapter_identity"])
            object.__delattr__(incomplete, name)
            self.invalid(lambda a: create_ultralytics_yolo_training_config(
                a, epochs=100, batch_size=4, training_seed=42), incomplete)
        for name, bad in (("schema_version", True), ("adapter_id", TextSubclass(ADAPTERS[0])),
                          ("adapter_contract_version", 10 ** 10000)):
            wire = self.wire()
            wire["adapter_identity"][name] = bad
            self.all_paths(wire, "invalid_training_config")

    def test_child_schema_translation(self):
        for number in (0, -1, 2, 9_999_999_999):
            wire = self.wire()
            wire["adapter_identity"]["schema_version"] = number
            self.all_paths(wire, "unsupported_training_config_schema")

    def test_child_adapter_vocabulary_and_aliases(self):
        for name in ("unknown", "", ADAPTERS[0].upper(), " " + ADAPTERS[0], ADAPTERS[0] + " ",
                     "ultralytics_yolo_detection", "object_detection", "instance_segmentation", "é", "\U0001f600"):
            wire = self.wire()
            wire["adapter_identity"]["adapter_id"] = name
            self.all_paths(wire, "unsupported_training_config_adapter")
        for name in ("x" * 65, None, [], TextSubclass(ADAPTERS[0])):
            wire = self.wire()
            wire["adapter_identity"]["adapter_id"] = name
            self.all_paths(wire, "invalid_training_config")

    def test_child_contract_version_translation(self):
        for name in ADAPTERS:
            for number in (0, -1, 2, 9_999_999_999):
                wire = self.wire(adapter_identity={"schema_version": 1, "adapter_id": name,
                                                  "adapter_contract_version": number})
                self.all_paths(wire, "unsupported_training_config_adapter_contract_version")

    def test_future_valid_but_unowned_pair(self):
        for name, epoch in (("future-adapter", 1), (ADAPTERS[0], 2)):
            wire = self.wire(adapter_identity={"schema_version": 1, "adapter_id": name,
                                              "adapter_contract_version": epoch})
            future = raw_adapter(wire["adapter_identity"])
            with patch.object(child, "training_adapter_identity_from_dict", return_value=future) as decoder:
                self.all_paths(wire, "unsupported_training_config_adapter")
                self.assertTrue(decoder.called)

    def test_exact_root_dict_container(self):
        for value in (None, True, [], tuple(self.wire().items()), UserDict(self.wire()),
                      MappingProxyType(self.wire()), DictSubclass(self.wire()), self.build()):
            self.invalid(ultralytics_yolo_training_config_from_dict, value)

    def test_exact_root_key_types(self):
        for name in self.wire():
            wire = self.wire()
            wire[TextSubclass(name)] = wire.pop(name)
            self.invalid(ultralytics_yolo_training_config_from_dict, wire)
        for key in (None, True, 1, b"schema_version"):
            wire = self.wire()
            wire[key] = wire.pop("schema_version")
            self.invalid(ultralytics_yolo_training_config_from_dict, wire)

    def test_nested_exact_dict_shape_and_key_types(self):
        nested = self.wire()["adapter_identity"]
        for value in (None, child.create_training_adapter_identity(ADAPTERS[0]),
                      DictSubclass(nested), UserDict(nested), MappingProxyType(nested), list(nested.items())):
            self.invalid(ultralytics_yolo_training_config_from_dict, self.wire(adapter_identity=value))
        for name in nested:
            for mode in ("missing", "subclass-key"):
                changed = dict(nested)
                item = changed.pop(name)
                if mode == "subclass-key":
                    changed[TextSubclass(name)] = item
                self.invalid(ultralytics_yolo_training_config_from_dict, self.wire(adapter_identity=changed))
        self.invalid(ultralytics_yolo_training_config_from_dict,
                     self.wire(adapter_identity={**nested, "extra": "private-value"}))

    def test_root_missing_fields_and_aliases(self):
        self.invalid(ultralytics_yolo_training_config_from_dict, {})
        for name in self.wire():
            wire = self.wire()
            item = wire.pop(name)
            self.invalid(ultralytics_yolo_training_config_from_dict, wire)
            for alias in (name.upper(), " " + name, name + " "):
                self.invalid(ultralytics_yolo_training_config_from_dict, {**wire, alias: item})
        wire = self.wire()
        wire["seed"] = wire.pop("training_seed")
        self.invalid(ultralytics_yolo_training_config_from_dict, wire)

    def test_extra_authority_leakage_rejected(self):
        for name in LEAKAGE:
            with self.subTest(field=name):
                wire = self.wire(**{name: "private-value"})
                self.invalid(ultralytics_yolo_training_config_from_dict, wire)
                self.invalid(ultralytics_yolo_training_config_from_json, json.dumps(wire))
                self.assertFalse(hasattr(self.build(), name))

    def test_frozen_and_slotted(self):
        value = self.build()
        self.assertFalse(hasattr(value, "__dict__"))
        for field in fields(value):
            with self.assertRaises(FrozenInstanceError):
                setattr(value, field.name, None)
            with self.assertRaises(FrozenInstanceError):
                delattr(value, field.name)

    def test_subclass_creation_rejected_and_export_entrypoint_exact(self):
        with self.assertRaisesRegex(TypeError, r"^Training configurations cannot be subclassed\.$"):
            class Subclass(UltralyticsYoloTrainingConfig):
                pass
        duck = SimpleNamespace(**{**self.wire(), "adapter_identity": child.create_training_adapter_identity(ADAPTERS[0])})
        self.invalid(UltralyticsYoloTrainingConfig.to_dict, duck)
        self.invalid(UltralyticsYoloTrainingConfig.to_json, duck)

    def test_fresh_root_and_nested_exports(self):
        value = self.build()
        original_hash = hash(value)
        first, second = value.to_dict(), value.to_dict()
        self.assertIs(type(first), dict)
        self.assertIs(type(first["adapter_identity"]), dict)
        self.assertIsNot(first, second)
        self.assertIsNot(first["adapter_identity"], second["adapter_identity"])
        first["adapter_identity"].clear()
        first.clear()
        self.assertEqual(second, self.wire())
        self.assertEqual(value.to_dict(), self.wire())
        self.assertEqual(hash(value), original_hash)

    def test_input_mutation_independence(self):
        wire = self.wire()
        value = ultralytics_yolo_training_config_from_dict(wire)
        wire["adapter_identity"]["adapter_id"] = ADAPTERS[1]
        wire["epochs"] = 1
        wire.clear()
        self.assertEqual(value.to_json(), CANONICAL)

    def test_detection_exact_canonical_fixture(self):
        value = self.build()
        self.assertIs(type(value.to_json()), str)
        self.assertEqual(value.to_json(), CANONICAL)
        self.assertEqual(value.to_json().encode("utf-8"), CANONICAL.encode("utf-8"))
        with patch.object(module.json, "dumps", wraps=json.dumps) as dumps:
            value.to_json()
            self.assertEqual(dumps.call_args.kwargs, {"sort_keys": True, "ensure_ascii": False,
                                                     "allow_nan": False, "separators": (",", ":")})

    def test_segmentation_exact_canonical_fixture(self):
        value = self.build(adapter=ADAPTERS[1])
        expected = CANONICAL.replace(ADAPTERS[0], ADAPTERS[1])
        self.assertEqual(value.to_json(), expected)
        self.assertEqual(value.to_json().encode("utf-8"), expected.encode("utf-8"))
        self.assertNotEqual(value.to_json().encode(), self.build().to_json().encode())

    def test_canonical_key_order_and_whitespace_independence(self):
        wire = self.wire()
        wire["adapter_identity"] = dict(reversed(list(wire["adapter_identity"].items())))
        wire = dict(reversed(list(wire.items())))
        self.assertEqual(ultralytics_yolo_training_config_from_dict(wire).to_json(), CANONICAL)
        for text in (CANONICAL, " \n" + json.dumps(wire, indent=4) + "\t"):
            for raw in (text, text.encode()):
                self.assertEqual(ultralytics_yolo_training_config_from_json(raw).to_json(), CANONICAL)

    def test_json_exact_input_types_and_top_level_shape(self):
        class PretendTextMeta(type):
            def __eq__(cls, other):
                return other is str
        class PretendText(metaclass=PretendTextMeta):
            pass
        for value in (None, True, 1, [], {}, TextSubclass(CANONICAL), BytesSubclass(CANONICAL.encode()),
                      bytearray(CANONICAL.encode()), memoryview(CANONICAL.encode()), PretendText()):
            self.invalid(ultralytics_yolo_training_config_from_json, value)
        for raw in ("null", "true", "1", '"text"', "[]", "[{}]", "{}"):
            self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_json_4096_and_4097_before_parse(self):
        padded = CANONICAL + " " * (4096 - len(CANONICAL))
        for value in (padded, padded.encode()):
            self.assertEqual(ultralytics_yolo_training_config_from_json(value).to_json(), CANONICAL)
        with patch.object(module.json, "loads", side_effect=AssertionError("bounds must precede parsing")):
            for raw in (padded + " ", (padded + " ").encode(), "x" * 100000):
                self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_multibyte_utf8_budget_before_parse(self):
        wire = self.wire()
        wire["adapter_identity"]["adapter_id"] = "é"
        text = json.dumps(wire, ensure_ascii=False)
        padded = text + " " * (4096 - len(text.encode()))
        for raw in (padded, padded.encode()):
            self.error("unsupported_training_config_adapter", ultralytics_yolo_training_config_from_json, raw)
        with patch.object(module.json, "loads", side_effect=AssertionError("bounds must precede parsing")):
            for raw in (padded + " ", "é" * 2049, (padded + " ").encode()):
                self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_invalid_utf8(self):
        for raw in (b"\xff", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"):
            self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_bom_rejection(self):
        for raw in ("\ufeff" + CANONICAL, b"\xef\xbb\xbf" + CANONICAL.encode(),
                    " \ufeff" + CANONICAL):
            self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_raw_and_escaped_surrogates(self):
        for text in ("\ud800", "\udfff", "\ud800x", "x\udfff"):
            wire = self.wire()
            wire["adapter_identity"]["adapter_id"] = text
            self.all_paths(wire, "invalid_training_config")
            for raw in (text, json.dumps(wire, ensure_ascii=False), json.dumps(wire), json.dumps(wire).encode()):
                self.invalid(ultralytics_yolo_training_config_from_json, raw)
        for field in self.wire():
            raw = CANONICAL.replace('"' + field + '"', '"\\ud800"', 1)
            self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_duplicate_keys_every_depth_before_collapse(self):
        for raw in ('{"epochs":100,"epochs":100}',
                    CANONICAL.replace('"batch_size":4', '"batch_size":4,"batch_size":4'),
                    CANONICAL.replace('"adapter_id":', '"schema_version":1,"adapter_id":'),
                    '{"extra":{"x":1,"x":2}}', '{"extra":[{"x":{"a":1,"a":1}}]}'):
            self.invalid(ultralytics_yolo_training_config_from_json, raw)
            # A collapsed, shape-invalid tree alone would hide missing duplicate rejection.
            with patch.object(module, "ultralytics_yolo_training_config_from_dict",
                              side_effect=AssertionError("duplicates reached validation")):
                self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_malformed_and_trailing_json(self):
        for raw in ("", "{", "{bad}", '{"a":}', CANONICAL + "{}", CANONICAL + " trailing",
                    '{"a":"\\x00"}', '"unterminated', '"raw\nnewline"', '}{', '[}', '{]'):
            self.invalid(ultralytics_yolo_training_config_from_json, raw)
        for token in ("+1", "01", "-01"):
            self.invalid(ultralytics_yolo_training_config_from_json,
                         CANONICAL.replace('"epochs":100', '"epochs":' + token))

    def test_float_and_exponent_tokens_rejected_everywhere(self):
        for token in ("1.0", "1e0", "1E+2", "-0.0", "1e999", "-1e999"):
            for raw in (CANONICAL.replace('"epochs":100', '"epochs":' + token),
                        '{"unknown":[' + token + ']}'):
                with patch.object(module, "ultralytics_yolo_training_config_from_dict",
                                  side_effect=AssertionError("float reached validation")):
                    self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_nonfinite_constants_rejected_everywhere(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            for raw in (CANONICAL.replace('"training_seed":42', '"training_seed":' + token),
                        '{"unknown":[' + token + ']}'):
                with patch.object(module, "ultralytics_yolo_training_config_from_dict",
                                  side_effect=AssertionError("constant reached validation")):
                    self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_signed_integer_token_bounds_before_conversion(self):
        for field, old, code in (("schema_version", "1", "unsupported_training_config_schema"),
                                 ("epochs", "100", "unsupported_training_config_value"),
                                 ("batch_size", "4", "unsupported_training_config_value"),
                                 ("training_seed", "42", "unsupported_training_config_value")):
            for token in ("9999999999", "-9999999999"):
                raw = CANONICAL.replace('"' + field + '":' + old, '"' + field + '":' + token)
                self.error(code, ultralytics_yolo_training_config_from_json, raw)
            for token in ("10000000000", "-10000000000", "9" * 1000):
                raw = CANONICAL.replace('"' + field + '":' + old, '"' + field + '":' + token)
                def bounded_int(text):
                    self.assertLessEqual(len(text.removeprefix("-")), 10)
                    return int(text)
                with patch.object(module, "int", side_effect=bounded_int, create=True):
                    self.invalid(ultralytics_yolo_training_config_from_json, raw)
        for token in ("1", "-1", "0"):
            expected = None if token == "1" else "unsupported_training_config_value"
            raw = CANONICAL.replace('"epochs":100', '"epochs":' + token)
            if expected:
                self.error(expected, ultralytics_yolo_training_config_from_json, raw)
            else:
                self.assertEqual(ultralytics_yolo_training_config_from_json(raw).epochs, 1)
        with patch.object(module, "ultralytics_yolo_training_config_from_dict",
                          side_effect=AssertionError("giant token reached validation")):
            self.invalid(ultralytics_yolo_training_config_from_json, '{"extra":[' + "9" * 1000 + ']}')

    def test_depth_eight_parses_and_nine_rejected_before_parse(self):
        with patch.object(module.json, "loads", wraps=json.loads) as loads:
            self.invalid(ultralytics_yolo_training_config_from_json, "[" * 8 + "0" + "]" * 8)
            loads.assert_called_once()
        with patch.object(module.json, "loads", side_effect=AssertionError("deep input parsed")):
            for raw in ("[" * 9 + "0" + "]" * 9, "[" * 1500 + "0" + "]" * 1500,
                        '{"extra":' + '[' * 8 + '0' + ']' * 8 + '}'):
                self.invalid(ultralytics_yolo_training_config_from_json, raw)

    def test_depth_scan_quoted_brackets_and_escapes(self):
        for text in ("[" * 20, "{" * 20, '\\"' + '[' * 20, '\\\\"' + '{' * 20,
                     '"' + ']' * 20, '\\\\', '\\"[]{}'):
            wire = self.wire()
            wire["adapter_identity"]["adapter_id"] = text
            raw = json.dumps(wire)
            with patch.object(module.json, "loads", wraps=json.loads) as loads:
                self.error("unsupported_training_config_adapter", ultralytics_yolo_training_config_from_json, raw)
                loads.assert_called_once()

    def test_error_codes_messages_and_privacy(self):
        self.assertEqual(module._MESSAGES, MESSAGES)
        self.assertTrue(issubclass(UltralyticsYoloTrainingConfigError, ValueError))
        for code, message in MESSAGES.items():
            error = UltralyticsYoloTrainingConfigError(code)
            self.assertEqual(error.code, code)
            self.assertEqual(str(error), message)
        secret = "private-checkpoint-path"
        wire = self.wire()
        wire["adapter_identity"]["adapter_id"] = secret
        error = self.error("unsupported_training_config_adapter", ultralytics_yolo_training_config_from_dict, wire)
        self.assertNotIn(secret, str(error))
        self.assertNotIn(secret, repr(error))
        self.invalid(ultralytics_yolo_training_config_from_json, '{"' + secret + '":NaN}')

    def test_validation_precedence_across_entrypoints(self):
        cases = (
            (self.wire(schema_version=2, epochs=True), "invalid_training_config"),
            (self.wire(schema_version=2, epochs=10 ** 10000), "invalid_training_config"),
            (self.wire(schema_version=2, epochs=999, adapter_identity={}), "unsupported_training_config_schema"),
            (self.wire(epochs=999, adapter_identity={"schema_version": 2, "adapter_id": "unknown",
                                                "adapter_contract_version": 2}), "unsupported_training_config_schema"),
            (self.wire(epochs=999, adapter_identity={"schema_version": 1, "adapter_id": "unknown",
                                                "adapter_contract_version": 2}), "unsupported_training_config_adapter"),
            (self.wire(epochs=999, adapter_identity={"schema_version": 1, "adapter_id": ADAPTERS[0],
                                                "adapter_contract_version": 2}), "unsupported_training_config_adapter_contract_version"),
            (self.wire(epochs=999), "unsupported_training_config_value"),
            (self.wire(adapter_identity={"schema_version": 2, "adapter_id": None,
                                       "adapter_contract_version": 2}), "invalid_training_config"),
        )
        for wire, code in cases:
            self.all_paths(wire, code)
        self.invalid(ultralytics_yolo_training_config_from_dict, self.wire(schema_version=2, adapter_identity=None))
        self.invalid(ultralytics_yolo_training_config_from_dict, self.wire(schema_version=2, extra="secret"))

    def test_expected_parser_exception_normalization(self):
        for defect in (json.JSONDecodeError("secret", "secret", 0), RecursionError("secret")):
            with patch.object(module.json, "loads", side_effect=defect):
                self.invalid(ultralytics_yolo_training_config_from_json, CANONICAL)

    def test_unexpected_parser_and_postparse_errors_propagate(self):
        for defect in (RuntimeError("secret"), TypeError("secret"), ValueError("secret"),
                       MemoryError("secret"), AssertionError("secret"), OverflowError("secret")):
            for target, owner in (("loads", module.json), ("ultralytics_yolo_training_config_from_dict", module)):
                with patch.object(owner, target, side_effect=defect):
                    with self.assertRaises(type(defect)) as raised:
                        ultralytics_yolo_training_config_from_json(CANONICAL)
                    self.assertIs(raised.exception, defect)

    def test_unexpected_child_errors_and_unknown_code_propagate(self):
        unknown = child.TrainingAdapterIdentityError("invalid_training_adapter_identity")
        unknown.code = "future_child_error"
        for defect in (unknown, RuntimeError("secret"), TypeError("secret"),
                       MemoryError("secret"), AssertionError("secret")):
            with patch.object(child, "training_adapter_identity_from_dict", side_effect=defect):
                for callback, value in ((ultralytics_yolo_training_config_from_dict, self.wire()),
                                        (lambda _: self.build(), None)):
                    with self.assertRaises(type(defect)) as raised:
                        callback(value)
                    self.assertIs(raised.exception, defect)

    def test_fresh_process_import_isolation_and_ast_allowlist(self):
        source = (ROOT / "models/ultralytics/train/training_config.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.update(node.module + "." + alias.name if node.module == "core.trainer"
                               else node.module for alias in node.names)
        self.assertEqual(imports, {"dataclasses", "json", "core.trainer.adapter_identity"})
        script = '''import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        allowed = {'models', 'models.ultralytics', 'models.ultralytics.train',
                   'models.ultralytics.train.training_config'}
        if (fullname.startswith('models.') and fullname not in allowed
                or fullname.split('.')[0] in {'torch','ultralytics','numpy','PIL','cv2','fastapi','gui','api'}
                or fullname.startswith(('core.models', 'core.trainer.task_', 'core.trainer.snapshot',
                                        'core.trainer.materializ', 'core.trainer.dataset', 'core.trainer.checkpoint'))):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import models.ultralytics.train.training_config
from models.ultralytics.train.training_config import create_ultralytics_yolo_training_config
from core.trainer.adapter_identity import create_training_adapter_identity
v = create_ultralytics_yolo_training_config(create_training_adapter_identity('ultralytics-yolo-detection'),
                                           epochs=100, batch_size=4, training_seed=42)
assert v.to_dict()['training_seed'] == 42
allowed = {'models', 'models.ultralytics', 'models.ultralytics.train',
           'models.ultralytics.train.training_config'}
assert not any(n.startswith('models.') and n not in allowed
               or n.split('.')[0] in {'torch','ultralytics','numpy','PIL','cv2','fastapi','gui','api'}
               or n.startswith('core.models') for n in sys.modules)
'''
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, check=True,
                       capture_output=True, text=True, timeout=30)

    def test_no_effects_import_construct_decode_export(self):
        source = (ROOT / "models/ultralytics/train/training_config.py").read_text(encoding="utf-8")
        code = compile(source, "<training-config-isolation>", "exec")
        isolated = ModuleType("_training_config_isolation")
        before = dict(os.environ)
        class ForbiddenEnvironment:
            def forbidden(self, *args, **kwargs):
                raise AssertionError("Environment access")
            __getitem__ = __setitem__ = __delitem__ = __iter__ = __len__ = get = forbidden
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {isolated.__name__: isolated}))
            for target in ("builtins.open", "pathlib.Path.open", "pathlib.Path.write_text", "pathlib.Path.write_bytes",
                           "pathlib.Path.mkdir", "os.makedirs", "os.mkdir", "os.stat", "os.listdir", "os.scandir",
                           "os.getenv", "os.putenv", "os.unsetenv", "socket.socket", "socket.create_connection",
                           "subprocess.Popen", "os.system"):
                stack.enter_context(patch(target, side_effect=AssertionError(target)))
            stack.enter_context(patch("os.environ", ForbiddenEnvironment()))
            exec(code, isolated.__dict__)
            self.exercise(isolated)
            self.exercise(module)
            for api in (isolated, module):
                with self.assertRaises(api.UltralyticsYoloTrainingConfigError):
                    api.ultralytics_yolo_training_config_from_json("{}")
        self.assertEqual(dict(os.environ), before)

    def test_two_process_canonical_utf8_determinism(self):
        script = '''import json
from core.trainer.adapter_identity import create_training_adapter_identity as a
from models.ultralytics.train.training_config import create_ultralytics_yolo_training_config as c
values = [c(a(n), epochs=100, batch_size=4, training_seed=42) for n in
          ('ultralytics-yolo-detection','ultralytics-yolo-segmentation')]
print(json.dumps([[v.to_json(), v.to_json().encode('utf-8').hex()] for v in values]))
'''
        expected = [[CANONICAL.replace(ADAPTERS[0], name),
                     CANONICAL.replace(ADAPTERS[0], name).encode().hex()] for name in ADAPTERS]
        for seed in ("37", "997"):
            result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                                    env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(json.loads(result.stdout), expected)

    def test_no_digest_and_no_readiness_claim(self):
        self.assertIn("NO STANDALONE DIGEST JUSTIFIED", module.__doc__)
        self.assertIn("No defaults or framework recipe", module.__doc__)
        for value in (self.build(), self.build(adapter=ADAPTERS[1])):
            for name in ("digest", "domain", "config_id", "semantic_payload", "can_train", "is_compatible",
                         "task", "model", "geometry", "split", "device", "framework"):
                self.assertFalse(hasattr(value, name))


class ModelsLazyFacadeTests(unittest.TestCase):
    EXPORTS = {
        "BaseModelRunner": ("models.base", "BaseModelRunner"),
        "ModelPrediction": ("models.base", "ModelPrediction"),
        "SegmentAnythingModelRunner": ("models.sam", "SegmentAnythingModelRunner"),
        "YOLOModelRunner": ("models.yolo", "YOLOModelRunner"),
        "TorchvisionRCNNRunner": ("models.torchvision", "TorchvisionRCNNRunner"),
        "Detectron2RCNNRunner": ("models.detectron2", "Detectron2RCNNRunner"),
        "RFDETRModelRunner": ("models.detr", "RFDETRModelRunner"),
        "HuggingFaceModelRunner": ("models.hf.base", "HuggingFaceModelRunner"),
        "HFDETRModelRunner": ("models.hf.detr", "HFDETRModelRunner"),
        "HFObjectDetectionModelRunner": ("models.hf.object_detection", "HFObjectDetectionModelRunner"),
        "HFSegmentAnythingRunner": ("models.hf.sam", "HFSegmentAnythingRunner"),
        "HFSegmentationModelRunner": ("models.hf.segmentation", "HFSegmentationModelRunner"),
    }

    def facade(self):
        value = ModuleType("models")
        value.__path__ = []
        exec(compile((ROOT / "models/__init__.py").read_text(encoding="utf-8"),
                     "<models-facade>", "exec"), value.__dict__)
        return value

    def sentinels(self):
        modules = {name: ModuleType(name) for name, _ in self.EXPORTS.values()}
        for name, attribute in self.EXPORTS.values():
            setattr(modules[name], attribute, object())
        return modules

    def test_real_root_import_without_runtime_modules(self):
        script = '''import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.startswith('models.') or fullname.startswith('core.models')
                or fullname.split('.')[0] in {'torch','ultralytics','numpy','PIL','cv2','fastapi'}):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import models
assert not any(n.startswith('models.') or n.startswith('core.models')
               or n.split('.')[0] in {'torch','ultralytics','numpy','PIL','cv2','fastapi'}
               for n in sys.modules)
assert all(n not in vars(models) for n in models.__all__)
assert set(models.__all__).issubset(dir(models))
assert all(n not in vars(models) for n in models.__all__)
'''
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                       check=True, capture_output=True, text=True, timeout=30)

    def test_dir_exposes_exports_without_resolving(self):
        facade = self.facade()
        with patch.object(facade, "_import_module", side_effect=AssertionError("Resolution")):
            self.assertTrue(set(self.EXPORTS).issubset(dir(facade)))
            self.assertFalse(set(self.EXPORTS).intersection(vars(facade)))

    def test_ordered_public_exports_exact(self):
        facade = self.facade()
        self.assertEqual(facade.__all__, list(self.EXPORTS))
        self.assertEqual(facade._EXPORTS, self.EXPORTS)

    def test_unknown_attribute_never_dispatches(self):
        facade = self.facade()
        with patch.object(facade, "_import_module", side_effect=AssertionError("Dispatch")):
            with self.assertRaises(AttributeError):
                getattr(facade, "not_a_model")

    def test_all_twelve_exports_preserve_defining_object_identity(self):
        facade, modules = self.facade(), self.sentinels()
        with patch.dict(sys.modules, modules):
            for name, (module_name, attribute) in self.EXPORTS.items():
                direct = __import__(module_name, fromlist=[attribute])
                self.assertIs(getattr(facade, name), getattr(direct, attribute))

    def test_successful_resolution_cached_once(self):
        facade, modules = self.facade(), self.sentinels()
        name = "YOLOModelRunner"
        with patch.object(facade, "_import_module", return_value=modules["models.yolo"]) as importer:
            first = getattr(facade, name)
            self.assertIs(first, getattr(facade, name))
            self.assertIs(vars(facade)[name], first)
        importer.assert_called_once_with("models.yolo")

    def test_failed_resolution_not_cached_and_retry_succeeds(self):
        facade, modules = self.facade(), self.sentinels()
        with patch.object(facade, "_import_module",
                          side_effect=[ImportError("Unavailable"), modules["models.yolo"]]) as importer:
            with self.assertRaises(ImportError):
                facade.YOLOModelRunner
            self.assertNotIn("YOLOModelRunner", vars(facade))
            self.assertIs(facade.YOLOModelRunner, modules["models.yolo"].YOLOModelRunner)
        self.assertEqual(importer.call_count, 2)

    def test_original_import_errors_propagate_unchanged(self):
        for error in (ImportError("Original"), RuntimeError("Original")):
            facade = self.facade()
            with patch.object(facade, "_import_module", side_effect=error):
                with self.assertRaises(type(error)) as raised:
                    facade.YOLOModelRunner
            self.assertIs(raised.exception, error)
            self.assertNotIn("YOLOModelRunner", vars(facade))

    def test_explicit_from_import_all_exports(self):
        facade, modules = self.facade(), self.sentinels()
        with patch.dict(sys.modules, {"models": facade, **modules}):
            for name, (module_name, attribute) in self.EXPORTS.items():
                scope = {}
                exec("from models import " + name, scope)
                self.assertIs(scope[name], getattr(modules[module_name], attribute))

    def test_star_import_all_exports_in_controlled_environment(self):
        facade, modules = self.facade(), self.sentinels()
        scope = {}
        with patch.dict(sys.modules, {"models": facade, **modules}):
            exec("from models import *", scope)
        self.assertEqual([n for n in scope if n != "__builtins__"], list(self.EXPORTS))
        for name, (module_name, attribute) in self.EXPORTS.items():
            self.assertIs(scope[name], getattr(modules[module_name], attribute))

    def test_dispatch_is_literal_stdlib_only_and_external_names_rejected(self):
        tree = ast.parse((ROOT / "models/__init__.py").read_text(encoding="utf-8"))
        assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "_EXPORTS" for t in n.targets))
        self.assertEqual(ast.literal_eval(assignment.value), self.EXPORTS)
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertEqual(len(imports), 1)
        self.assertIsInstance(imports[0], ast.ImportFrom)
        self.assertEqual(imports[0].module, "importlib")
        self.assertEqual([a.name for a in imports[0].names], ["import_module"])
        self.assertFalse(any(isinstance(n, ast.Try) for n in ast.walk(tree)))
        facade = self.facade()
        with patch.object(facade, "_import_module", side_effect=AssertionError("Dispatch")):
            for name in ("models.yolo", "os", "torch", "plugin", "__path_to_model__"):
                with self.assertRaises(AttributeError):
                    getattr(facade, name)

    def test_config_not_reexported_from_root(self):
        facade = self.facade()
        for name in ("training_config", "UltralyticsYoloTrainingConfig",
                     "create_ultralytics_yolo_training_config"):
            self.assertNotIn(name, facade.__all__)
            with self.assertRaises(AttributeError):
                getattr(facade, name)

    def test_missing_defining_attribute_not_cached(self):
        facade = self.facade()
        with patch.object(facade, "_import_module", return_value=ModuleType("models.yolo")):
            with self.assertRaises(AttributeError):
                facade.YOLOModelRunner
        self.assertNotIn("YOLOModelRunner", vars(facade))

    def test_provider_and_test_initializers_are_inert(self):
        for path in ("models/ultralytics/__init__.py", "models/ultralytics/train/__init__.py",
                     "tests/models/ultralytics/__init__.py", "tests/models/ultralytics/train/__init__.py"):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            self.assertEqual(len(tree.body), 1)
            self.assertIsInstance(tree.body[0], ast.Expr)
            self.assertIsInstance(tree.body[0].value, ast.Constant)
            self.assertIs(type(tree.body[0].value.value), str)


if __name__ == "__main__":
    unittest.main()

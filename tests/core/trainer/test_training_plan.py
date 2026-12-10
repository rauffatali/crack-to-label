"""Literal intent fixtures, hostile wire/state checks, and pure import boundaries."""

from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.trainer import training_plan as plan
from core.trainer import training_plan_builder as builder
from core.trainer import dataset_split_plan as split
from core.trainer import checkpoint_identity as checkpoint
from core.trainer import task_identity as task
from core.trainer import adapter_identity as adapter
from core.trainer import geometry_policy as geometry
from models.ultralytics.train import training_config as config
from models.ultralytics.train import model_support as models


ROOT = Path(__file__).resolve().parents[3]
KEYS = ("adapter_identity", "checkpoint_identity", "geometry_policy", "model_identity", "plan_digest",
        "plan_id", "schema_version", "snapshot_id", "split_plan", "task_identity", "training_config")
MEMBERS = tuple(f"{i:064x}" for i in range(1, 6))
GOLDEN_LENGTH = 2431
GOLDEN_DIGEST = "db6e4f4b5e2fa9c5e74cf2b36f89b5baadaa34fa441767fefb49abddf6721f2d"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def rehash_split(wire):
    value = copy.deepcopy(wire)
    payload = {k: v for k, v in value.items() if k not in ("split_plan_id", "split_plan_digest")}
    payload["domain"] = "trainer_dataset_split_plan_v1"
    value["split_plan_id"] = value["split_plan_digest"] = hashlib.sha256(canonical(payload).encode()).hexdigest()
    return value


def split_wire(snapshot_id="a" * 64):
    return rehash_split({"schema_version": 1, "snapshot_id": snapshot_id,
        "spec_digest": "b" * 64, "class_map_digest": "c" * 64,
        "split_policy": {"kind": "explicit", "policy_version": 1},
        "train_member_ids": list(MEMBERS[:4]), "validation_member_ids": list(MEMBERS[4:])})


def checkpoint_wire(byte_count=27, sha="3973ee265897cf092c038030d8d351cbdf8069330a82693efd7db06b3f985201"):
    descriptor = {"domain": "trainer_managed_checkpoint_content_identity_v1", "schema_version": 1,
                  "artifact_kind": "opaque_checkpoint_file", "byte_count": byte_count, "sha256": sha}
    digest = hashlib.sha256(canonical(descriptor).encode()).hexdigest()
    return {k: v for k, v in descriptor.items() if k != "domain"} | {
        "checkpoint_content_id": digest, "checkpoint_content_digest": digest}


def intent_values(split_value=None, *, head="detect", family="yolov8", scale="n", epochs=10):
    kind = "object_detection" if head == "detect" else "instance_segmentation"
    owner = adapter.create_training_adapter_identity(
        "ultralytics-yolo-detection" if head == "detect" else "ultralytics-yolo-segmentation")
    value = split_value if split_value is not None else split.dataset_split_plan_from_dict(split_wire())
    return {"snapshot_id": value.snapshot_id, "split_plan": value,
        "checkpoint_identity": checkpoint.checkpoint_identity_from_dict(checkpoint_wire()),
        "model_identity": models.create_ultralytics_model_identity(model_family=family, model_scale=scale,
                                                                  architecture_head=head),
        "task_identity": task.create_training_task_identity(kind), "adapter_identity": owner,
        "training_config": config.create_ultralytics_yolo_training_config(owner, epochs=epochs,
                                                                          batch_size=2, training_seed=7),
        "geometry_policy": geometry.create_training_geometry_policy(policy_kind=
            "detection_boxes_and_polygon_envelopes" if head == "detect" else "instance_polygons_only")}


def wire_from_values(values):
    wire = {"schema_version": 1, **{k: (v if k == "snapshot_id" else v.to_dict()) for k, v in values.items()}}
    return rehash_plan(wire)


def rehash_plan(wire):
    value = copy.deepcopy(wire)
    payload = {k: v for k, v in value.items() if k not in ("plan_id", "plan_digest")}
    payload["domain"] = "trainer_training_plan_v1"
    digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
    return {**value, "plan_id": digest, "plan_digest": digest}


def literal_wire():
    return wire_from_values(intent_values())


def fresh_script(code, seed="137"):
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


class TrainingPlanValueTests(unittest.TestCase):
    def setUp(self):
        self.wire = literal_wire()
        self.value = plan.training_plan_from_dict(self.wire)

    def error(self, code, action):
        with self.assertRaises(plan.TrainingPlanError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_value_required_fields(self):
        self.assertEqual({f.name for f in fields(plan.TrainingPlan)},
                         {*KEYS, "_initialization_json", "_research_settings_json"})

    def test_registered_initialization_binds_checkpoint_model_classes_and_version(self):
        project = "1" * 64
        sha256 = self.wire["checkpoint_identity"]["sha256"]
        size = self.wire["checkpoint_identity"]["byte_count"]
        source_run = "11111111111141118111111111111111"
        output = "2" * 64
        version = hashlib.sha256(canonical(["model-lake-version-v1", project, source_run, "best",
                                           output, size, sha256]).encode()).hexdigest()
        initialization = {
            "schema_version": 1, "kind": "registered_parent", "project_scope": project, "version_id": version,
            "role": "best", "checkpoint_sha256": sha256, "checkpoint_bytes": size,
            "source_run_id": source_run, "source_store_id": "22222222222242228222222222222222",
            "source_output_sha256": output, "source_plan_digest": "3" * 64,
            "model_digest": self.wire["model_identity"]["model_digest"],
            "class_map_digest": self.wire["split_plan"]["class_map_digest"],
            "ultralytics_version": "8.4.2", "torch_version": "2.8.0+cu126",
        }
        wire = rehash_plan({**self.wire, "initialization": initialization})
        parsed = plan.training_plan_from_dict(wire)
        self.assertEqual(parsed.to_dict(), wire)
        self.assertEqual(plan.training_plan_from_json(parsed.to_json()), parsed)
        self.assertNotEqual(parsed.plan_digest, self.value.plan_digest)
        for field in ("version_id", "checkpoint_sha256", "model_digest", "class_map_digest"):
            altered = rehash_plan({**wire, "initialization": {**initialization, field: "9" * 64}})
            with self.subTest(field=field), self.assertRaises(plan.TrainingPlanError):
                plan.training_plan_from_dict(altered)

    def test_research_settings_bind_supported_scientific_arguments(self):
        settings = {"schema_version": 1, "image_size": 128, "optimizer": "SGD",
                    "learning_rate_ppm": 2000, "horizontal_flip_ppm": 250000}
        wire = rehash_plan({**self.wire, "research_settings": settings})
        parsed = plan.training_plan_from_dict(wire)
        self.assertEqual(parsed.to_dict()["research_settings"], settings)
        self.assertNotEqual(parsed.plan_digest, self.value.plan_digest)
        for changes in ({"optimizer": "auto"}, {"image_size": 115}, {"learning_rate_ppm": True},
                        {"horizontal_flip_ppm": 1000001}, {"callbacks": "untrusted.py"}):
            with self.subTest(changes=changes):
                bad = rehash_plan({**wire, "research_settings": {**settings, **changes}})
                with self.assertRaises(plan.TrainingPlanError):
                    plan.training_plan_from_dict(bad)
        with self.assertRaises(TypeError):
            plan.TrainingPlan()
        self.error("invalid_training_plan", lambda: plan.validate_training_plan_value(object.__new__(plan.TrainingPlan)))

    def test_value_exact_nominal_types(self):
        for item in (None, self.wire, object(), type("Proxy", (), {"to_dict": lambda s: self.wire})()):
            self.error("invalid_training_plan", lambda: plan.validate_training_plan_value(item))
        values = intent_values()
        for name, code in (("split_plan", "split"), ("checkpoint_identity", "checkpoint"),
                           ("model_identity", "model"), ("task_identity", "task"),
                           ("adapter_identity", "adapter"), ("training_config", "config"),
                           ("geometry_policy", "geometry_policy")):
            args = {**values, name: values[name].to_dict()}
            with patch("pathlib.Path.stat", side_effect=AssertionError("IO forbidden")):
                self.error("invalid_training_plan_" + code,
                           lambda: builder.create_training_plan(root="unused", **args))

    def test_value_frozen_fields(self):
        for name in KEYS:
            with self.assertRaises(FrozenInstanceError):
                setattr(self.value, name, None)

    def test_value_slots_without_instance_dict(self):
        self.assertFalse(hasattr(self.value, "__dict__"))
        with self.assertRaises((TypeError, AttributeError)):
            self.value.extra = 1

    def test_value_subclass_rejection(self):
        with self.assertRaises(TypeError):
            type("Subclass", (plan.TrainingPlan,), {})

    def test_value_detached_nested_inputs(self):
        values = intent_values()
        original = wire_from_values(values)
        loaded = plan.training_plan_from_dict(original)
        for name in values:
            if name != "snapshot_id":
                self.assertIsNot(getattr(loaded, name), values[name])
        self.assertIsNot(loaded.training_config.adapter_identity, values["training_config"].adapter_identity)
        original["split_plan"]["train_member_ids"].clear()
        object.__setattr__(values["training_config"], "epochs", 300)
        self.assertEqual(loaded.to_dict(), self.wire)

    def test_value_detached_wire_exports(self):
        for exported in (self.value.to_dict(), self.value.semantic_payload()):
            exported["split_plan"]["train_member_ids"].clear()
            exported["training_config"]["epochs"] = 300
        self.assertEqual(self.value.to_dict(), self.wire)

    def test_value_runtime_fields_and_support_flags_absent(self):
        for name in ("created_at", "run_name", "notes", "device", "output_directory", "random_seed",
                     "managed_reference", "verified", "can_train", "training_supported", "path"):
            self.assertFalse(hasattr(self.value, name))
            self.error("invalid_training_plan", lambda: plan.training_plan_from_dict({**self.wire, name: "x"}))

    def test_wire_exact_key_set(self):
        self.assertEqual(tuple(json.loads(self.value.to_json())), KEYS)
        self.assertEqual(set(self.value.semantic_payload()), set(KEYS) - {"plan_id", "plan_digest"} | {"domain"})

    def test_wire_missing_and_unknown_keys(self):
        for name in KEYS:
            value = dict(self.wire); del value[name]
            self.error("invalid_training_plan", lambda: plan.training_plan_from_dict(value))
        self.error("invalid_training_plan_config", lambda: plan.training_plan_from_dict({**self.wire,
            "training_config": {**self.wire["training_config"], "digest": "d" * 64}}))

    def test_wire_builtin_primitives_only(self):
        class String(str): pass
        class Integer(int): pass
        class Dictionary(dict): pass
        class Array(list): pass
        for value in (Dictionary(self.wire), [], None):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_dict(value))
        for field, value in (("schema_version", True), ("schema_version", Integer(1)),
                             ("snapshot_id", String("a" * 64)), (String("extra"), 1)):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_dict({**self.wire, field: value}))
        wire = copy.deepcopy(self.wire); wire["split_plan"]["train_member_ids"] = Array(MEMBERS[:4])
        self.error("invalid_training_plan", lambda: plan.training_plan_from_dict(wire))
        wire = copy.deepcopy(self.wire); wire["training_config"]["epochs"] = None
        self.error("invalid_training_plan", lambda: plan.training_plan_from_dict(wire))

        text = self.value.to_json()
        for value in (text, text.encode("utf-8")):
            self.assertEqual(plan.training_plan_from_json(value).to_dict(), self.wire)

        calls = {}

        def trap(name):
            calls[name] = calls.get(name, 0) + 1
            raise AssertionError(name)

        class Hooks(type):
            def __eq__(cls, other): return trap("equality")
            def __ne__(cls, other): return trap("inequality")
            def __hash__(cls): return trap("hash")
            def __instancecheck__(cls, other): return trap("instancecheck")
            def __subclasscheck__(cls, other): return trap("subclasscheck")

        class Foreign(metaclass=Hooks):
            def __getattribute__(self, name): return trap("attribute")
            def __getattr__(self, name): return trap("getattr")
            def __len__(self): return trap("length")
            def __str__(self): return trap("string")
            def __bytes__(self): return trap("bytes")
            def __iter__(self): return trap("iteration")
            def __getitem__(self, key): return trap("mapping")
            def __fspath__(self): return trap("path")

        class FalseEquality(Hooks):
            def __eq__(cls, other):
                calls["equality"] = calls.get("equality", 0) + 1
                return False

        class TrueEquality(Hooks):
            def __eq__(cls, other):
                calls["equality"] = calls.get("equality", 0) + 1
                return True

        class FalseInput(Foreign, metaclass=FalseEquality): pass
        class TrueInput(Foreign, metaclass=TrueEquality): pass
        class StringInput(str, metaclass=Hooks): pass
        class BytesInput(bytes, metaclass=Hooks): pass
        class Bytes(bytes): pass

        class ClassHooks(Hooks):
            def __getattribute__(cls, name): return trap("class_attribute")
            def __getattr__(cls, name): return trap("class_getattr")

        class ClassInput(metaclass=ClassHooks): pass

        def operation_equality(operation):
            def equality(cls, other):
                calls["equality"] = calls.get("equality", 0) + 1
                return operation()
            return equality

        operations = (
            lambda: trap("comparison_sentinel"),
            lambda: trap("conversion_sentinel"),
        )
        inputs = [String(text), Bytes(text.encode("utf-8")), Foreign(), FalseInput(),
                  TrueInput(), StringInput(text), BytesInput(text.encode("utf-8")),
                  object.__new__(ClassInput), None, object()]
        for operation in operations:
            meta = type("OperationHooks", (Hooks,), {"__eq__": operation_equality(operation)})
            inputs.append(object.__new__(meta("OperationInput", (Foreign,), {})))
        calls.clear()
        with ExitStack() as stack:
            guards = [stack.enter_context(patch(name, side_effect=AssertionError(name)))
                      for name in ("builtins.open", "io.open", "os.stat", "pathlib.Path.stat",
                                   "socket.socket", "socket.create_connection", "subprocess.Popen")]
            for value in inputs:
                error = self.error("invalid_training_plan", lambda: plan.training_plan_from_json(value))
                self.assertEqual(str(error), "The training plan is invalid.")
            self.assertEqual(calls, {})
            for guard in guards:
                self.assertEqual(guard.call_count, 0)

        from tests.core.trainer.test_dataset_split_plan import fixture
        from core.trainer.materialized_snapshot import MaterializationError

        snapshot = fixture()
        split_wire = self.wire["split_plan"]
        split_value = split.dataset_split_plan_from_dict(split_wire)
        encoded = canonical(split_wire)
        for value in (encoded, encoded.encode("utf-8")):
            self.assertEqual(split.dataset_split_plan_from_json(value).to_dict(), split_wire)
        for value in inputs:
            with self.assertRaises(split.DatasetSplitPlanError) as caught:
                split.dataset_split_plan_from_json(value)
            self.assertEqual((caught.exception.code, str(caught.exception)),
                             ("invalid_split_plan", "The dataset split plan is invalid."))

        class Key(str):
            __hash__ = str.__hash__
            def __eq__(self, other): return trap("key_equality")
            def __repr__(self): return trap("key_repr")

        for policy in (FalseInput(), TrueInput(), Foreign(), object.__new__(ClassInput)):
            bad = copy.deepcopy(split_wire)
            bad[Key("extra")] = 1
            with self.assertRaises(split.DatasetSplitPlanError):
                split.dataset_split_plan_from_dict(bad)
            for bad_policy in ({Key("kind"): "explicit", "policy_version": 1},
                               {"kind": policy, "policy_version": 1}):
                bad = {**split_wire, "split_policy": bad_policy}
                with self.assertRaises(split.DatasetSplitPlanError):
                    split.dataset_split_plan_from_dict(bad)
                with patch.object(split, "load_materialized_snapshot", return_value=snapshot):
                    with self.assertRaises(split.DatasetSplitPlanError):
                        split.create_dataset_split_plan("a" * 64, bad_policy, root=Path("unused"))
            bad = split.dataset_split_plan_from_dict(split_wire)
            object.__setattr__(bad, "split_policy", policy)
            with self.assertRaises(split.DatasetSplitPlanError):
                split.validate_dataset_split_plan(bad, snapshot)

        for name in ("__post_init__", "semantic_payload", "to_dict"):
            object.__setattr__(split_value, name, lambda: trap("instance_method"))
        object.__setattr__(split_value.split_policy, "to_dict", lambda: trap("policy_exporter"))
        split.validate_dataset_split_plan(split_value, snapshot)
        self.assertEqual(split.dataset_split_plan_response(split_value, snapshot)["split_plan"], split_wire)
        self.assertEqual(split.DatasetSplitPlan.to_dict(split_value), split_wire)
        for copied in (copy.copy(split_value), copy.deepcopy(split_value)):
            self.assertEqual(split.DatasetSplitPlan.to_dict(copied), split_wire)
        values = tuple(getattr(split_value, field.name) for field in fields(split.DatasetSplitPlan))
        for cls, args in ((split.DatasetSplitPlan, values), (split.AutomaticSplitPolicy, (1, 1, 20)),
                          (split.ExplicitSplitPolicy, (1,))):
            class Subclass(cls):
                def __getattribute__(self, name): return trap("record_attribute")
            with self.assertRaises(split.DatasetSplitPlanError):
                Subclass(*args)
        for field in ("train_member_ids", "split_policy"):
            bad = split.dataset_split_plan_from_dict(split_wire)
            object.__setattr__(bad, field, Foreign())
            for action in (lambda: split.validate_dataset_split_plan(bad, snapshot),
                           lambda: split.DatasetSplitPlan.to_dict(bad),
                           lambda: split.dataset_split_plan_response(bad, snapshot)):
                with self.assertRaises(split.DatasetSplitPlanError):
                    action()
        for target, field in ((snapshot, "manifest"), (snapshot.spec, "class_map"),
                              (snapshot.manifest.members[0], "annotation_count")):
            original = getattr(target, field)
            object.__setattr__(target, field, Foreign())
            with self.assertRaises(split.DatasetSplitPlanError):
                split.dataset_split_plan_response(split_value, snapshot)
            object.__setattr__(target, field, original)
        for value in (Foreign(), Dictionary(a=1), Array([1]), object.__new__(ClassInput)):
            with self.assertRaises(TypeError):
                split.canonical_json(value)
        class TypeName(str):
            def __format__(self, spec): return trap("type_name_format")
        class Unsupported: pass
        Unsupported.__name__ = TypeName("Unsupported")
        with self.assertRaisesRegex(TypeError, "Object of type Unsupported is not JSON serializable"):
            split.canonical_json(Unsupported())
        self.assertEqual(split.canonical_json(split_wire), encoded.encode("utf-8"))
        for value in inputs:
            with self.assertRaises(MaterializationError) as caught:
                split.load_materialized_snapshot(value, "a" * 64)
            self.assertEqual(caught.exception.code, "unsafe_path")
            with self.assertRaises(MaterializationError) as caught:
                split.load_materialized_snapshot(value, "bad")
            self.assertEqual(str(caught.exception), "Snapshot IDs must be lowercase SHA-256 digests.")
        for name in (Key("MaterializedSnapshot"), StringInput("MaterializedSnapshot"), Foreign()):
            with self.assertRaises(AttributeError):
                split.__getattr__(name)
        self.assertEqual(calls, {})

    def test_wire_duplicate_json_keys_all_levels(self):
        text = self.value.to_json()
        self.error("invalid_training_plan", lambda: plan.training_plan_from_json(text[:-1] + ',"schema_version":1}'))
        text = text.replace('"adapter_contract_version":1', '"adapter_contract_version":1,"adapter_contract_version":1', 1)
        self.error("invalid_training_plan", lambda: plan.training_plan_from_json(text))

    def test_wire_invalid_utf8_and_bom(self):
        for value in (b"\xff", b"\xef\xbb\xbf" + self.value.to_json().encode(), "\ufeff" + self.value.to_json()):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_json(value))
        self.assertEqual(plan.training_plan_from_json(self.value.to_json().encode()).to_dict(), self.wire)

    def test_wire_raw_and_escaped_surrogates(self):
        for text in ('"\ud800"', '"\\ud800"'):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_json(text))
        for name in ("snapshot_id", "\udfff"):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_dict({**self.wire, name: "\ud800"}))

    def test_wire_float_and_nonfinite_tokens(self):
        for token in ("1.0", "1e0", "NaN", "Infinity", "-Infinity"):
            text = self.value.to_json().replace('"epochs":10', '"epochs":' + token)
            self.error("invalid_training_plan", lambda: plan.training_plan_from_json(text))

    def test_wire_integer_token_bound(self):
        wire = copy.deepcopy(self.wire); wire["checkpoint_identity"] = checkpoint_wire(10 ** 20 - 1)
        wire = rehash_plan(wire)
        self.assertEqual(plan.training_plan_from_json(canonical(wire)).checkpoint_identity.byte_count, 10 ** 20 - 1)
        for token in (str(10 ** 20), "-" + str(10 ** 20)):
            self.error("training_plan_too_large", lambda: plan.training_plan_from_json(
                self.value.to_json().replace('"byte_count":27', '"byte_count":' + token)))
        wire["checkpoint_identity"]["byte_count"] = 10 ** 20
        self.error("training_plan_too_large", lambda: plan.training_plan_from_dict(wire))
        wire = copy.deepcopy(self.wire); wire["model_identity"]["schema_version"] = 10 ** 10
        self.error("invalid_training_plan_model", lambda: plan.training_plan_from_dict(wire))

    def test_wire_utf8_byte_budget(self):
        text = self.value.to_json(); padded = text + " " * (1_048_576 - len(text.encode()))
        self.assertEqual(plan.training_plan_from_json(padded).plan_id, self.value.plan_id)
        self.error("training_plan_too_large", lambda: plan.training_plan_from_json(padded + " "))
        self.error("training_plan_too_large", lambda: plan.training_plan_from_json("é" * 524289))
        wire = copy.deepcopy(self.wire); wire["split_plan"]["train_member_ids"] = ["1" * 64] * 15651
        self.error("training_plan_too_large", lambda: plan.training_plan_from_dict(wire))
        wire["split_plan"]["train_member_ids"] = [f"{i:064x}" for i in range(1, 15650)]
        self.error("training_plan_too_large", lambda: plan.training_plan_from_dict(wire))
        value = plan.training_plan_from_dict(self.wire)
        object.__setattr__(value.split_plan, "train_member_ids", ("1" * 64,) * 15651)
        object.__setattr__(value.split_plan, "split_policy", object())
        self.error("training_plan_too_large", value.to_dict)
        wire["split_plan"]["train_member_ids"] = ["1" * 64] * 15651
        wire["split_plan"]["validation_member_ids"] = None
        self.error("training_plan_too_large", lambda: plan.training_plan_from_dict(wire))

    def test_wire_depth_budget_quote_aware(self):
        self.error("training_plan_too_large", lambda: plan.training_plan_from_json('[' * 9 + '0' + ']' * 9))
        self.error("invalid_training_plan", lambda: plan.training_plan_from_json('[' * 8 + '0' + ']' * 8))
        wire = copy.deepcopy(self.wire); wire["training_config"]["epochs"] = '[{\\"' * 100
        self.error("invalid_training_plan_config", lambda: plan.training_plan_from_json(canonical(wire)))

    def test_wire_malformed_and_trailing_json(self):
        for text in ("", "{", self.value.to_json() + "{}", "[]", "null", "true"):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_json(text))
        for value in (bytearray(b"{}"), memoryview(b"{}"), {}):
            self.error("invalid_training_plan", lambda: plan.training_plan_from_json(value))

    def test_wire_canonical_order_and_whitespace(self):
        raw = " \n" + json.dumps(dict(reversed(list(self.wire.items()))), indent=2) + "\t"
        self.assertEqual(plan.training_plan_from_json(raw).to_json(), canonical(self.wire))
        self.assertFalse(self.value.to_json().encode().startswith(b"\xef\xbb\xbf"))
        self.assertFalse(self.value.to_json().endswith("\n"))

    def test_identity_canonical_plan_golden(self):
        self.assertEqual(self.value.to_json(), canonical(self.wire))
        self.assertEqual(len(self.value.to_json().encode()), GOLDEN_LENGTH)
        self.assertEqual(self.value.plan_id, GOLDEN_DIGEST)
        self.assertEqual(self.value.plan_digest, GOLDEN_DIGEST)

    def test_identity_domain_and_schema_binding(self):
        payload = self.value.semantic_payload()
        self.assertEqual(payload["domain"], "trainer_training_plan_v1")
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(hashlib.sha256(canonical(payload).encode()).hexdigest(), self.value.plan_id)
        for key, value in (("domain", "other"), ("schema_version", 2)):
            self.assertNotEqual(hashlib.sha256(canonical({**payload, key: value}).encode()).hexdigest(), self.value.plan_id)
        self.error("unsupported_training_plan_schema", lambda: plan.training_plan_from_dict({**self.wire, "schema_version": 2}))

    def test_identity_every_authority_changes_digest(self):
        payload = self.value.semantic_payload()
        for key in set(payload) - {"domain", "schema_version"}:
            altered = {**payload, key: "different"}
            self.assertNotEqual(hashlib.sha256(canonical(altered).encode()).hexdigest(), self.value.plan_id)
        self.assertNotEqual(plan.training_plan_from_dict(wire_from_values(intent_values(family="yolo11"))).plan_id,
                            self.value.plan_id)

    def test_identity_nested_and_plan_digest_tampering(self):
        for key in ("plan_id", "plan_digest"):
            self.error("training_plan_digest_mismatch", lambda: plan.training_plan_from_dict({**self.wire, key: "d" * 64}))
        wire = copy.deepcopy(self.wire); wire["task_identity"]["task_digest"] = "d" * 64
        self.error("invalid_training_plan_task", lambda: plan.training_plan_from_dict(wire))
        for method in ("to_dict", "to_json", "semantic_payload"):
            value = plan.training_plan_from_dict(self.wire)
            object.__setattr__(value.training_config, "epochs", 300)
            self.error("training_plan_digest_mismatch", lambda: getattr(value, method)())

    def test_identity_config_bound_without_config_digest(self):
        altered = plan.training_plan_from_dict(wire_from_values(intent_values(epochs=11)))
        self.assertNotEqual(altered.plan_id, self.value.plan_id)
        self.assertEqual(set(self.wire["training_config"]), {"schema_version", "adapter_identity", "epochs", "batch_size", "training_seed"})
        for name in ("digest", "config_id", "config_digest"):
            self.assertFalse(hasattr(self.value.training_config, name))

    def test_identity_distinct_hash_seed_processes(self):
        code = '''from tests.core.trainer.test_training_plan import literal_wire
from core.trainer.training_plan import training_plan_from_dict
p=training_plan_from_dict(literal_wire())
print(len(p.to_json().encode()),p.plan_id,p.to_json())'''
        self.assertEqual(fresh_script(code, "137"), fresh_script(code, "3251"))

    def test_identity_storage_root_relocation(self):
        self.assertNotIn("root", self.value.to_dict())
        for root in ("C:/storage", "/var/storage"):
            self.assertNotIn(root, self.value.to_json())
        self.assertEqual(plan.training_plan_from_json(self.value.to_json()).plan_id, self.value.plan_id)

    def test_identity_same_spec_different_sealed_snapshot(self):
        wire = copy.deepcopy(self.wire); wire["snapshot_id"] = "d" * 64
        wire["split_plan"]["snapshot_id"] = wire["snapshot_id"]
        wire["split_plan"] = rehash_split(wire["split_plan"])
        changed = plan.training_plan_from_dict(rehash_plan(wire))
        self.assertEqual(changed.split_plan.spec_digest, self.value.split_plan.spec_digest)
        self.assertNotEqual(changed.plan_id, self.value.plan_id)

    def forged_child(self, name, field, bad, code):
        value = plan.training_plan_from_dict(self.wire)
        child = getattr(value, name)
        object.__setattr__(child, field, bad)
        if hasattr(child, "__dict__"):
            object.__setattr__(child, "to_dict", lambda: copy.deepcopy(self.wire[name]))
            object.__setattr__(child, "__post_init__", lambda: None)
        for method in (value.to_dict, value.to_json, value.semantic_payload):
            self.error(code, method)

    def test_target_forged_checkpoint(self):
        self.forged_child("checkpoint_identity", "byte_count", -1, "invalid_training_plan_checkpoint")

    def test_target_forged_model(self):
        self.forged_child("model_identity", "model_digest", "d" * 64, "invalid_training_plan_model")

    def test_target_forged_task(self):
        self.forged_child("task_identity", "task_digest", "d" * 64, "invalid_training_plan_task")

    def test_target_forged_adapter(self):
        self.forged_child("adapter_identity", "adapter_contract_version", 99, "invalid_training_plan_adapter")

    def test_target_forged_config(self):
        self.forged_child("training_config", "epochs", 0, "invalid_training_plan_config")
        value = plan.training_plan_from_dict(self.wire)
        object.__setattr__(value.training_config.adapter_identity, "adapter_contract_version", 99)
        self.error("invalid_training_plan_config", value.to_dict)

    def test_target_forged_geometry_policy(self):
        self.forged_child("geometry_policy", "policy_kind", "other", "invalid_training_plan_geometry_policy")

    def test_target_task_geometry_compatibility(self):
        wire = copy.deepcopy(self.wire)
        wire["geometry_policy"]["policy_kind"] = "instance_polygons_only"
        self.error("training_plan_target_mismatch", lambda: plan.training_plan_from_dict(rehash_plan(wire)))

    def test_target_model_task_compatibility(self):
        wire = wire_from_values(intent_values(head="instance_segment"))
        wire["model_identity"] = self.wire["model_identity"]
        self.error("training_plan_target_mismatch", lambda: plan.training_plan_from_dict(rehash_plan(wire)))

    def test_target_model_adapter_compatibility(self):
        wire = copy.deepcopy(self.wire)
        wire["adapter_identity"] = adapter.create_training_adapter_identity("ultralytics-yolo-segmentation").to_dict()
        self.error("training_plan_target_mismatch", lambda: plan.training_plan_from_dict(rehash_plan(wire)))

    def test_target_config_adapter_agreement(self):
        wire = copy.deepcopy(self.wire)
        wire["training_config"] = wire_from_values(intent_values(head="instance_segment"))["training_config"]
        self.error("training_plan_target_mismatch", lambda: plan.training_plan_from_dict(rehash_plan(wire)))

    def test_target_recognized_30_targets_only(self):
        targets = models.enumerate_ultralytics_model_targets()
        self.assertEqual(len(targets), 30)
        ids = []
        for target in targets:
            values = intent_values(head=target.architecture_head, family=target.model_family, scale=target.model_scale)
            value = plan.training_plan_from_dict(wire_from_values(values))
            ids.append(value.plan_id)
            self.assertFalse(hasattr(value, "training_supported"))
        self.assertEqual(len(set(ids)), 30)
        from core.trainer.model_identity import create_training_model_identity
        wire = copy.deepcopy(self.wire)
        wire["model_identity"] = create_training_model_identity(provider_id="other", model_family="yolo11",
            model_scale="n", architecture_head="detect").to_dict()
        self.error("unsupported_training_plan_target", lambda: plan.training_plan_from_dict(rehash_plan(wire)))

    def test_target_checkpoint_tensor_compatibility_not_attested(self):
        wire = copy.deepcopy(self.wire); wire["checkpoint_identity"] = checkpoint_wire(0, hashlib.sha256(b"").hexdigest())
        value = plan.training_plan_from_dict(rehash_plan(wire))
        self.assertEqual(value.checkpoint_identity.byte_count, 0)
        for name in ("tensor_compatible", "can_train", "checkpoint_path", "checkpoint_reference"):
            self.assertFalse(hasattr(value, name))

    def import_guard(self, module):
        code = '''import importlib.abc,sys,os,socket,subprocess
from contextlib import ExitStack
from unittest.mock import patch
def forbidden(n):
 return n.split('.')[0] in {'PIL','numpy','cv2','ultralytics','torch','fastapi','gui'} or n.startswith(('core.trainer.materialized','core.trainer.snapshot_spec','core.trainer.output_','core.trainer.materialization'))
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,n,path=None,target=None):
  if forbidden(n):raise AssertionError(n)
sys.meta_path.insert(0,Guard())
import importlib
before=dict(os.environ)
with ExitStack() as stack:
 for name in ('builtins.open','io.open','pathlib.Path.stat','pathlib.Path.lstat','socket.socket','socket.create_connection','subprocess.Popen','os.system'):
  stack.enter_context(patch(name,side_effect=AssertionError(name)))
 importlib.import_module(''' + repr(module) + ''')
assert before==dict(os.environ)
assert not any(forbidden(n) for n in sys.modules)
allowed={'core','core.trainer','models','models.ultralytics','models.ultralytics.train',
 'core.trainer.training_plan','core.trainer.training_plan_builder','core.trainer.dataset_split_plan',
 'core.trainer.checkpoint_identity','core.trainer.model_identity','core.trainer.task_identity',
 'core.trainer.adapter_identity','core.trainer.geometry_policy',
 'models.ultralytics.train.training_config','models.ultralytics.train.model_support'}
assert {n for n in sys.modules if n.split('.')[0] in {'core','models'}} <= allowed
'''
        self.assertEqual(fresh_script(code), "")

    def test_guards_pure_import_allowlist(self):
        self.import_guard("core.trainer.training_plan")
        self.assertEqual(plan.__all__, ["TrainingPlan", "TrainingPlanError", "training_plan_from_dict",
                                      "training_plan_from_json", "validate_training_plan_value"])

    def test_guards_builder_import_inert(self):
        self.import_guard("core.trainer.training_plan_builder")
        self.assertEqual(builder.__all__, ["create_training_plan", "revalidate_training_plan"])

    def test_guards_split_import_remains_pure(self):
        self.import_guard("core.trainer.dataset_split_plan")
        from core.trainer.materialized_snapshot import MaterializedSnapshot
        self.assertIs(split.MaterializedSnapshot, MaterializedSnapshot)
        self.assertEqual(split.canonical_json(self.wire), canonical(self.wire).encode())
        fresh_script('''
import typing
from pathlib import Path
from core.trainer import dataset_split_plan as candidate
from core.trainer.materialized_snapshot import MaterializedSnapshot
from core.trainer.dataset_split_plan import MaterializedSnapshot as explicit
assert explicit is candidate.MaterializedSnapshot is MaterializedSnapshot
ns = {}
exec("from core.trainer.dataset_split_plan import *", ns)
assert ns["MaterializedSnapshot"] is MaterializedSnapshot
# Released public names and resolved hints are independent of checkout history.
public = frozenset({
    "AutomaticSplitPolicy", "DatasetSplitPlan", "DatasetSplitPlanError", "ExplicitSplitPolicy",
    "MaterializedSnapshot", "Path", "SPLIT_ASSIGNMENT_DOMAIN", "SPLIT_PLAN_DOMAIN",
    "SPLIT_PLAN_SCHEMA_VERSION", "annotations", "asdict", "canonical_json",
    "create_dataset_split_plan", "dataclass", "dataset_split_plan_from_dict",
    "dataset_split_plan_from_json", "dataset_split_plan_response", "hashlib", "json",
    "load_materialized_snapshot", "re", "validate_dataset_split_plan",
})
expected_hints = {
    "asdict": {},
    "canonical_json": {"return": bytes},
    "create_dataset_split_plan": {
        "snapshot_id": str, "split": dict, "root": Path, "return": dict},
    "dataclass": {},
    "dataset_split_plan_from_dict": {"return": candidate.DatasetSplitPlan},
    "dataset_split_plan_from_json": {"value": str | bytes, "return": candidate.DatasetSplitPlan},
    "dataset_split_plan_response": {
        "plan": candidate.DatasetSplitPlan, "snapshot": MaterializedSnapshot, "return": dict},
    "load_materialized_snapshot": {"snapshot_id": str, "return": MaterializedSnapshot},
    "validate_dataset_split_plan": {
        "plan": candidate.DatasetSplitPlan, "snapshot": MaterializedSnapshot, "return": type(None)},
}
assert set(ns) - {"__builtins__"} == public
assert len(public) == 22 and set(candidate.__all__) == public
for _ in range(3):
    assert candidate.MaterializedSnapshot is explicit is MaterializedSnapshot
    repeated = {}
    exec("from core.trainer.dataset_split_plan import *", repeated)
    assert set(repeated) - {"__builtins__"} == public
    for name, expected in expected_hints.items():
        assert typing.get_type_hints(getattr(candidate, name)) == expected, name
    assert typing.get_type_hints(candidate.load_materialized_snapshot) == {
        "snapshot_id": str, "return": MaterializedSnapshot}
''')

    def test_guard_string_size_matches_canonical_utf8_without_whole_json_encoder(self):
        strings = ["plain", 'quote" and slash\\', "line\n\t\x00", "\u00e9\u4e2d\U0001f642"]
        original = plan._canonical
        def canonical_container(value):
            if type(value) is str:
                raise AssertionError("Primitive string needs no container encoder")
            return original(value)
        for item in strings:
            size = len(canonical(item).encode("utf-8"))
            with patch.object(plan, "_canonical", side_effect=canonical_container):
                with patch.object(plan, "_MAX_BYTES", size):
                    plan._wire_guard(item)
                    plan._nominal_resource_guard(item)
                with patch.object(plan, "_MAX_BYTES", size - 1):
                    self.error("training_plan_too_large", lambda: plan._wire_guard(item))
                    self.error("training_plan_too_large", lambda: plan._nominal_resource_guard(item))
        self.error("invalid_training_plan", lambda: plan._wire_guard("\ud800"))

    def test_guards_serialization_no_io_network_process(self):
        before = dict(os.environ)
        with ExitStack() as stack:
            for name in ("builtins.open", "io.open", "pathlib.Path.stat", "pathlib.Path.lstat",
                         "os.stat", "os.lstat", "socket.socket", "socket.create_connection",
                         "subprocess.Popen", "os.system"):
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
            value = plan.training_plan_from_dict(self.wire)
            for method in (value.to_dict, value.to_json, value.semantic_payload):
                method()
            plan.training_plan_from_json(value.to_json())
            plan.validate_training_plan_value(value)
        self.assertEqual(dict(os.environ), before)

    def test_guards_envelope_error_precedence(self):
        messages = {
            "invalid_training_plan": "The training plan is invalid.",
            "unsupported_training_plan_schema": "The training plan schema is unsupported.",
            "training_plan_too_large": "The training plan exceeds the v1 wire limits.",
            "invalid_training_plan_split": "The training split plan is invalid.",
            "invalid_training_plan_checkpoint": "The training checkpoint content identity is invalid.",
            "invalid_training_plan_initialization": "The training initialization commitment is invalid.",
            "invalid_training_plan_research_settings": "The requested training settings are invalid.",
            "invalid_training_plan_model": "The training semantic model identity is invalid.",
            "invalid_training_plan_task": "The training task identity is invalid.",
            "invalid_training_plan_adapter": "The training adapter identity is invalid.",
            "invalid_training_plan_config": "The training configuration is invalid.",
            "invalid_training_plan_geometry_policy": "The training geometry policy is invalid.",
            "unsupported_training_plan_target": "The training model target is not recognized.",
            "training_plan_target_mismatch": "The training target authorities are incompatible.",
            "training_plan_digest_mismatch": "The training plan digest does not match.",
            "training_plan_locator_invalid": "The snapshot locator is invalid.",
            "training_plan_snapshot_not_found": "The training snapshot does not exist.",
            "training_plan_snapshot_invalid": "The training snapshot could not be freshly verified.",
            "training_plan_snapshot_mismatch": "The plan and snapshot bindings disagree.",
            "training_plan_split_mismatch": "The split plan is inconsistent with the freshly verified snapshot.",
        }
        self.assertEqual(dict(plan._MESSAGES), messages)
        for code, message in messages.items():
            error = plan.TrainingPlanError(code)
            self.assertIsInstance(error, ValueError)
            self.assertEqual((error.code, str(error)), (code, message))
        wire = copy.deepcopy(self.wire); wire["schema_version"] = 2; wire["task_identity"]["task_digest"] = "d" * 64
        self.error("unsupported_training_plan_schema", lambda: plan.training_plan_from_dict(wire))
        wire["extra"] = 1
        self.error("invalid_training_plan", lambda: plan.training_plan_from_dict(wire))
        wire = copy.deepcopy(self.wire); wire["schema_version"] = 2; wire["checkpoint_identity"]["byte_count"] = 10 ** 20
        self.error("training_plan_too_large", lambda: plan.training_plan_from_dict(wire))
        value = plan.training_plan_from_dict(self.wire)
        object.__setattr__(value, "schema_version", 2)
        object.__setattr__(value.checkpoint_identity, "byte_count", 10 ** 20)
        self.error("training_plan_too_large", value.to_dict)
        attacks = [
            (("schema_version", 2), ("training_config.adapter_identity", self.wire["training_config"]["adapter_identity"]),
             ("training_config.epochs", 10 ** 20)),
            (("plan_id", "x" * 1_048_577),),
            (("plan_digest", "x" * 1_048_577),),
        ]
        for path in ("schema_version", "snapshot_id", "split_plan.spec_digest", "checkpoint_identity.byte_count",
                     "model_identity.model_family", "task_identity.task_kind", "adapter_identity.adapter_id",
                     "training_config.epochs", "training_config.adapter_identity.adapter_contract_version",
                     "geometry_policy.policy_kind", "split_plan.split_policy.policy_version"):
            attacks.append((("schema_version", 2), (path, 10 ** 20)))
        for path, item in (
            ("split_plan.train_member_ids", tuple("x" * 64 for _ in range(15_651))),
            ("split_plan.split_policy", {"bad": [None, "x" * 1_048_577]}),
            ("training_config.adapter_identity", {"bad": [None, 10 ** 20]}),
            ("geometry_policy.policy_kind", [None, "x" * 1_048_577]),
            ("training_config.epochs", [[[[[[[[[1]]]]]]]]]),
        ):
            attacks.append((("schema_version", 2), (path, item)))
        for mutations in attacks:
            with self.subTest(paths=[path for path, _ in mutations]):
                value = plan.training_plan_from_dict(self.wire)
                for path, item in mutations:
                    owner = value
                    parts = path.split(".")
                    for name in parts[:-1]:
                        owner = getattr(owner, name)
                    object.__setattr__(owner, parts[-1], item)
                boundaries = (lambda: plan.validate_training_plan_value(value), value.to_dict,
                              value.to_json, value.semantic_payload,
                              lambda: builder.revalidate_training_plan(value, root=None))
                with patch("pathlib.Path.stat", side_effect=AssertionError("IO forbidden")):
                    for action in boundaries:
                        error = self.error("training_plan_too_large", action)
                        self.assertEqual(str(error), messages["training_plan_too_large"])
        for schema, expected in ((2, "unsupported_training_plan_schema"), (1, "invalid_training_plan_config")):
            value = plan.training_plan_from_dict(self.wire)
            object.__setattr__(value, "schema_version", schema)
            object.__setattr__(value.training_config, "adapter_identity", self.wire["training_config"]["adapter_identity"])
            self.error(expected, value.to_dict)
        value = plan.training_plan_from_dict(self.wire)
        object.__setattr__(value, "plan_id", "bad")
        self.error("training_plan_digest_mismatch", value.to_dict)
        calls = {}
        def poison(name):
            calls[name] = calls.get(name, 0) + 1
            raise AssertionError("Foreign hook: " + name)
        class UnhashableMeta(type):
            __hash__ = None
        class Unhashable(metaclass=UnhashableMeta):
            pass
        class PoisonMeta(type):
            def __hash__(cls): return poison("hash")
            def __eq__(cls, other): return poison("equality")
            def __instancecheck__(cls, other): return poison("instance")
            def __subclasscheck__(cls, other): return poison("subclass")
        class Poison(metaclass=PoisonMeta):
            def __getattribute__(self, name): return poison("attribute")
            def __len__(self): return poison("length")
            def __iter__(self): return poison("iteration")
            def __getitem__(self, key): return poison("mapping")
            def __fspath__(self): return poison("path")
        class SpoofMeta(PoisonMeta):
            def __hash__(cls):
                calls["hash"] = calls.get("hash", 0) + 1
                return hash(split.DatasetSplitPlan)
            def __eq__(cls, other):
                calls["equality"] = calls.get("equality", 0) + 1
                return True
        class Spoof(Poison, metaclass=SpoofMeta):
            pass
        class IOMeta(PoisonMeta):
            def __hash__(cls): return hash(open("foreign-hook"))
        class IOForeign(Poison, metaclass=IOMeta):
            pass
        owners = (("split_plan", "split"), ("checkpoint_identity", "checkpoint"),
                  ("model_identity", "model"), ("task_identity", "task"),
                  ("adapter_identity", "adapter"), ("training_config", "config"),
                  ("geometry_policy", "geometry_policy"))
        with patch("builtins.open", side_effect=AssertionError("Foreign IO")) as opened, \
                patch("pathlib.Path.stat", side_effect=AssertionError("Foreign stat")):
            for foreign in (Unhashable, Poison, Spoof, IOForeign):
                for name, code in owners:
                    for state, expected in (("oversized", "training_plan_too_large"),
                                            ("schema", "unsupported_training_plan_schema"),
                                            ("owner", "invalid_training_plan_" + code)):
                        value = plan.training_plan_from_dict(self.wire)
                        object.__setattr__(value, name, foreign())
                        if state != "owner":
                            object.__setattr__(value, "schema_version", 2)
                        if state == "oversized":
                            object.__setattr__(value, "plan_id", "x" * 1_048_577)
                        for action in (lambda: plan.validate_training_plan_value(value), value.to_dict,
                                       value.to_json, value.semantic_payload,
                                       lambda: builder.revalidate_training_plan(value, root=None)):
                            error = self.error(expected, action)
                            self.assertEqual(str(error), messages[expected])
                        args = intent_values()
                        args[name] = foreign()
                        self.error("invalid_training_plan_" + code,
                                   lambda: builder.create_training_plan(root=None, **args))
                        sibling = args["training_config"] if name == "geometry_policy" else args["geometry_policy"]
                        object.__setattr__(sibling, "epochs" if name == "geometry_policy" else "policy_kind",
                                           10 ** 20)
                        error = self.error("training_plan_too_large",
                                           lambda: builder.create_training_plan(root=None, **args))
                        self.assertEqual(str(error), messages["training_plan_too_large"])
                for path in ("split_plan.train_member_ids", "split_plan.split_policy",
                             "checkpoint_identity.sha256", "model_identity.model_family", "task_identity.task_kind",
                             "adapter_identity.adapter_id", "training_config.epochs",
                             "training_config.adapter_identity", "geometry_policy.policy_kind"):
                    value = plan.training_plan_from_dict(self.wire)
                    owner_name, field = path.split(".")
                    object.__setattr__(getattr(value, owner_name), field, foreign())
                    code = dict(owners)[owner_name]
                    self.error("invalid_training_plan_" + code, value.to_dict)
            self.assertEqual(calls, {})
            opened.assert_not_called()

    def test_guards_nested_error_precedence(self):
        order = [("split_plan", "split_plan_digest", "split"), ("checkpoint_identity", "sha256", "checkpoint"),
                 ("model_identity", "model_digest", "model"), ("task_identity", "task_digest", "task"),
                 ("adapter_identity", "adapter_contract_version", "adapter"),
                 ("training_config", "epochs", "config"), ("geometry_policy", "policy_kind", "geometry_policy")]
        for index, (name, field, code) in enumerate(order):
            wire = copy.deepcopy(self.wire)
            for other, badfield, _ in order[index:]:
                wire[other][badfield] = 0 if badfield == "epochs" else 99 if badfield == "adapter_contract_version" else "other"
            self.error("invalid_training_plan_" + code, lambda: plan.training_plan_from_dict(wire))
        value = plan.training_plan_from_dict(self.wire)
        object.__setattr__(value.split_plan, "split_plan_digest", "f" * 64)
        object.__setattr__(value, "checkpoint_identity", {})
        self.error("invalid_training_plan_split", value.to_dict)

    def test_guards_programmer_errors_not_hidden(self):
        with patch.object(geometry, "validate_training_geometry_policy_task", side_effect=RuntimeError("bug")):
            with self.assertRaisesRegex(RuntimeError, "bug"):
                plan.training_plan_from_dict(self.wire)
        with patch.object(models, "validate_ultralytics_model_binding", side_effect=RuntimeError("bug")):
            with self.assertRaisesRegex(RuntimeError, "bug"):
                plan.training_plan_from_dict(self.wire)

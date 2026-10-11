"""Provider vocabulary and compatibility do not imply executable support."""

from contextlib import ExitStack
from dataclasses import fields
import inspect
import json
import unittest
from unittest.mock import patch

from core.trainer import model_identity as model
from core.trainer import task_identity as task
from core.trainer import adapter_identity as adapter
from models.ultralytics.train import model_support as module
from models.ultralytics.train import training_config as config
from tests.core.trainer.test_model_identity import check_import_isolation, check_no_effects, run_script


FAMILIES = ("yolov8", "yolo11", "yolo26")
HEADS = ("detect", "instance_segment")
SCALES = ("n", "s", "m", "l", "x")
TASKS = {"detect": "object_detection", "instance_segment": "instance_segmentation"}
ADAPTERS = {"detect": "ultralytics-yolo-detection", "instance_segment": "ultralytics-yolo-segmentation"}
MODEL_FIELDS = ("schema_version", "provider_id", "model_family", "model_scale",
                "architecture_head", "model_id", "model_digest")


class UltralyticsModelSupportTests(unittest.TestCase):
    def build(self, **changes):
        return module.create_ultralytics_model_identity(**{
            "model_family": "yolov8", "model_scale": "n", "architecture_head": "detect", **changes})

    def targets(self, head=None):
        return tuple(value for value in module.enumerate_ultralytics_model_targets()
                     if head is None or value.architecture_head == head)

    def task(self, head="detect"):
        return task.create_training_task_identity(TASKS[head])

    def adapter(self, head="detect"):
        return adapter.create_training_adapter_identity(ADAPTERS[head])

    def config(self, head="detect", **changes):
        return config.create_ultralytics_yolo_training_config(
            self.adapter(head), **{"epochs": 100, "batch_size": 4, "training_seed": 42, **changes})

    def bind(self, value=None, **changes):
        return module.validate_ultralytics_model_binding(self.build() if value is None else value,
            **{"task_identity": self.task(), "adapter_identity": self.adapter(),
               "training_config": self.config(), **changes})

    def reject(self, callback, code=None, kind=module.UltralyticsModelSupportError):
        with self.assertRaises(kind) as caught:
            callback()
        if code:
            self.assertEqual(caught.exception.code, code)
        return caught.exception

    def reject_vocabulary(self, key, values):
        for value in values:
            with self.subTest(key=key, value=value):
                self.reject(lambda: self.build(**{key: value}),
                            kind=(module.UltralyticsModelSupportError, model.TrainingModelIdentityError))

    def test_all_thirty_targets_exact_unique_order(self):
        values = module.enumerate_ultralytics_model_targets()
        expected = [("ultralytics", family, scale, head)
                    for family in FAMILIES for head in HEADS for scale in SCALES]
        actual = [(v.provider_id, v.model_family, v.model_scale, v.architecture_head) for v in values]
        self.assertIs(type(values), tuple)
        self.assertEqual(actual, expected)
        self.assertEqual(len(values), 30)
        self.assertEqual(len(set(values)), 30)
        self.assertEqual(len({v.model_id for v in values}), 30)
        self.assertEqual(module.ULTRALYTICS_MODEL_PROVIDER_ID, "ultralytics")
        self.assertEqual(module.ULTRALYTICS_MODEL_FAMILIES, FAMILIES)
        self.assertEqual(module.ULTRALYTICS_MODEL_SCALES, SCALES)
        self.assertEqual(module.ULTRALYTICS_ARCHITECTURE_HEADS, HEADS)

    def test_provider_builder_required_arguments(self):
        params = inspect.signature(module.create_ultralytics_model_identity).parameters
        self.assertEqual(tuple(params), ("model_family", "model_scale", "architecture_head"))
        for name, parameter in params.items():
            self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(parameter.default, inspect.Parameter.empty)
            values = dict(model_family="yolov8", model_scale="n", architecture_head="detect")
            del values[name]
            with self.assertRaises(TypeError):
                module.create_ultralytics_model_identity(**values)
        with self.assertRaises(TypeError):
            module.create_ultralytics_model_identity("yolov8", "n", "detect")

    def test_generic_core_accepts_provider_unknown_tokens(self):
        for key, value in (("provider_id", "other"), ("model_family", "yolov11"),
                           ("model_scale", "nano"), ("architecture_head", "semantic_segment")):
            values = dict(provider_id="ultralytics", model_family="yolov8", model_scale="n", architecture_head="detect")
            values[key] = value
            identity = model.create_training_model_identity(**values)
            self.assertEqual(getattr(identity, key), value)
            self.reject(lambda: module.validate_ultralytics_model_identity(identity),
                        "unrecognized_ultralytics_model_target")

    def test_provider_namespace_closed(self):
        for provider in ("other", "yolo", "models-ultralytics"):
            value = model.create_training_model_identity(provider_id=provider, model_family="yolov8",
                                                        model_scale="n", architecture_head="detect")
            self.reject(lambda: module.validate_ultralytics_model_identity(value),
                        "unrecognized_ultralytics_model_target")
        with self.assertRaises(model.TrainingModelIdentityError):
            model.create_training_model_identity(provider_id="Ultralytics", model_family="yolov8",
                                                 model_scale="n", architecture_head="detect")

    def test_family_aliases_and_unknown_rejected(self):
        self.reject_vocabulary("model_family", ("yolov11", "yolo8", "YOLO11", " yolo11", "yolo26-e",
                                               "yoloe-26", "future", "yolov8n.pt", "YOLO11 Segmentation"))

    def test_scale_aliases_and_unknown_rejected(self):
        self.reject_vocabulary("model_scale", ("nano", "small", "medium", "large", "xlarge", "N", " n", "", "z"))

    def test_head_aliases_and_unknown_rejected(self):
        self.reject_vocabulary("architecture_head", ("seg", "segment", "semantic_segment", "semantic_segmentation",
                                                     "detection", "DETECT", "-seg", "future"))

    def test_provider_validator_detaches_and_revalidates(self):
        value = self.build()
        result = module.validate_ultralytics_model_identity(value)
        self.assertEqual(result, value)
        self.assertIsNot(result, value)
        object.__setattr__(value, "model_scale", "s")
        self.assertEqual(result, self.build())
        self.reject(lambda: module.validate_ultralytics_model_identity(value),
                    "training_model_digest_mismatch", model.TrainingModelIdentityError)

    def test_provider_model_exact_type_required(self):
        for value in (None, {}, self.build().to_dict(), "yolov8n.pt", self.task(), object()):
            self.reject(lambda: module.validate_ultralytics_model_identity(value),
                        "invalid_training_model_identity", model.TrainingModelIdentityError)
            self.reject(lambda: self.bind(value=value) if value is not None else module.validate_ultralytics_model_binding(
                None, task_identity=self.task(), adapter_identity=self.adapter(), training_config=self.config()),
                "invalid_training_model_identity", model.TrainingModelIdentityError)

    def test_forged_model_rejected(self):
        for absent in MODEL_FIELDS:
            value = object.__new__(model.TrainingModelIdentity)
            for key, item in self.build().to_dict().items():
                if key != absent:
                    object.__setattr__(value, key, item)
            self.reject(lambda: module.validate_ultralytics_model_identity(value),
                        "invalid_training_model_identity", model.TrainingModelIdentityError)
        value = self.build()
        object.__setattr__(value, "model_id", "0" * 64)
        self.reject(lambda: self.bind(value), "training_model_digest_mismatch", model.TrainingModelIdentityError)

    def test_detect_task_mapping_all_families_scales(self):
        for value in self.targets("detect"):
            with self.subTest(value=value):
                self.assertIsNone(module.validate_ultralytics_model_task(value, self.task()))

    def test_instance_segment_task_mapping_all_families_scales(self):
        for value in self.targets("instance_segment"):
            with self.subTest(value=value):
                self.assertIsNone(module.validate_ultralytics_model_task(value, self.task("instance_segment")))

    def test_cross_head_task_rejected(self):
        for value in self.targets():
            wrong = "instance_segment" if value.architecture_head == "detect" else "detect"
            self.reject(lambda: module.validate_ultralytics_model_task(value, self.task(wrong)),
                        "ultralytics_model_task_mismatch")

    def test_semantic_segmentation_no_target(self):
        semantic = task.create_training_task_identity("semantic_segmentation")
        for value in self.targets():
            self.reject(lambda: module.validate_ultralytics_model_task(value, semantic), "ultralytics_model_task_mismatch")

    def test_task_exact_type_and_forged_value_rejected(self):
        child_type = type("ChildTask", (task.TrainingTaskIdentity,), {})
        child = child_type(**self.task().to_dict())
        for value in (None, {}, self.task().to_dict(), "object_detection", child):
            self.reject(lambda: module.validate_ultralytics_model_task(self.build(), value),
                        "invalid_ultralytics_model_binding")
        forged = object.__new__(task.TrainingTaskIdentity)
        self.reject(lambda: module.validate_ultralytics_model_task(self.build(), forged),
                    "invalid_training_task_identity", task.TrainingTaskIdentityError)
        value = self.task()
        object.__setattr__(value, "task_digest", "0" * 64)
        self.reject(lambda: module.validate_ultralytics_model_task(self.build(), value),
                    "training_task_digest_mismatch", task.TrainingTaskIdentityError)

    def test_detect_adapter_mapping_all_families_scales(self):
        for value in self.targets("detect"):
            self.assertIsNone(module.validate_ultralytics_model_adapter(value, self.adapter()))

    def test_instance_segment_adapter_mapping_all_families_scales(self):
        for value in self.targets("instance_segment"):
            self.assertIsNone(module.validate_ultralytics_model_adapter(value, self.adapter("instance_segment")))

    def test_cross_head_adapter_rejected(self):
        for value in self.targets():
            wrong = "instance_segment" if value.architecture_head == "detect" else "detect"
            self.reject(lambda: module.validate_ultralytics_model_adapter(value, self.adapter(wrong)),
                        "ultralytics_model_adapter_mismatch")

    def test_adapter_exact_type_forged_and_unknown_version_rejected(self):
        child_type = type("ChildAdapter", (adapter.TrainingAdapterIdentity,), {})
        for value in (None, {}, self.adapter().to_dict(), ADAPTERS["detect"], child_type(**self.adapter().to_dict())):
            self.reject(lambda: module.validate_ultralytics_model_adapter(self.build(), value),
                        "invalid_ultralytics_model_binding")
        forged = object.__new__(adapter.TrainingAdapterIdentity)
        self.reject(lambda: module.validate_ultralytics_model_adapter(self.build(), forged),
                    "invalid_training_adapter_identity", adapter.TrainingAdapterIdentityError)
        value = self.adapter()
        object.__setattr__(value, "adapter_contract_version", 2)
        self.reject(lambda: module.validate_ultralytics_model_adapter(self.build(), value),
                    "unsupported_training_adapter_contract_version", adapter.TrainingAdapterIdentityError)

    def test_adapter_generation_independent(self):
        for head in HEADS:
            expected = (ADAPTERS[head], 1)
            for value in self.targets(head):
                reference = self.adapter(head)
                self.assertEqual((reference.adapter_id, reference.adapter_contract_version), expected)
                module.validate_ultralytics_model_adapter(value, reference)

    def test_config_adapter_mapping_all_targets(self):
        for value in self.targets():
            self.assertIsNone(module.validate_ultralytics_model_config(value, self.config(value.architecture_head)))

    def test_config_cross_head_rejected(self):
        for value in self.targets():
            wrong = "instance_segment" if value.architecture_head == "detect" else "detect"
            self.reject(lambda: module.validate_ultralytics_model_config(value, self.config(wrong)),
                        "ultralytics_model_config_adapter_mismatch")

    def test_config_exact_type_and_forged_value_rejected(self):
        for value in (None, {}, self.config().to_dict(), self.adapter()):
            self.reject(lambda: module.validate_ultralytics_model_config(self.build(), value), "invalid_ultralytics_model_binding")
        for absent in ("schema_version", "adapter_identity", "epochs", "batch_size", "training_seed"):
            value = object.__new__(config.UltralyticsYoloTrainingConfig)
            for field in fields(config.UltralyticsYoloTrainingConfig):
                if field.name != absent:
                    object.__setattr__(value, field.name, getattr(self.config(), field.name))
            self.reject(lambda: module.validate_ultralytics_model_config(self.build(), value),
                        "invalid_training_config", config.UltralyticsYoloTrainingConfigError)
        value = self.config()
        object.__setattr__(value, "epochs", 501)
        self.reject(lambda: module.validate_ultralytics_model_config(self.build(), value),
                    "unsupported_training_config_value", config.UltralyticsYoloTrainingConfigError)

    def test_combined_binding_all_targets(self):
        for value in self.targets():
            head = value.architecture_head
            self.assertIsNone(self.bind(value, task_identity=self.task(head), adapter_identity=self.adapter(head),
                                       training_config=self.config(head)))

    def test_combined_binding_error_precedence(self):
        self.reject(lambda: module.validate_ultralytics_model_binding(None, task_identity=None,
            adapter_identity=None, training_config=None), "invalid_training_model_identity", model.TrainingModelIdentityError)
        for name in ("task_identity", "adapter_identity", "training_config"):
            self.reject(lambda: self.bind(**{name: None}), "invalid_ultralytics_model_binding")
        unknown = model.create_training_model_identity(provider_id="other", model_family="yolov8",
                                                       model_scale="n", architecture_head="detect")
        self.reject(lambda: self.bind(unknown, training_config=None), "invalid_ultralytics_model_binding")
        self.reject(lambda: self.bind(unknown, task_identity=self.task("instance_segment")),
                    "unrecognized_ultralytics_model_target")
        self.reject(lambda: self.bind(task_identity=self.task("instance_segment"),
            adapter_identity=self.adapter("instance_segment"), training_config=self.config("instance_segment")),
            "ultralytics_model_task_mismatch")
        self.reject(lambda: self.bind(adapter_identity=self.adapter("instance_segment"),
            training_config=self.config("instance_segment")), "ultralytics_model_adapter_mismatch")
        self.reject(lambda: self.bind(training_config=self.config("instance_segment")),
                    "ultralytics_model_config_adapter_mismatch")
        values = (self.build(), self.task(), self.adapter(), self.config())
        calls = []
        stages = ("_model_value", "_task_value", "_adapter_value", "_config_value",
                  "_recognize", "_task_match", "_adapter_match", "_config_match")
        with ExitStack() as stack:
            for name in stages:
                original = getattr(module, name)
                def record(*args, name=name, original=original):
                    calls.append(name)
                    return original(*args)
                stack.enter_context(patch.object(module, name, side_effect=record))
            module.validate_ultralytics_model_binding(values[0], task_identity=values[1],
                adapter_identity=values[2], training_config=values[3])
        self.assertEqual(tuple(calls), stages)
        self.assertTrue(all(str(module.UltralyticsModelSupportError(code)) == text for code, text in {
            "invalid_ultralytics_model_binding": "The Ultralytics model binding is invalid.",
            "unrecognized_ultralytics_model_target": "The Ultralytics semantic model target is unrecognized.",
            "ultralytics_model_task_mismatch": "The model and training task are incompatible.",
            "ultralytics_model_adapter_mismatch": "The model and training adapter are incompatible.",
            "ultralytics_model_config_adapter_mismatch": "The model and training configuration adapter are incompatible.",
        }.items()))

    def test_config_fields_and_identity_unchanged(self):
        self.assertEqual(tuple(f.name for f in fields(config.UltralyticsYoloTrainingConfig)),
                         ("schema_version", "adapter_identity", "epochs", "batch_size", "training_seed"))
        value = self.build()
        for values in ((1, 1, 0), (500, 64, 2147483647), (100, 4, 42)):
            intent = self.config(epochs=values[0], batch_size=values[1], training_seed=values[2])
            module.validate_ultralytics_model_config(value, intent)
            self.assertEqual(value, self.build())
            self.assertFalse(hasattr(intent, "digest"))

    def test_filename_path_label_url_class_non_authority(self):
        for value in ("yolov8n.pt", "yolo11s-seg.pt", "C:\\models\\yolov8n.pt", "https://example/yolov8n.pt",
                      "YOLOv8", type("YOLOModelRunner", (), {})()):
            self.reject(lambda: module.validate_ultralytics_model_identity(value), kind=model.TrainingModelIdentityError)
            for key in ("model_family", "model_scale", "architecture_head"):
                self.reject(lambda: self.build(**{key: value}),
                            kind=(model.TrainingModelIdentityError, module.UltralyticsModelSupportError))
        for key in ("path", "checkpoint", "url", "runner", "display_name"):
            with self.assertRaises(TypeError):
                self.build(**{key: "yolov8n.pt"})

    def test_no_training_support_readiness_or_checkpoint_claim(self):
        for name in ("supported_models", "supported_for_training", "can_train", "runtime_available", "readiness"):
            self.assertFalse(hasattr(module, name))
        for value in self.targets():
            self.assertEqual(set(value.to_dict()), set(MODEL_FIELDS))
            for name in ("training_supported", "checkpoint", "task_kind", "adapter_identity", "readiness"):
                self.assertFalse(hasattr(value, name))
        self.assertNotIn("checkpoint", inspect.signature(module.validate_ultralytics_model_binding).parameters)
        self.assertIn("does not grant executable training support", module.__doc__)

    def test_provider_import_allowlist_and_isolation(self):
        check_import_isolation(self, "models.ultralytics.train.model_support", {
            "core.trainer.model_identity", "core.trainer.task_identity", "core.trainer.adapter_identity",
            "models.ultralytics.train.training_config"}, provider=True)

    def test_package_initializers_and_root_facade_inert(self):
        script = '''import sys
import core.trainer, models, models.ultralytics, models.ultralytics.train
assert 'core.trainer.model_identity' not in sys.modules
assert 'models.ultralytics.train.model_support' not in sys.modules
assert all(name not in vars(models) for name in models.__all__)
import models.ultralytics.train.model_support
assert all(name not in vars(models) for name in models.__all__)
assert not any(name.startswith('core.models') or name.split('.')[0] in
               {'torch','ultralytics','numpy','PIL','cv2','gui','fastapi'} for name in sys.modules)
'''
        run_script(script)

    def test_no_io_process_network_or_device_effects(self):
        def exercise(api):
            for value in api.enumerate_ultralytics_model_targets():
                head = value.architecture_head
                api.validate_ultralytics_model_identity(value)
                api.validate_ultralytics_model_task(value, self.task(head))
                api.validate_ultralytics_model_adapter(value, self.adapter(head))
                api.validate_ultralytics_model_config(value, self.config(head))
                api.validate_ultralytics_model_binding(value, task_identity=self.task(head),
                    adapter_identity=self.adapter(head), training_config=self.config(head))
            with self.assertRaises(api.UltralyticsModelSupportError):
                api.create_ultralytics_model_identity(model_family="unknown", model_scale="n", architecture_head="detect")
        check_no_effects(self, "models.ultralytics.train.model_support", exercise)

    def test_child_domain_errors_preserved_and_programmer_errors_propagate(self):
        values = (self.build(), self.task(), self.adapter(), self.config())
        targets = ((model, "training_model_identity_from_dict", model.TrainingModelIdentityError("unsupported_training_model_schema")),
                   (task, "training_task_identity_from_dict", task.TrainingTaskIdentityError("unsupported_training_task_schema")),
                   (adapter, "training_adapter_identity_from_dict", adapter.TrainingAdapterIdentityError("unsupported_training_adapter_schema")),
                   (config, "UltralyticsYoloTrainingConfig", config.UltralyticsYoloTrainingConfigError("unsupported_training_config_schema")))
        for child, name, domain_error in targets:
            for defect in (domain_error, RuntimeError("PRIVATE"), TypeError("PRIVATE"), MemoryError("PRIVATE")):
                # Preserve class identity when injecting a constructor defect.
                actual_name = "__post_init__" if name == "UltralyticsYoloTrainingConfig" else name
                actual_child = config.UltralyticsYoloTrainingConfig if actual_name == "__post_init__" else child
                with patch.object(actual_child, actual_name, side_effect=defect):
                    with self.assertRaises(type(defect)) as caught:
                        module.validate_ultralytics_model_binding(values[0], task_identity=values[1],
                            adapter_identity=values[2], training_config=values[3])
                    self.assertIs(caught.exception, defect)


if __name__ == "__main__":
    unittest.main()

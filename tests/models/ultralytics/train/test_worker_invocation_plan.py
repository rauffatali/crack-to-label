"""Pure invocation intent does not admit publication custody or enable execution."""

import copy
from dataclasses import FrozenInstanceError, replace
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from core.trainer import checkpoint_identity, training_run, training_workspace
from models.ultralytics.train import model_support, worker
from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values, wire_from_values


def request_for(model, *, epochs=10):
    checkpoint = b"opaque synthetic checkpoint"
    values = intent_values(head=model.architecture_head, family=model.model_family,
                           scale=model.model_scale, epochs=epochs)
    values["checkpoint_identity"] = checkpoint_identity.checkpoint_identity_from_dict(
        checkpoint_wire(byte_count=len(checkpoint), sha=hashlib.sha256(checkpoint).hexdigest()))
    plan = wire_from_values(values)
    resource = model_support.resolve_model_target(model).resource_name
    inputs = tuple(sorted(((resource, checkpoint),
        ("data.yaml", b'{"names":["crack"],"train":"train.txt","val":"validation.txt"}'),
        ("train.txt", b""), ("validation.txt", b""))))
    value = {"schema_version": 1, "kind": training_run.PROVIDER_KIND, "plan": plan,
             "publication_id": "a" * 64, "manifest_sha256": "b" * 64,
             "model": {"resource_name": resource, "checkpoint_input": resource},
             "recipe": plan["training_config"],
             "files": [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in inputs]}
    return training_workspace.ExecutionRequest(training_run._canonical(value), inputs)


class InvocationPlanTests(unittest.TestCase):
    def test_trusted_initial_load_uses_admitted_bytes_and_restores_vendor_loader(self):
        checkpoint = Path.cwd() / "inert-fixture.pt"
        payload = b"admitted checkpoint fixture"
        original = Mock(side_effect=lambda stream, **kwargs: stream.read())
        tasks = SimpleNamespace(torch_load=original)
        framework = SimpleNamespace(YOLO=lambda name, *, task: tasks.torch_load(name, map_location="cpu"))

        self.assertEqual(worker._load_trusted_initial_model(framework, tasks, checkpoint, "detect", payload),
                         payload)
        self.assertIs(tasks.torch_load, original)
        self.assertEqual(original.call_count, 1)
        self.assertEqual(original.call_args.kwargs, {"map_location": "cpu"})

        for yolo in (lambda *args, **kwargs: None,
                     lambda *args, **kwargs: tasks.torch_load("some-other.pt")):
            framework.YOLO = yolo
            with self.assertRaises(training_run.TrainingRunError) as error:
                worker._load_trusted_initial_model(framework, tasks, checkpoint, "detect", payload)
            self.assertEqual(error.exception.code, "provider_preflight_failed")
            self.assertIs(tasks.torch_load, original)
        self.assertEqual(original.call_count, 1)

    def test_pinned_legacy_definitions_preserve_identity_and_topology(self):
        examples = (
            ("yolov8n.pt", "detect", "Detect", ["nc"],
             "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"),
            ("yolov8n-seg.pt", "segment", "Segment", ["nc", 32, 256],
             "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c"),
        )
        identity = {"model_family": "yolov8", "model_scale": "n"}
        for resource, task, head, args, digest in examples:
            with self.subTest(resource=resource):
                plan = worker.InvocationPlan(resource, task, resource, "data.yaml", (),
                                             "request", "plan", "publication", "manifest", digest, ())
                blueprint = {"nc": 80, "scale": "n", "scales": {"n": [0.33, 0.25, 1024]},
                             "backbone": [[-1, 1, "Conv", [64, 3, 2]]],
                             "head": [[-1, 1, "nn.Upsample", [None, 2, "nearest"]],
                                      [[15, 18, 21], 1, head, args]]}
                legacy = {"nc": 80, "ch": 3, "depth_multiple": 0.33, "width_multiple": 0.25,
                          "backbone": copy.deepcopy(blueprint["backbone"]),
                          "head": copy.deepcopy(blueprint["head"])}
                legacy["head"][0][3][0] = "None"
                normalize = worker._official_legacy_definition
                self.assertEqual(normalize(plan, identity, legacy, blueprint), blueprint)
                self.assertIsNone(normalize(plan, {**identity, "model_scale": "s"}, legacy, blueprint))
                self.assertIsNone(normalize(plan, {**identity, "model_family": "yolo11"}, legacy, blueprint))
                self.assertIsNone(normalize(plan, identity, {**legacy, "width_multiple": 0.5}, blueprint))
                self.assertIsNone(normalize(plan, identity, {**legacy, "head": []}, blueprint))
                wrong_head = copy.deepcopy(legacy)
                wrong_head["head"][-1][2] = "Detect" if head == "Segment" else "Segment"
                self.assertIsNone(normalize(plan, identity, wrong_head, blueprint))
                self.assertIsNone(normalize(replace(plan, checkpoint_sha256="0" * 64),
                                            identity, legacy, blueprint))

    def test_all_thirty_targets_preserve_explicit_intent_and_provenance(self):
        models = model_support.enumerate_ultralytics_model_targets()
        self.assertEqual(len(models), 30)
        for model in models:
            with self.subTest(model=model.model_id):
                request = request_for(model)
                before = request.to_dict()
                result = worker.plan_invocation(request)
                suffix = "-seg" if model.architecture_head == "instance_segment" else ""
                resource = model.model_family + model.model_scale + suffix + ".pt"
                self.assertEqual(result.model_resource, resource)
                self.assertEqual(result.checkpoint_input, resource)
                self.assertEqual(result.task, "segment" if suffix else "detect")
                self.assertEqual(result.data_input, "data.yaml")
                self.assertEqual(result.training_arguments, (("epochs", 10), ("batch", 2), ("seed", 7)))
                self.assertEqual(result.request_sha256, request.sha256)
                self.assertEqual(result.plan_digest, before["plan"]["plan_digest"])
                self.assertEqual(result.publication_id, before["publication_id"])
                self.assertEqual(result.manifest_sha256, before["manifest_sha256"])
                self.assertEqual(result.checkpoint_sha256, before["plan"]["checkpoint_identity"]["sha256"])
                self.assertEqual(result.input_files, tuple(tuple(row) for row in before["files"]))
                self.assertEqual(result, worker.plan_invocation(request))
                self.assertEqual(request.to_dict(), before)

    def test_result_is_immutable_and_execute_still_ignores_callbacks(self):
        request = request_for(model_support.enumerate_ultralytics_model_targets()[0])
        result = worker.plan_invocation(request)
        with self.assertRaises(FrozenInstanceError):
            result.task = "anything"
        with self.assertRaises(TypeError):
            result.training_arguments[0] = ("epochs", 500)
        callbacks = [Mock(side_effect=AssertionError("callback called")) for _ in range(3)]
        with self.assertRaises(training_run.TrainingRunError) as caught:
            worker.execute(request, *callbacks)
        self.assertEqual(caught.exception.code, "provider_preflight_failed")
        for callback in callbacks:
            callback.assert_not_called()

    def test_foreign_missing_tampered_or_unbounded_inputs_are_rejected(self):
        request = request_for(model_support.enumerate_ultralytics_model_targets()[0])
        value = request.to_dict()
        candidates = [None, value, object()]
        for key, replacement in (("model", {"resource_name": "https://weights", "checkpoint_input": "../weights"}),
                                 ("recipe", {**value["recipe"], "epochs": 501}),
                                 ("recipe", {**value["recipe"], "device": "cuda"})):
            changed = copy.deepcopy(value)
            changed[key] = replacement
            candidates.append(training_workspace.ExecutionRequest(training_run._canonical(changed), request.inputs))
        for missing in (value["model"]["checkpoint_input"], "data.yaml", "train.txt", "validation.txt"):
            inputs = tuple(pair for pair in request.inputs if pair[0] != missing)
            changed = copy.deepcopy(value)
            changed["files"] = [row for row in changed["files"] if row[0] != missing]
            candidates.append(training_workspace.ExecutionRequest(training_run._canonical(changed), inputs))
        changed_inputs = tuple((name, data + b"changed") if name.endswith(".pt") else (name, data)
                               for name, data in request.inputs)
        changed = copy.deepcopy(value)
        changed["files"] = [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in changed_inputs]
        candidates.append(training_workspace.ExecutionRequest(training_run._canonical(changed), changed_inputs))
        single_epoch = request_for(model_support.enumerate_ultralytics_model_targets()[0], epochs=1)
        changed = single_epoch.to_dict()
        changed["recipe"]["epochs"] = True
        candidates.append(training_workspace.ExecutionRequest(training_run._canonical(changed), single_epoch.inputs))
        for candidate in candidates:
            with self.subTest(candidate=type(candidate).__name__), self.assertRaises(training_run.TrainingRunError) as caught:
                worker.plan_invocation(candidate)
            self.assertEqual(caught.exception.code, "provider_preflight_failed")

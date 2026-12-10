"""GPU intent and host preflight remain separate from execution authority."""

import copy
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

from core.trainer import training_gpu as gpu, training_run as d, training_workspace as w
from models.ultralytics.train import checkpoint_catalog, model_support, worker
from tests.core.trainer import test_provider_native_integration as integration
from tests.models.ultralytics.train.test_worker_invocation_plan import request_for


DEVICE = "GPU-12345678-1234-1234-1234-123456789abc"


class GPURequestTests(unittest.TestCase):
    def test_named_discovery_preserves_numeric_telemetry_and_falls_back(self):
        with patch.object(gpu.subprocess, "run") as query:
            query.return_value = subprocess.CompletedProcess(
                [], 0, stdout=f"{DEVICE}, 6144, 6000, NVIDIA GeForce RTX 3060 Laptop GPU".encode())
            self.assertEqual(gpu.discover_devices(include_names=True),
                             [(DEVICE, 6144, 6000, "NVIDIA GeForce RTX 3060 Laptop GPU")])
            self.assertIn("--query-gpu=uuid,memory.total,memory.free,name", query.call_args.args[0])
            self.assertEqual(query.call_args.kwargs["timeout"], 3)
        with patch.object(gpu.subprocess, "run") as query:
            query.side_effect = [
                subprocess.CalledProcessError(1, ["nvidia-smi"]),
                subprocess.CompletedProcess([], 0, stdout=f"{DEVICE}, 6144, 6000".encode()),
            ]
            self.assertEqual(gpu.discover_devices(include_names=True), [(DEVICE, 6144, 6000, None)])
            self.assertIn("--query-gpu=uuid,memory.total,memory.free", query.call_args.args[0])

    def test_evaluation_admission_charges_image_grid_retained_model_and_native_masks(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS

        model = "yolov8n-seg.pt"
        size = checkpoint_catalog.CHECKPOINTS[model].byte_count
        compact = {"settings": {**DEFAULT_SETTINGS, "image_size": 96, "batch_size": 1}}
        expanded = {"settings": {**DEFAULT_SETTINGS, "image_size": 320, "max_detections": 128},
                    "max_image_pixels": 1024**2}
        largest_retained = 64 << 20
        base_total, base_free = gpu.evaluation_memory_requirements(model, compact, size)
        total, free = gpu.evaluation_memory_requirements(model, expanded, largest_retained)
        self.assertGreater(total, base_total)
        self.assertGreater(free, base_free)
        value, _ = self.request()
        baseline = checkpoint_catalog.CHECKPOINTS["yolov8n.pt"]
        value["plan"]["checkpoint_identity"].update(byte_count=baseline.byte_count, sha256=baseline.sha256)
        value["files"].append(["yolov8n.pt", largest_retained, "f" * 64])
        value["evaluation"] = {**expanded, "checkpoint_bytes": largest_retained, "checkpoint_sha256": "f" * 64}
        detected_total, detected_free = gpu.evaluation_memory_requirements("yolov8n.pt", expanded, largest_retained)
        with patch.object(gpu, "_query_devices", return_value=((DEVICE, detected_total, detected_free - 1),)):
            with self.assertRaises(d.TrainingRunError) as refused:
                gpu.preflight(value)
            self.assertEqual(refused.exception.code, "provider_quota_exceeded")
        with patch.object(gpu, "_query_devices", return_value=((DEVICE, detected_total, detected_free),)):
            gpu.preflight(value)

    def request(self, *, family="yolov8", epochs=1):
        target = next(item for item in model_support.enumerate_ultralytics_model_targets()
                      if (item.model_family, item.model_scale, item.architecture_head) == (family, "n", "detect"))
        base = request_for(target, epochs=epochs)
        value = base.to_dict()
        integration.ProviderNativeIntegration._set_production_budget(value, recipe="cpu-smoke-v1")
        value.update(schema_version=2, accelerator={
            "kind": "cuda", "device_uuid": DEVICE, "profile": gpu.PROFILE,
        })
        return value, base.inputs

    def test_device_is_bound_to_the_canonical_digest(self):
        value, inputs = self.request()
        first = w.ExecutionRequest(d._canonical(value), inputs)
        value["accelerator"]["device_uuid"] = DEVICE[:-1] + "d"
        second = w.ExecutionRequest(d._canonical(value), inputs)
        self.assertNotEqual(first.sha256, second.sha256)
        self.assertEqual(first.to_dict()["accelerator"]["device_uuid"], DEVICE)

    def test_rejects_malformed_or_unsupported_accelerator_and_recipe(self):
        value, inputs = self.request()
        alternatives = []
        for field, update in (
            ("schema_version", 1), ("schema_version", True), ("recipe_profile", "cpu-research-v1"),
            ("accelerator", {}),
            ("accelerator", {**value["accelerator"], "device_uuid": "cuda:0"}),
            ("accelerator", {**value["accelerator"], "profile": "arbitrary"}),
            ("accelerator", {**value["accelerator"], "memory": 8192}),
        ):
            changed = copy.deepcopy(value)
            changed[field] = update
            alternatives.append((changed, inputs))
        missing = copy.deepcopy(value)
        del missing["accelerator"]
        alternatives.append((missing, inputs))
        alternatives.extend((self.request(family="yolo11"), self.request(epochs=4)))
        for changed, contents in alternatives:
            with self.subTest(changed=changed.get("accelerator")), self.assertRaises(d.TrainingRunError):
                w.ExecutionRequest(d._canonical(changed), contents).to_dict()

    def test_rejects_checkpoint_mismatch_without_querying_a_device(self):
        value, _ = self.request()
        with patch.object(gpu.subprocess, "run") as query, self.assertRaises(d.TrainingRunError) as error:
            gpu.preflight(value)
        self.assertEqual(error.exception.code, "provider_preflight_failed")
        query.assert_not_called()

    def test_device_telemetry_controls_preflight(self):
        value, _ = self.request()
        identity = value["plan"]["checkpoint_identity"]
        pin = checkpoint_catalog.CHECKPOINTS["yolov8n.pt"]
        identity["sha256"], identity["byte_count"] = pin.sha256, pin.byte_count
        value["files"].append(["yolov8n.pt", identity["byte_count"], identity["sha256"]])
        for reply, code in (
            (f"{DEVICE}, 6144, 4096", None),
            (f"{DEVICE}, 6144, 4095", "provider_quota_exceeded"),
            (f"{DEVICE}, 6144, [N/A]", "executor_unavailable"),
            (f"{DEVICE[:-1]}d, 6144, 6000", "executor_unavailable"),
            (f"{DEVICE}, 6144, 6145", "executor_unavailable"),
            (f"{DEVICE}, 4096, 4096", "executor_unavailable"),
        ):
            with self.subTest(reply=reply), patch.object(gpu.subprocess, "run") as query:
                query.return_value = subprocess.CompletedProcess([], 0, stdout=reply.encode())
                if code is None:
                    gpu.preflight(value)
                    self.assertEqual(query.call_args.args[0][1], "--id=" + DEVICE)
                    self.assertEqual(query.call_args.kwargs["timeout"], 3)
                else:
                    with self.assertRaises(d.TrainingRunError) as error:
                        gpu.preflight(value)
                    self.assertEqual(error.exception.code, code)

    def test_gpu_request_cannot_fall_back_to_cpu_worker(self):
        request = {"execution": {"accelerator": {"kind": "cuda"}}}
        context = worker._AdmittedFramework(request, None)
        with patch.object(context, "initialize") as initialize, self.assertRaises(d.TrainingRunError) as error:
            worker.execute(request, Mock(), Mock(), Mock(), _framework=context)
        self.assertEqual(error.exception.code, "executor_unavailable")
        initialize.assert_not_called()

    def test_larger_official_checkpoint_requires_more_device_memory(self):
        value, _ = self.request()
        name = "yolo26x-seg.pt"
        pin = checkpoint_catalog.CHECKPOINTS[name]
        value["model"]["resource_name"] = name
        identity = value["plan"]["checkpoint_identity"]
        identity["sha256"], identity["byte_count"] = pin.sha256, pin.byte_count
        value["files"].append([name, pin.byte_count, pin.sha256])
        value.update(recipe_profile="trusted-research-v1")
        minimum_total, _ = gpu.model_memory_requirements(name, 2, True)
        self.assertGreater(minimum_total, 6144)
        with patch.object(gpu.subprocess, "run") as query, self.assertRaises(d.TrainingRunError) as error:
            query.return_value = subprocess.CompletedProcess([], 0, stdout=f"{DEVICE}, 6144, 6144".encode())
            gpu.preflight(value)
        self.assertEqual(error.exception.code, "executor_unavailable")
        query.assert_called_once()

    def test_scope_accepts_only_its_created_cgroup(self):
        scope = gpu.WorkerScope()
        intended = Path("/sys/fs/cgroup/app.slice") / scope.unit
        unrelated = intended.with_name("unrelated.scope")
        with patch.object(gpu, "_bus") as bus, patch.object(gpu, "scope_for") as observed:
            observed.side_effect = [unrelated, intended, intended, unrelated]
            scope.attach(4321)
            self.assertEqual(scope.directory, intended)
            self.assertIn("4321", bus.call_args.args)
            scope.verify(4322)
            with self.assertRaises(d.TrainingRunError) as error:
                scope.verify(4323)
            self.assertEqual(error.exception.code, "ownership_unverified")

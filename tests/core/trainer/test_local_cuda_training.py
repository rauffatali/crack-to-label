"""Local CUDA admission is advisory; historical and strict admission stay bounded."""
import os
import sys
import unittest
from unittest.mock import patch
from core.trainer import training_gpu as gpu, training_run as d, training_capacity as capacity
from core.trainer import training_research_settings as settings
from core.trainer.training_submission_intent import validate_intent
from gui.web.backend.schemas import TrainerStartRequest
from tests.core.trainer.test_expanded_research_settings import expanded_settings
from tests.core.trainer.test_training_capacity import extended_workload
from tests.core.trainer.test_training_gpu import GPURequestTests, DEVICE


def local_settings(amp=False):
    return {**expanded_settings(320),"schema_version":3,"amp":amp}


class LocalCudaTests(unittest.TestCase):
    def test_schema_round_trip_and_effective_precision(self):
        body,_=extended_workload("a"*64,100,100,device=DEVICE)
        body.update(workload="local_research",batch_size=4,research_settings=local_settings(True))
        self.assertEqual(TrainerStartRequest.model_validate(body).model_dump(),body)
        validate_intent("training",body)
        args=settings.framework_arguments(body["research_settings"])
        self.assertIs(args["amp"],True)
        effective={key:str(value) for key,value in {"nbs":16,"warmup_epochs":1.0,
                    "close_mosaic":0,"warmup_bias_lr":0.0,**args}.items()}
        settings.validate_effective(effective,body["research_settings"])
        with self.assertRaises(d.TrainingRunError):
            settings.validate_effective({**effective,"amp":"False"},body["research_settings"])
        for changed in ({"device":"cpu"},{"workload":"research"},{"profile":"strict-linux-cpu-v1"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                TrainerStartRequest.model_validate({**body,**changed})
            with self.assertRaises(d.TrainingRunError):
                validate_intent("training",{**body,**changed})

    def test_precision_is_bound_to_canonical_plan(self):
        from core.trainer import training_plan as plan
        from tests.core.trainer.test_training_plan import literal_wire, rehash_plan
        values=[rehash_plan({**literal_wire(),"research_settings":local_settings(amp)}) for amp in (False,True)]
        a,b=[plan.training_plan_from_dict(v) for v in values]
        self.assertNotEqual(a.plan_digest,b.plan_digest)
        self.assertEqual(a.to_dict(),values[0])
        self.assertEqual(b.to_dict(),values[1])
        with self.assertRaises(plan.TrainingPlanError):
            plan.training_plan_from_dict(rehash_plan({**literal_wire(),"schema_version":True}))

    def test_advisory_estimate_is_calibrated_and_monotonic(self):
        from core.trainer.training_gpu import local_cuda_estimate_mib
        actual=local_cuda_estimate_mib("yolov8n.pt",4,320)
        self.assertGreater(actual,1166)
        self.assertLess(actual,4096)
        self.assertGreater(local_cuda_estimate_mib("yolov8n.pt",8,320),actual)
        self.assertGreater(local_cuda_estimate_mib("yolov8n.pt",4,640),actual)
        self.assertGreater(local_cuda_estimate_mib("yolov8n-seg.pt",4,320),actual)
        self.assertEqual(gpu.model_memory_requirements("yolov8n.pt",4,True,image_size=320),(7627,4096))

    def test_new_policy_only_for_explicit_versioned_local_training(self):
        from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS
        value,_=GPURequestTests().request()
        pin=CHECKPOINTS["yolov8n.pt"]
        value["plan"]["checkpoint_identity"].update(byte_count=pin.byte_count,sha256=pin.sha256)
        value["files"].append(["yolov8n.pt",pin.byte_count,pin.sha256])
        value["plan"]["research_settings"]=local_settings()
        value["recipe"]["batch_size"]=4
        value.update(recipe_profile=capacity.LOCAL_RESEARCH_RECIPE,execution_profile="trusted-local-v1")
        value["accelerator"]["profile"]=gpu.TRUSTED_PROFILE
        self.assertTrue(gpu.uses_local_cuda_policy(value))
        with patch.object(gpu,"_query_devices",return_value=[(DEVICE,6144,1800)]):
            gpu.preflight(value)
            with self.assertRaises(d.TrainingRunError):
                gpu.preflight({**value,"plan":{**value["plan"],"research_settings":expanded_settings(320)}})
        self.assertFalse(gpu.uses_local_cuda_policy({**value,"evaluation":{}}))
        self.assertFalse(gpu.uses_local_cuda_policy({**value,"execution_profile":"strict-linux-cpu-v1"}))
        self.assertIsNone(gpu.allocator_fraction(value))
        self.assertEqual(gpu.allocator_fraction({**value,"recipe_profile":capacity.TRUSTED_RESEARCH_RECIPE}),.375)
        with patch.object(gpu,"_query_devices",return_value=[(DEVICE,6144,0)]),self.assertRaises(d.TrainingRunError):
            gpu.preflight(value)

    def test_adaptive_host_memory_budget_is_local_cuda_training_only(self):
        from types import SimpleNamespace
        value, _ = GPURequestTests().request()
        value.update(recipe_profile=capacity.LOCAL_RESEARCH_RECIPE,
                     execution_profile="trusted-local-v1")
        value["plan"]["research_settings"] = local_settings(True)
        value["accelerator"]["profile"] = gpu.TRUSTED_PROFILE
        gib = 1 << 30
        for available, expected in ((5*gib, 3*gib), (8*gib, 6*gib), (24*gib, 22*gib)):
            with self.subTest(available=available), patch("psutil.virtual_memory",
                    return_value=SimpleNamespace(total=32*gib, available=available)):
                self.assertEqual(gpu.host_memory_limit(value), expected)
        for available in (4*gib, 5*gib-1, 33*gib):
            with self.subTest(available=available), patch("psutil.virtual_memory",
                    return_value=SimpleNamespace(total=32*gib, available=available)):
                with self.assertRaises(d.TrainingRunError) as error:
                    gpu.host_memory_limit(value)
                self.assertEqual(error.exception.code, "provider_quota_exceeded")
        other = [
            {**value, "evaluation": {}},
            {**value, "execution_profile": "strict-linux-cpu-v1"},
            {**value, "recipe_profile": capacity.TRUSTED_RESEARCH_RECIPE},
            {**value, "plan": {**value["plan"], "research_settings": expanded_settings(320)}},
            {key: item for key, item in value.items() if key != "accelerator"},
        ]
        with patch("psutil.virtual_memory", side_effect=AssertionError("fixed profiles must not sample RAM")):
            for execution in other:
                self.assertEqual(gpu.host_memory_limit(execution), gpu.HOST_MEMORY)

    def test_adaptive_linux_scope_requires_exact_controller_bound_and_finite_worker_limit(self):
        from pathlib import Path
        gib = 1 << 30
        name = "ctl-trainer-gpu-" + "a"*32 + ".scope"
        rows = {"cgroup": "0::/user.slice/" + name, "memory.max": str(6*gib), "pids.max": str(gpu.TASKS)}
        with patch.object(Path, "read_text", lambda path, **kwargs: rows[path.name]), \
             patch.object(gpu.os, "sysconf", side_effect=lambda key: {"SC_PHYS_PAGES":32*gib//4096,
                              "SC_PAGE_SIZE":4096}[key], create=True):
            self.assertEqual(gpu.scope_for(1, memory_limit=6*gib).name, name)
            self.assertEqual(gpu.scope_for("self", memory_limit=None).name, name)
            for limit in (gpu.HOST_MEMORY, 7*gib):
                with self.assertRaises(d.TrainingRunError):
                    gpu.scope_for(1, memory_limit=limit)
            for bad in ("max", str(2*gib), str(33*gib)):
                rows["memory.max"] = bad
                with self.assertRaises(d.TrainingRunError):
                    gpu.scope_for("self", memory_limit=None)
            rows["memory.max"] = str(6*gib)
            rows["pids.max"] = "33"
            with self.assertRaises(d.TrainingRunError):
                gpu.scope_for("self", memory_limit=None)
        scope = gpu.WorkerScope(memory_limit=6*gib)
        directory = Path("/sys/fs/cgroup/user.slice") / scope.unit
        with patch.object(gpu, "_bus") as bus, patch.object(gpu, "scope_for", return_value=directory) as observed:
            scope.attach(4321)
            self.assertIn(str(6*gib), bus.call_args.args)
            scope.verify(4321)
            self.assertEqual(observed.call_count, 2)
            for call in observed.call_args_list:
                self.assertEqual(call.kwargs, {"memory_limit": 6*gib})

    @unittest.skipUnless(sys.platform == "linux" and
                         os.environ.get("CTL_QUALIFY_RECOVERY_CGROUP") == "1",
                         "requires real user systemd cgroups")
    def test_native_adaptive_linux_scope_keeps_cessation_and_exact_bound(self):
        import subprocess
        import sys
        limit = 4 << 30
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", "import time; time.sleep(60)"])
        scope = gpu.WorkerScope(memory_limit=limit)
        try:
            scope.attach(child.pid)
            scope.verify(child.pid)
            self.assertEqual(int((scope.directory / "memory.max").read_text()), limit)
            self.assertEqual(gpu.scope_for(child.pid, memory_limit=None), scope.directory)
            with self.assertRaises(d.TrainingRunError):
                gpu.scope_for(child.pid)  # The restricted verifier must not accept this bound.
            scope.stop_and_verify()
            child.wait(timeout=10)
            scope.verify_empty()
            print("ADAPTIVE_CGROUP_VERIFIED", limit, flush=True)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            scope.stop_and_verify()

    def test_oom_errors_have_explicit_worker_code(self):
        from core.trainer.training_provider_worker import _provider_failure
        from types import SimpleNamespace
        class CUDAOOM(RuntimeError):pass
        torch=SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=CUDAOOM))
        with patch.dict("sys.modules",{"torch":torch}):
            self.assertEqual(_provider_failure(CUDAOOM("test"),accelerated=True),"cuda_out_of_memory")
            self.assertEqual(_provider_failure(CUDAOOM("test"),accelerated=False),"provider_execution_failed")
            self.assertEqual(_provider_failure(RuntimeError("CUDA out of memory"),accelerated=True),"provider_execution_failed")
        self.assertIn("cuda_out_of_memory",d.WORKER_PROVIDER_FAILURES)

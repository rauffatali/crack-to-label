"""Regression tests for keeping MIRAG CPU training responsive."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from models.train.ultralytics.cpu_thread_budget import (
    THREAD_ENV_KEYS,
    apply_training_thread_budget,
    cpu_budget_diagnostics,
    cpu_worker_environment,
    recommended_training_threads,
)


class TrainerSegmentationCpuBudgetTests(unittest.TestCase):
    def test_budget_reserves_one_thread_on_eight_thread_machine(self) -> None:
        self.assertEqual(recommended_training_threads(8), 7)

    def test_budget_scales_conservatively_on_smaller_machines(self) -> None:
        self.assertEqual(recommended_training_threads(1), 1)
        self.assertEqual(recommended_training_threads(2), 2)
        self.assertEqual(recommended_training_threads(4), 3)
        self.assertEqual(recommended_training_threads(6), 4)
        self.assertEqual(recommended_training_threads(7), 5)

    def test_budget_uses_more_capable_desktops_without_monopolizing_host(self) -> None:
        self.assertEqual(recommended_training_threads(12), 10)
        self.assertEqual(recommended_training_threads(32), 10)

    def test_cpu_child_environment_contains_all_native_caps(self) -> None:
        environment = cpu_worker_environment(device="cpu", logical_cpus=8)
        self.assertEqual(set(environment), set(THREAD_ENV_KEYS))
        self.assertTrue(all(value == "7" for value in environment.values()))
        self.assertEqual(environment["VECLIB_MAXIMUM_THREADS"], "7")
        diagnostic = cpu_budget_diagnostics(
            device="cpu", logical_cpus=8, environment=environment
        )
        self.assertEqual(diagnostic["training_threads"], 7)
        self.assertEqual(diagnostic["reserved_logical_cpus"], 1)
        self.assertEqual(diagnostic["native_thread_caps"], environment)

    def test_non_cpu_devices_receive_no_native_thread_caps(self) -> None:
        self.assertEqual(cpu_worker_environment(device="cuda:0", logical_cpus=8), {})
        self.assertEqual(cpu_worker_environment(device="mps", logical_cpus=8), {})
        self.assertIsNone(
            cpu_budget_diagnostics(device="cuda:0", logical_cpus=8)[
                "training_threads"
            ]
        )

    def test_apply_sets_thread_environments_and_effective_torch_limits(self) -> None:
        calls: dict[str, int] = {}
        fake_torch = types.SimpleNamespace(
            set_num_threads=lambda value: calls.__setitem__("intra", int(value)),
            set_num_interop_threads=lambda value: calls.__setitem__("interop", int(value)),
            get_num_threads=lambda: calls.get("intra", 0),
            get_num_interop_threads=lambda: calls.get("interop", 0),
        )
        before = {key: os.environ.get(key) for key in THREAD_ENV_KEYS}
        try:
            with patch.dict(sys.modules, {"torch": fake_torch}):
                result = apply_training_thread_budget(logical_cpus=8)
            self.assertEqual(result["logical_cpus"], 8)
            self.assertEqual(result["training_threads"], 7)
            self.assertEqual(result["reserved_logical_cpus"], 1)
            self.assertEqual(result["effective_torch_threads"], 7)
            self.assertEqual(result["effective_torch_interop_threads"], 2)
            self.assertEqual(calls, {"intra": 7, "interop": 2})
            for key in THREAD_ENV_KEYS:
                self.assertEqual(os.environ.get(key), "7")
        finally:
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_segmentation_launcher_passes_caps_in_popen_environment(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "trainer"
            / "task_local_execution.py"
        ).read_text(encoding="utf-8")
        environment_call = source.index("thread_environment = cpu_worker_environment(")
        update_call = source.index("environment.update(thread_environment)")
        popen_call = source.index("process = subprocess.Popen(")
        self.assertLess(environment_call, update_call)
        self.assertLess(update_call, popen_call)
        self.assertIn('"thread_environment": thread_environment', source)
        self.assertIn("apply_windows_cpu_affinity(", source)

    def test_segmentation_worker_applies_torch_budget_only_for_cpu(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "train"
            / "ultralytics"
            / "ultralytics_segmentation_training_worker.py"
        ).read_text(encoding="utf-8")
        self.assertIn('selected_device == "cpu"', source)
        self.assertIn("apply_training_thread_budget()", source)
        self.assertIn('value["cpu_thread_budget"] = dict(cpu_budget)', source)


if __name__ == "__main__":
    unittest.main()

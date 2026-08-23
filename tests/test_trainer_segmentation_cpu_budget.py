"""Regression tests for keeping MIRAG CPU training responsive."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from models.train.ultralytics.cpu_thread_budget import (
    apply_training_thread_budget,
    recommended_training_threads,
)


class TrainerSegmentationCpuBudgetTests(unittest.TestCase):
    def test_budget_reserves_two_threads_on_eight_thread_machine(self) -> None:
        self.assertEqual(recommended_training_threads(8), 6)

    def test_budget_scales_conservatively_on_smaller_machines(self) -> None:
        self.assertEqual(recommended_training_threads(1), 1)
        self.assertEqual(recommended_training_threads(2), 2)
        self.assertEqual(recommended_training_threads(4), 3)
        self.assertEqual(recommended_training_threads(6), 4)

    def test_budget_caps_large_desktops_without_monopolizing_host(self) -> None:
        self.assertEqual(recommended_training_threads(12), 8)
        self.assertEqual(recommended_training_threads(32), 8)

    def test_apply_sets_thread_environments_and_torch_limits(self) -> None:
        calls: dict[str, int] = {}
        fake_torch = types.SimpleNamespace(
            set_num_threads=lambda value: calls.__setitem__("intra", int(value)),
            set_num_interop_threads=lambda value: calls.__setitem__("interop", int(value)),
        )
        keys = (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
        before = {key: os.environ.get(key) for key in keys}
        try:
            with patch.dict(sys.modules, {"torch": fake_torch}):
                result = apply_training_thread_budget(logical_cpus=8)
            self.assertEqual(result["logical_cpus"], 8)
            self.assertEqual(result["training_threads"], 6)
            self.assertEqual(result["reserved_logical_cpus"], 2)
            self.assertEqual(calls, {"intra": 6, "interop": 2})
            for key in keys:
                self.assertEqual(os.environ.get(key), "6")
        finally:
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_segmentation_worker_applies_budget_before_shared_execute(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "train"
            / "ultralytics"
            / "ultralytics_segmentation_training_worker.py"
        ).read_text(encoding="utf-8")
        budget_call = source.index("cpu_budget = apply_training_thread_budget()")
        shared_execute = source.index("_worker.execute(")
        self.assertLess(budget_call, shared_execute)
        self.assertIn('value["cpu_thread_budget"] = dict(cpu_budget)', source)


if __name__ == "__main__":
    unittest.main()

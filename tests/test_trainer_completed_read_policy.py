"""Regression coverage for passive reads of clean completed Trainer runs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

from core.trainer.completion_read_policy import install_passive_completed_run_policy
from core.trainer.local_execution import (
    COLLECTING_ARTIFACTS,
    COMPLETED,
    FAILED,
    QUEUED,
    REAL_EXECUTION_MODE,
    RUNNING,
    STARTING,
    VALIDATING,
    VERIFYING,
    RunRegistry,
)
from core.trainer.task_local_execution import TaskAwareLocalRunService


class _PolicyHarness(TaskAwareLocalRunService):
    def __init__(self, root: Path) -> None:
        self.registry = RunRegistry(root / "run_registry.sqlite3")
        self._lock = threading.RLock()
        self.verify_calls = 0
        self.diagnostics: list[dict] = []

    def verify_artifacts(self, run_id: str, attempt_id: str) -> dict:
        self.verify_calls += 1
        return {
            "verified": True,
            "artifact_manifest_digest": "sha256:verified-artifacts",
        }

    def _finalization_diagnostic(self, run_id: str, attempt_id: str, **values) -> None:
        self.diagnostics.append({"run_id": run_id, "attempt_id": attempt_id, **values})


class TrainerCompletedReadPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        install_passive_completed_run_policy()

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = _PolicyHarness(self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _completed_run(self) -> tuple[str, str]:
        run = self.service.registry.create_run(
            {
                "display_name": "Completed model",
                "snapshot_id": "snapshot-" + "a" * 64,
                "snapshot_content_digest": "sha256:snapshot",
                "snapshot_specification_digest": "sha256:spec",
                "model_family_id": "yolo11-segmentation",
                "training_adapter_id": "ultralytics-yolo-segmentation",
                "executor_id": "local",
                "execution_mode": REAL_EXECUTION_MODE,
                "parameter_digest": "sha256:params",
                "checkpoint_reference_id": "builtin:yolo11-segmentation:nano",
            }
        )
        run_id = str(run["run_id"])
        self.service.registry.transition(run_id, VALIDATING)
        self.service.registry.transition(run_id, QUEUED)
        attempt = self.service.registry.create_attempt(run_id)
        attempt_id = str(attempt["attempt_id"])
        self.service.registry.update_attempt(attempt_id, status=STARTING)
        self.service.registry.transition(run_id, STARTING)
        self.service.registry.update_attempt(attempt_id, status=RUNNING)
        self.service.registry.transition(run_id, RUNNING)
        self.service.registry.transition(run_id, COLLECTING_ARTIFACTS)
        self.service.registry.transition(run_id, VERIFYING)
        self.service.registry.update_attempt(
            attempt_id,
            status=COMPLETED,
            exit_code=0,
            artifact_manifest_digest="sha256:verified-artifacts",
        )
        self.service.registry.transition(run_id, COMPLETED)
        return run_id, attempt_id

    def test_clean_completed_read_is_passive(self) -> None:
        run_id, _attempt_id = self._completed_run()
        result = self.service.reconcile(run_id)
        self.assertEqual(result["status"], COMPLETED)
        self.assertEqual(self.service.verify_calls, 0)
        self.assertEqual(self.service.diagnostics, [])

    def test_exit_zero_contradiction_still_uses_existing_repair(self) -> None:
        run_id, attempt_id = self._completed_run()
        self.service.registry.update_attempt(
            attempt_id,
            status=FAILED,
            exit_code=0,
            failure_code="INVALID_RUN_TRANSITION",
            safe_failure_message="stale completion race",
        )
        result = self.service.reconcile(run_id)
        self.assertEqual(result["status"], COMPLETED)
        self.assertEqual(self.service.verify_calls, 1)
        self.assertEqual(self.service.registry.get_attempt(attempt_id)["status"], COMPLETED)

    def test_nonzero_historical_failure_is_not_repaired_or_reverified(self) -> None:
        run_id, attempt_id = self._completed_run()
        self.service.registry.update_attempt(
            attempt_id,
            status=FAILED,
            exit_code=2,
            failure_code="TRAINING_WORKER_FAILED",
        )
        result = self.service.reconcile(run_id)
        self.assertEqual(result["status"], COMPLETED)
        self.assertEqual(self.service.verify_calls, 0)
        self.assertEqual(self.service.registry.get_attempt(attempt_id)["status"], FAILED)


if __name__ == "__main__":
    unittest.main()

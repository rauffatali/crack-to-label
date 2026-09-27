"""Regression coverage for successful Trainer completion reconciliation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

from core.trainer.local_execution import (
    COLLECTING_ARTIFACTS,
    COMPLETED,
    CREATED,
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


class _CompletionHarness(TaskAwareLocalRunService):
    def __init__(self, root: Path) -> None:
        # Intentionally avoid LocalRunService.__init__: these tests exercise the
        # state/reconciliation boundary with a real transactional RunRegistry.
        self.registry = RunRegistry(root / "run_registry.sqlite3")
        self._lock = threading.RLock()
        self.diagnostics: list[dict] = []

    def verify_artifacts(self, run_id: str, attempt_id: str) -> dict:
        return {
            "verified": True,
            "artifact_manifest_digest": "sha256:verified-artifacts",
        }

    def _is_diagnostic_attempt(self, run_id: str, attempt_id: str) -> bool:
        return False

    def _release_real_resources(self, run_id: str, attempt_id: str, release_state: str) -> None:
        return None

    def _finalization_diagnostic(self, run_id: str, attempt_id: str, **values) -> None:
        self.diagnostics.append({"run_id": run_id, "attempt_id": attempt_id, **values})


class TrainerCompletionIdempotenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = _CompletionHarness(self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, *, complete: bool = False) -> tuple[str, str]:
        run = self.service.registry.create_run(
            {
                "display_name": "Model1",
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
        self.service.registry.update_attempt(attempt_id, status=STARTING, started_at="2026-08-23T12:00:00+00:00")
        self.service.registry.transition(run_id, STARTING)
        self.service.registry.update_attempt(attempt_id, status=RUNNING)
        self.service.registry.transition(run_id, RUNNING)
        if complete:
            self.service.registry.transition(run_id, COLLECTING_ARTIFACTS)
            self.service.registry.transition(run_id, VERIFYING)
            self.service.registry.update_attempt(
                attempt_id,
                status=COMPLETED,
                exit_code=0,
                completed_at="2026-08-23T13:00:00+00:00",
                artifact_manifest_digest="sha256:verified-artifacts",
            )
            self.service.registry.transition(run_id, COMPLETED)
        return run_id, attempt_id

    def test_normal_successful_completion(self) -> None:
        run_id, attempt_id = self._run()
        result = self.service._finalize_exit(run_id, attempt_id, 0)
        self.assertEqual(result["status"], COMPLETED)
        attempt = self.service.registry.get_attempt(attempt_id)
        self.assertEqual(attempt["status"], COMPLETED)
        self.assertEqual(attempt["exit_code"], 0)
        self.assertIsNone(attempt["failure_code"])

    def test_repeated_finalization_after_completed_is_a_noop(self) -> None:
        run_id, attempt_id = self._run(complete=True)
        first = self.service._finalize_exit(run_id, attempt_id, 0)
        second = self.service._finalize_exit(run_id, attempt_id, 0)
        self.assertEqual(first["status"], COMPLETED)
        self.assertEqual(second["status"], COMPLETED)
        attempt = self.service.registry.get_attempt(attempt_id)
        self.assertEqual(attempt["status"], COMPLETED)
        self.assertIsNone(attempt["failure_code"])
        self.assertNotIn(
            "INVALID_RUN_TRANSITION",
            {str(item.get("failure_code")) for item in first.get("attempts", [])},
        )

    def test_startup_reconciliation_repairs_exit_zero_failed_current_attempt(self) -> None:
        run_id, attempt_id = self._run(complete=True)
        self.service.registry.update_attempt(
            attempt_id,
            status=FAILED,
            exit_code=0,
            failure_code="INVALID_RUN_TRANSITION",
            failure_stage="artifact_verification_failed",
            safe_failure_message="Run cannot transition from COMPLETED to COLLECTING_ARTIFACTS.",
        )
        result = self.service.reconcile(run_id)
        self.assertEqual(result["status"], COMPLETED)
        attempt = self.service.registry.get_attempt(attempt_id)
        self.assertEqual(attempt["status"], COMPLETED)
        self.assertEqual(attempt["exit_code"], 0)
        self.assertIsNone(attempt["failure_code"])
        self.assertIsNone(attempt["failure_stage"])
        self.assertEqual(attempt["artifact_manifest_digest"], "sha256:verified-artifacts")

    def test_genuine_nonzero_failure_is_not_rewritten_by_completed_repair(self) -> None:
        run_id, attempt_id = self._run(complete=True)
        self.service.registry.update_attempt(
            attempt_id,
            status=FAILED,
            exit_code=2,
            failure_code="TRAINING_WORKER_FAILED",
            failure_stage="TRAINING",
            safe_failure_message="The worker failed.",
        )
        result = self.service.reconcile(run_id)
        self.assertEqual(result["status"], COMPLETED)
        attempt = self.service.registry.get_attempt(attempt_id)
        self.assertEqual(attempt["status"], FAILED)
        self.assertEqual(attempt["exit_code"], 2)
        self.assertEqual(attempt["failure_code"], "TRAINING_WORKER_FAILED")

    def test_duplicate_success_finalizers_converge(self) -> None:
        run_id, attempt_id = self._run()
        errors: list[BaseException] = []
        results: list[str] = []

        def finalize() -> None:
            try:
                results.append(str(self.service._finalize_exit(run_id, attempt_id, 0)["status"]))
            except BaseException as exc:  # pragma: no cover - assertion captures it
                errors.append(exc)

        workers = [threading.Thread(target=finalize) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(results, [COMPLETED, COMPLETED])
        self.assertEqual(self.service.registry.get_run(run_id)["status"], COMPLETED)
        self.assertEqual(self.service.registry.get_attempt(attempt_id)["status"], COMPLETED)


if __name__ == "__main__":
    unittest.main()

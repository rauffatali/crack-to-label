"""Behavioral regressions for abandoning a Human Loop candidate cycle safely."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.service import HumanLoopService
from gui.web.backend.api import miirag_workflow


class _FakeRegistry:
    def __init__(self, run: dict):
        self.run = dict(run)

    def get_run(self, run_id: str) -> dict:
        if run_id != self.run.get("run_id"):
            raise AssertionError("unexpected run id")
        return dict(self.run)


class _FakeRunService:
    def __init__(self, run: dict, cancel_status: str):
        self.registry = _FakeRegistry(run)
        self.cancel_status = cancel_status
        self.cancelled: list[str] = []

    def cancel(self, run_id: str) -> dict:
        self.cancelled.append(run_id)
        result = dict(self.registry.run)
        result["status"] = self.cancel_status
        self.registry.run = dict(result)
        return result


class HumanLoopCycleCancelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name) / "output" / "miirag"
        self.service = HumanLoopService(self.root)
        self.started = datetime(2026, 9, 2, 6, 0, tzinfo=timezone.utc)
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id="v0",
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(self.root / "models" / "v0" / "best.pt"),
                parent_version=None,
                created_at=self.started,
                status=ModelVersionStatus.ACTIVE,
            )
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _handoff(self, *, run_id: str | None = None, status: str = "prepared") -> dict:
        value = {
            "schema_version": 1,
            "handoff_id": "handoff-test123",
            "purpose": "human-loop-adaptation",
            "created_at": self.started.isoformat(),
            "parent_version": "v0",
            "candidate_version": "v1",
            "batch_id": "batch-1",
            "status": status,
        }
        if run_id:
            value["trainer_run_id"] = run_id
        directory = self.root / "trainer_handoffs"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "handoff-test123.json").write_text(
            json.dumps(value, indent=2) + "\n",
            encoding="utf-8",
        )
        return value

    def test_cancel_candidate_rejects_it_and_keeps_active_model(self) -> None:
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id="v1",
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(self.root / "models" / "v1" / "best.pt"),
                parent_version="v0",
                created_at=self.started,
                status=ModelVersionStatus.CANDIDATE,
                metadata={"handoff_id": "handoff-test123", "trainer_run_id": "run-1"},
            )
        )
        self._handoff(run_id="run-1", status="candidate_registered")
        workflow = {
            "state": "CANDIDATE_READY",
            "active_model_id": "v0",
            "candidate_model_id": "v1",
            "pending_handoff": None,
        }
        with patch.object(miirag_workflow, "experiment_service", return_value=self.service), patch.object(
            miirag_workflow, "get_workflow_state", return_value=workflow
        ), patch.object(
            miirag_workflow,
            "_matching_trainer_run",
            return_value={"run_id": "run-1", "status": "COMPLETED"},
        ), patch.object(miirag_workflow, "clear_trainer_dataset", return_value=True):
            result = miirag_workflow.cancel_workflow_cycle(
                miirag_workflow.CancelWorkflowCyclePayload(reason="E2E user abort")
            )

        self.assertTrue(result["cancelled"])
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")
        self.assertEqual(self.service.model_registry.get("v1").status, ModelVersionStatus.REJECTED)
        handoff = json.loads((self.root / "trainer_handoffs" / "handoff-test123.json").read_text(encoding="utf-8"))
        self.assertEqual(handoff["status"], "cancelled")
        self.assertEqual(handoff["status_before_cancellation"], "candidate_registered")
        self.assertEqual(handoff["cancellation_reason"], "E2E user abort")
        self.assertEqual(handoff["trainer_run_status_at_cancel"], "COMPLETED")

    def test_cancel_frozen_handoff_without_run_unlocks_immediately(self) -> None:
        handoff = self._handoff()
        workflow = {
            "state": "TRAINING_IN_PROGRESS",
            "active_model_id": "v0",
            "candidate_model_id": None,
            "pending_handoff": handoff,
        }
        with patch.object(miirag_workflow, "experiment_service", return_value=self.service), patch.object(
            miirag_workflow, "get_workflow_state", return_value=workflow
        ), patch.object(miirag_workflow, "clear_trainer_dataset", return_value=True):
            result = miirag_workflow.cancel_workflow_cycle(
                miirag_workflow.CancelWorkflowCyclePayload(reason="Do not train this batch")
            )

        self.assertTrue(result["cancelled"])
        self.assertFalse(result["cancellation_pending"])
        persisted = json.loads((self.root / "trainer_handoffs" / "handoff-test123.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "cancelled")
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")

    def test_active_trainer_run_stays_locked_until_cooperative_cancel_finishes(self) -> None:
        handoff = self._handoff(run_id="run-1")
        workflow = {
            "state": "TRAINING_IN_PROGRESS",
            "active_model_id": "v0",
            "candidate_model_id": None,
            "pending_handoff": {**handoff, "trainer_run_status": "RUNNING"},
        }
        fake = _FakeRunService({"run_id": "run-1", "status": "RUNNING"}, "CANCELLING")
        with patch.object(miirag_workflow, "experiment_service", return_value=self.service), patch.object(
            miirag_workflow, "get_workflow_state", return_value=workflow
        ), patch.object(miirag_workflow.trainer_task_dispatch, "initialize_task_aware_services", return_value=None), patch.object(
            miirag_workflow.trainer_task_dispatch, "_task_run_service", return_value=fake
        ):
            result = miirag_workflow.cancel_workflow_cycle(
                miirag_workflow.CancelWorkflowCyclePayload(reason="Stop current candidate")
            )

        self.assertFalse(result["cancelled"])
        self.assertTrue(result["cancellation_pending"])
        self.assertEqual(fake.cancelled, ["run-1"])
        persisted = json.loads((self.root / "trainer_handoffs" / "handoff-test123.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "cancellation_requested")
        self.assertEqual(persisted["trainer_run_status_at_cancellation_request"], "CANCELLING")

    def test_pending_cancellation_auto_finalizes_after_trainer_stops(self) -> None:
        self._handoff(run_id="run-1", status="cancellation_requested")
        path = self.root / "trainer_handoffs" / "handoff-test123.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["cancellation_reason"] = "Stop current candidate"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        with patch.object(
            miirag_workflow,
            "_reconciled_matching_trainer_run",
            return_value={"run_id": "run-1", "status": "CANCELLED"},
        ), patch.object(miirag_workflow, "clear_trainer_dataset", return_value=True):
            pending = miirag_workflow._latest_pending_handoff(self.service)

        self.assertIsNone(pending)
        persisted = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "cancelled")
        self.assertEqual(persisted["trainer_run_status_at_cancel"], "CANCELLED")

    def test_pending_cancellation_stays_locked_when_run_reconciliation_is_unavailable(self) -> None:
        self._handoff(run_id="run-1", status="cancellation_requested")
        path = self.root / "trainer_handoffs" / "handoff-test123.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["cancellation_reason"] = "Stop current candidate"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        with patch.object(
            miirag_workflow,
            "_reconciled_matching_trainer_run",
            side_effect=OSError("registry temporarily unavailable"),
        ), patch.object(
            miirag_workflow,
            "_matching_trainer_run",
            return_value=None,
        ), patch.object(miirag_workflow, "clear_trainer_dataset") as clear_dataset:
            pending = miirag_workflow._latest_pending_handoff(self.service)

        self.assertIsNotNone(pending)
        self.assertEqual(pending["status"], "cancellation_requested")
        persisted = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "cancellation_requested")
        clear_dataset.assert_not_called()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

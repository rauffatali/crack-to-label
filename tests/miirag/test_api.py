"""API tests for the MIIRAG FastAPI router.

The tests mount only the MIIRAG router and replace the global Crack-to-Label
session accessor with a tiny dataset-scoped fake. This verifies HTTP contracts
without importing model weights or starting the full application.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.miirag import HumanLoopService, ModelVersionEntry, ModelVersionStatus
from gui.web.backend.api import miirag as miirag_api


class MiiragApiTests(unittest.TestCase):
    """Exercise config, feedback, evaluation, and model-lifecycle endpoints."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.tempdir.name) / "dataset"
        self.dataset_path.mkdir(parents=True)
        self.original_get_session = miirag_api.get_session
        miirag_api.get_session = lambda: SimpleNamespace(dataset_path=self.dataset_path)
        app = FastAPI()
        app.include_router(miirag_api.router)
        self.client = TestClient(app)
        self.started = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)
        self.service = HumanLoopService(self.dataset_path / "output" / "miirag")

    def tearDown(self) -> None:
        miirag_api.get_session = self.original_get_session
        self.tempdir.cleanup()

    def _feedback_payload(self, index: int, outcome: str) -> dict:
        final = None if outcome == "rejected" else {"polygons": [[[0, 0], [1, 2], [2, 0]]]}
        return {
            "feedback_session_id": f"session-{index}",
            "proposal_id": f"proposal-{index}",
            "image_id": f"images/{index}.jpg",
            "model_version": "yolo11-seg-v0",
            "outcome": outcome,
            "initial_proposal": {"polygons": [[[0, 0], [1, 1], [2, 0]]]},
            "final_annotation": final,
            "started_at": (self.started + timedelta(minutes=index)).isoformat(),
            "completed_at": (self.started + timedelta(minutes=index, seconds=12)).isoformat(),
            "edit_count": 0 if outcome == "accepted" else 2,
        }

    def _register_baseline(self, version_id: str = "v0"):
        return self.client.post(
            "/api/miirag/models/baseline",
            json={
                "version_id": version_id,
                "model_family": "yolo-segmentation",
                "checkpoint_path": f"models/{version_id}.pt",
                "metrics": {"dice": 0.70},
                "metadata": {"dataset_split": "baseline-v1.json"},
            },
        )

    def _register_candidate(self, version_id: str = "v1", parent_version: str = "v0") -> None:
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id=version_id,
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=f"models/{version_id}.pt",
                parent_version=parent_version,
                created_at=self.started + timedelta(minutes=1),
                status=ModelVersionStatus.CANDIDATE,
                metrics={"dice": 0.73},
                metadata={"feedback_batch_id": "batch-001"},
            )
        )

    def _evaluate(
        self,
        *,
        candidate_version: str = "v1",
        baseline_version: str = "v0",
        baseline_dice: float = 0.70,
        candidate_dice: float = 0.73,
        minimum_improvement: float = 0.01,
    ):
        return self.client.post(
            f"/api/miirag/models/{candidate_version}/evaluate",
            json={
                "baseline_version": baseline_version,
                "baseline_metrics": {"dice": baseline_dice, "correction_time_seconds": 20.0},
                "candidate_metrics": {"dice": candidate_dice, "correction_time_seconds": 17.0},
                "rules": [
                    {
                        "metric": "dice",
                        "direction": "maximize",
                        "minimum_improvement": minimum_improvement,
                        "required": True,
                    },
                    {
                        "metric": "correction_time_seconds",
                        "direction": "minimize",
                        "minimum_improvement": 1.0,
                        "required": True,
                    },
                ],
            },
        )

    def test_dataset_is_required(self) -> None:
        miirag_api.get_session = lambda: SimpleNamespace(dataset_path=None)
        response = self.client.get("/api/miirag/config")
        self.assertEqual(response.status_code, 409)

    def test_config_round_trip_persists_below_dataset_output(self) -> None:
        response = self.client.put(
            "/api/miirag/config",
            json={
                "enabled": True,
                "threshold": 2,
                "eligible_outcomes": ["accepted", "corrected", "redrawn"],
                "minimum_corrected": 1,
                "manual_promotion": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["enabled"])
        self.assertEqual(response.json()["threshold"], 2)
        self.assertIn("rejected", response.json()["eligible_outcomes"])

        restored = self.client.get("/api/miirag/config")
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json(), response.json())
        self.assertTrue(
            (self.dataset_path / "output" / "miirag" / "human_loop_config.json").is_file()
        )

    def test_capabilities_expose_only_registered_training_family(self) -> None:
        response = self.client.get("/api/miirag/capabilities")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["human_loop_available"])
        self.assertEqual(payload["supported_training_families"], ["yolo-segmentation"])
        self.assertEqual(
            payload["adapters"]["yolo-segmentation"],
            "ultralytics-yolo-segmentation",
        )

    def test_feedback_submission_updates_status_and_can_freeze(self) -> None:
        config = self.client.put(
            "/api/miirag/config",
            json={
                "enabled": True,
                "threshold": 2,
                "eligible_outcomes": ["accepted", "corrected", "redrawn"],
                "minimum_corrected": 1,
                "manual_promotion": True,
            },
        )
        self.assertEqual(config.status_code, 200)
        self.assertIn("rejected", config.json()["eligible_outcomes"])

        first = self.client.post("/api/miirag/feedback", json=self._feedback_payload(1, "accepted"))
        self.assertEqual(first.status_code, 201)
        self.assertFalse(first.json()["status"]["ready"])

        second = self.client.post("/api/miirag/feedback", json=self._feedback_payload(2, "corrected"))
        self.assertEqual(second.status_code, 201)
        self.assertTrue(second.json()["status"]["ready"])

        status = self.client.get("/api/miirag/feedback/yolo11-seg-v0/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["eligible_records"], 2)

        frozen = self.client.post(
            "/api/miirag/feedback/yolo11-seg-v0/freeze",
            json={"batch_id": "batch-001"},
        )
        self.assertEqual(frozen.status_code, 201)
        self.assertEqual(frozen.json()["batch_id"], "batch-001")
        self.assertEqual(len(frozen.json()["feedback_session_ids"]), 2)

        after = self.client.get("/api/miirag/feedback/yolo11-seg-v0/status")
        self.assertEqual(after.status_code, 200)
        self.assertEqual(after.json()["eligible_records"], 0)
        self.assertFalse(after.json()["ready"])

    def test_duplicate_feedback_returns_conflict(self) -> None:
        payload = self._feedback_payload(1, "accepted")
        self.assertEqual(self.client.post("/api/miirag/feedback", json=payload).status_code, 201)
        duplicate = self.client.post("/api/miirag/feedback", json=payload)
        self.assertEqual(duplicate.status_code, 409)

    def test_freeze_before_threshold_returns_conflict(self) -> None:
        response = self.client.post(
            "/api/miirag/feedback/yolo11-seg-v0/freeze",
            json={"batch_id": "too-early"},
        )
        self.assertEqual(response.status_code, 409)

    def test_register_baseline_and_list_model_history(self) -> None:
        created = self._register_baseline()
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["status"], "active")
        self.assertEqual(created.json()["version_id"], "v0")
        self.assertEqual(created.json()["metadata"]["role"], "baseline")

        listing = self.client.get("/api/miirag/models")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(len(listing.json()["versions"]), 1)
        self.assertEqual(listing.json()["versions"][0]["version_id"], "v0")
        self.assertEqual(listing.json()["history"], [])

    def test_second_active_baseline_for_same_family_is_rejected(self) -> None:
        self.assertEqual(self._register_baseline("v0").status_code, 201)
        duplicate_active = self._register_baseline("other-v0")
        self.assertEqual(duplicate_active.status_code, 409)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")

    def test_candidate_cannot_promote_without_persisted_evaluation(self) -> None:
        self.assertEqual(self._register_baseline().status_code, 201)
        self._register_candidate()
        response = self.client.post(
            "/api/miirag/models/v1/promote",
            json={"reason": "manual approval"},
        )
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")

    def test_failed_evaluation_blocks_promotion_and_keeps_v0_active(self) -> None:
        self.assertEqual(self._register_baseline().status_code, 201)
        self._register_candidate()
        evaluated = self._evaluate(candidate_dice=0.69)
        self.assertEqual(evaluated.status_code, 201)
        self.assertFalse(evaluated.json()["report"]["passed"])
        self.assertTrue(Path(evaluated.json()["report_path"]).is_file())

        promoted = self.client.post(
            "/api/miirag/models/v1/promote",
            json={"reason": "should fail"},
        )
        self.assertEqual(promoted.status_code, 409)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")
        self.assertEqual(self.service.model_registry.get("v1").status, ModelVersionStatus.CANDIDATE)

    def test_passed_evaluation_allows_promotion_then_rollback(self) -> None:
        self.assertEqual(self._register_baseline().status_code, 201)
        self._register_candidate()
        evaluated = self._evaluate()
        self.assertEqual(evaluated.status_code, 201)
        self.assertTrue(evaluated.json()["report"]["passed"])

        promoted = self.client.post(
            "/api/miirag/models/v1/promote",
            json={"reason": "passed agreed evaluation gate"},
        )
        self.assertEqual(promoted.status_code, 200)
        self.assertEqual(promoted.json()["status"], "active")
        self.assertEqual(self.service.model_registry.get("v0").status, ModelVersionStatus.SUPERSEDED)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v1")

        rolled_back = self.client.post(
            "/api/miirag/models/yolo-segmentation/rollback",
            json={"target_version": "v0", "reason": "runtime regression"},
        )
        self.assertEqual(rolled_back.status_code, 200)
        self.assertEqual(rolled_back.json()["version_id"], "v0")
        self.assertEqual(rolled_back.json()["status"], "active")
        self.assertEqual(self.service.model_registry.get("v1").status, ModelVersionStatus.SUPERSEDED)

        listing = self.client.get("/api/miirag/models").json()
        actions = [event["action"] for event in listing["history"]]
        self.assertEqual(actions, ["promote", "rollback"])

    def test_candidate_can_be_rejected_without_changing_active_model(self) -> None:
        self.assertEqual(self._register_baseline().status_code, 201)
        self._register_candidate()
        rejected = self.client.post(
            "/api/miirag/models/v1/reject",
            json={"reason": "failed boundary-quality review"},
        )
        self.assertEqual(rejected.status_code, 200)
        self.assertEqual(rejected.json()["status"], "rejected")
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v0")
        self.assertEqual(self.service.model_registry.history()[-1].action, "reject")

    def test_stale_passed_evaluation_cannot_promote_after_active_baseline_changes(self) -> None:
        self.assertEqual(self._register_baseline().status_code, 201)
        self._register_candidate("v1", "v0")
        self.assertTrue(self._evaluate(candidate_version="v1").json()["report"]["passed"])

        # Promote another candidate first, changing the active baseline after the
        # v1 report was created. The old report must no longer authorize v1.
        self._register_candidate("v2", "v0")
        self.assertTrue(self._evaluate(candidate_version="v2").json()["report"]["passed"])
        promoted_v2 = self.client.post("/api/miirag/models/v2/promote", json={"reason": "new active"})
        self.assertEqual(promoted_v2.status_code, 200)

        stale = self.client.post("/api/miirag/models/v1/promote", json={"reason": "stale report"})
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(self.service.model_registry.active("yolo-segmentation").version_id, "v2")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

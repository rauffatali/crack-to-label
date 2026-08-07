"""API tests for the MIIRAG FastAPI router.

The tests mount only the MIIRAG router and replace the global Crack-to-Label
session accessor with a tiny dataset-scoped fake.  This verifies HTTP contracts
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

from gui.web.backend.api import miirag as miirag_api


class MiiragApiTests(unittest.TestCase):
    """Exercise config, capability, feedback, and threshold endpoints."""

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


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

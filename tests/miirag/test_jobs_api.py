from __future__ import annotations

from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from gui.web.backend.api import miirag_jobs


class MIIRAGJobApiTests(unittest.TestCase):
    def setUp(self) -> None:
        with miirag_jobs._LOCK:
            miirag_jobs._JOBS.clear()
            miirag_jobs._ACTIVE_JOB_ID = None
        app = FastAPI()
        app.include_router(miirag_jobs.router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with miirag_jobs._LOCK:
                if miirag_jobs._ACTIVE_JOB_ID is None:
                    break
            time.sleep(0.01)

    def _wait(self, job_id: str) -> dict:
        deadline = time.time() + 2.0
        while time.time() < deadline:
            payload = self.client.get(f"/api/miirag/jobs/{job_id}").json()
            if payload["status"] in {"succeeded", "failed"}:
                return payload
            time.sleep(0.01)
        self.fail("MIIRAG test job did not finish")

    def test_prepare_job_completes_and_exposes_result(self) -> None:
        fake = SimpleNamespace(to_dict=lambda: {"profile_id": "demo", "train_count": 7})
        with patch.object(miirag_jobs, "prepare_configured_dataset", return_value=fake):
            started = self.client.post("/api/miirag/jobs/prepare", json={})
            self.assertEqual(started.status_code, 202)
            completed = self._wait(started.json()["job_id"])
        self.assertEqual(completed["status"], "succeeded")
        self.assertEqual(completed["result"]["profile_id"], "demo")

    def test_retrain_v0_job_forwards_explicit_retrain_flag(self) -> None:
        fake = SimpleNamespace(
            to_dict=lambda: {
                "version_id": "generic-yolo11n-seg-v0-r2",
                "retrained": True,
                "previous_active_version": "generic-yolo11n-seg-v0",
            }
        )
        with patch.object(miirag_jobs, "train_configured_baseline", return_value=fake) as training:
            started = self.client.post(
                "/api/miirag/jobs/train-v0",
                json={"retrain": True},
            )
            self.assertEqual(started.status_code, 202)
            self.assertEqual(started.json()["kind"], "retrain-v0")
            completed = self._wait(started.json()["job_id"])

        self.assertEqual(completed["status"], "succeeded")
        self.assertTrue(completed["result"]["retrained"])
        training.assert_called_once_with(version_id=None, retrain=True)

    def test_failure_is_reported_without_crashing_api(self) -> None:
        with patch.object(
            miirag_jobs,
            "prepare_configured_dataset",
            side_effect=ValueError("bad dataset"),
        ):
            started = self.client.post("/api/miirag/jobs/prepare", json={})
            completed = self._wait(started.json()["job_id"])
        self.assertEqual(completed["status"], "failed")
        self.assertIn("bad dataset", completed["error"])

    def test_only_one_long_running_job_can_reserve_the_slot(self) -> None:
        release = threading.Event()

        def blocked():
            release.wait(timeout=2.0)
            return {"ok": True}

        first = miirag_jobs._start("first", "first test job", blocked)
        self.assertIn(first["status"], {"queued", "running"})
        with miirag_jobs._LOCK:
            self.assertEqual(miirag_jobs._ACTIVE_JOB_ID, first["job_id"])
        with self.assertRaisesRegex(ValueError, "already"):
            miirag_jobs._start("second", "second test job", lambda: {"ok": True})
        release.set()

        deadline = time.time() + 2.0
        while time.time() < deadline:
            with miirag_jobs._LOCK:
                job = miirag_jobs._JOBS[first["job_id"]]
                if job["status"] == "succeeded":
                    break
            time.sleep(0.01)
        else:
            self.fail("Direct MIIRAG test job did not finish")


if __name__ == "__main__":
    unittest.main()

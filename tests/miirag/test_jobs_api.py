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

    def test_only_one_long_running_job_can_run_at_a_time(self) -> None:
        release = threading.Event()

        def blocked():
            release.wait(timeout=2.0)
            return {"ok": True}

        with patch.object(miirag_jobs, "prepare_configured_dataset", side_effect=blocked):
            first = self.client.post("/api/miirag/jobs/prepare", json={})
            self.assertEqual(first.status_code, 202)
            first_id = first.json()["job_id"]
            # _start reserves this slot before the worker thread is scheduled,
            # so no timing assumption about thread startup is needed here.
            with miirag_jobs._LOCK:
                self.assertEqual(miirag_jobs._ACTIVE_JOB_ID, first_id)
            second = self.client.post("/api/miirag/jobs/prepare", json={})
            self.assertEqual(second.status_code, 409)
            release.set()
            self._wait(first_id)


if __name__ == "__main__":
    unittest.main()

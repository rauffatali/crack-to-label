"""Characterize the process-local dataset-job restart boundary."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gui.web.backend.api import dataset
from gui.web.backend.session import SessionState


class BackendReconnectJobRecoveryTests(unittest.TestCase):
    def test_job_from_previous_process_has_structured_not_found_error(self):
        process_a = SessionState()
        process_a.create_dataset_job(
            "process-a-job",
            progress=0.2,
            message="Scanning",
            done=False,
            error=None,
            stats=None,
        )
        process_b = SessionState()

        with patch.object(dataset, "get_session", return_value=process_b):
            with self.assertRaises(HTTPException) as raised:
                dataset.validate_dataset_status("process-a-job")

        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.detail["code"], "JOB_NOT_FOUND")
        self.assertNotIn("process-a-job", raised.exception.detail["message"])

    def test_current_process_job_remains_queryable(self):
        session = SessionState()
        session.create_dataset_job(
            "current-job",
            progress=1.0,
            message="Valid",
            done=True,
            error=None,
            stats={"total_images": 1, "annotated_images": 0, "formats": []},
        )
        with patch.object(dataset, "get_session", return_value=session):
            status = dataset.validate_dataset_status("current-job")
        self.assertTrue(status.done)
        self.assertEqual(status.stats.total_images, 1)


if __name__ == "__main__":
    unittest.main()

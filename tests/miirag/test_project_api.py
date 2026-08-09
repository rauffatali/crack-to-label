from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.miirag import project_config
from gui.web.backend.api import miirag_project


class MIIRAGProjectApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.local = Path(self.tempdir.name) / "local.yaml"
        self.old_core_local = project_config.DEFAULT_LOCAL_CONFIG
        self.old_api_local = miirag_project.DEFAULT_LOCAL_CONFIG
        self.old_get_session = miirag_project.get_session
        project_config.DEFAULT_LOCAL_CONFIG = self.local
        miirag_project.DEFAULT_LOCAL_CONFIG = self.local
        miirag_project.get_session = lambda: SimpleNamespace(dataset_path=None)
        app = FastAPI()
        app.include_router(miirag_project.router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        project_config.DEFAULT_LOCAL_CONFIG = self.old_core_local
        miirag_project.DEFAULT_LOCAL_CONFIG = self.old_api_local
        miirag_project.get_session = self.old_get_session
        self.tempdir.cleanup()

    def test_project_config_can_be_read_and_updated(self) -> None:
        initial = self.client.get("/api/miirag/project-config")
        self.assertEqual(initial.status_code, 200)
        self.assertIn("edmcrack600", initial.json()["profiles"])
        self.assertEqual(initial.json()["resolved"]["human_loop"]["threshold"], 50)

        updated = self.client.put(
            "/api/miirag/project-config",
            json={"threshold": 75, "device": "cpu"},
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["resolved"]["human_loop"]["threshold"], 75)
        self.assertTrue(self.local.is_file())

    def test_dashboard_works_before_dataset_is_loaded(self) -> None:
        response = self.client.get("/api/miirag/dashboard")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["dataset_loaded"])
        self.assertIsNone(payload["active_model"])
        self.assertIn("project", payload)
        self.assertEqual(payload["workflow"]["prepared"], False)
        self.assertEqual(payload["workflow"]["configured_path_matches_loaded"], False)
        self.assertTrue(any(item["value"] == "cpu" for item in payload["hardware"]["devices"]))
        families = payload["model_options"]["families"]
        self.assertEqual(families[0]["value"], "yolo-segmentation")
        self.assertIn("yolo11n-seg.pt", families[0]["pretrained"])


if __name__ == "__main__":
    unittest.main()

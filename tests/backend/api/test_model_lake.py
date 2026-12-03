"""Exercise the actual Model Lake router and project admission."""

import unittest
from unittest.mock import patch

from gui.web.backend.api import model_lake
from tests.backend.api import test_trainer_training_submissions as trainer_tests


class ModelLakeAdmission(trainer_tests.ApplicationFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.client.app.include_router(model_lake.router)
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.params = {"project_scope": self.scope}

    def test_inventory_is_project_bound_and_does_not_create_storage(self):
        response = self.client.get("/api/model-lake", headers=self.headers, params=self.params)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["versions"], [])
        self.assertFalse((self.project_storage.root / "model-lake-v1").exists())
        self.assertEqual(self.client.get("/api/model-lake", params=self.params).status_code, 403)

    def test_path_and_client_supplied_identity_are_rejected(self):
        path = "/api/model-lake/versions"
        role = {"run_id": "00000000000040008000000000000001", "role": "best"}
        for injected in ({"checkpoint_path": "/model.pt"}, {"sha256": "a" * 64}, {"role": "checkpoint"}):
            response = self.client.post(path, headers=self.headers, params=self.params, json=role | injected)
            self.assertEqual(response.status_code, 422, response.text)

    def test_stale_project_token_cannot_preview_on_new_project(self):
        version = "a" * 64
        with patch.object(model_lake, "_trainer_scope", return_value="b" * 64):
            response = self.client.post(f"/api/model-lake/versions/{version}/preview",
                                        headers=self.headers, params=self.params,
                                        json={"revision": 0, "trust_acknowledged": True, "device": "cpu"})
        self.assertEqual(response.status_code, 404, response.text)

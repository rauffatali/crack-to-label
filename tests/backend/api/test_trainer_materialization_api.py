from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.trainer import materialization as engine
from core.trainer.output_identity import capture_app_output
from core.trainer import snapshot_spec as logical
from gui.web.backend.api import trainer
from tests.core.trainer.test_materialization import SnapshotFixture


class TrainerMaterializationApiTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        root_patch = patch.dict(os.environ, {"CRACK_TO_LABEL_TRAINING_ROOT": str(self.storage)})
        root_patch.start()
        self.addCleanup(root_patch.stop)
        session_patch = patch.object(trainer, "get_session", return_value=self.session)
        session_patch.start()
        self.addCleanup(session_patch.stop)
        app = FastAPI()
        app.include_router(trainer.router)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def post(self, payload=None):
        return self.client.post("/api/trainer/snapshots", json=payload or {"spec": self.spec.to_dict()})

    def error(self, response, status, code=None):
        self.assertEqual(response.status_code, status, response.text)
        if code:
            self.assertEqual(response.json()["detail"]["code"], code)
        self.assertNotIn(str(self.dataset), response.text)
        self.assertNotIn(str(self.storage), response.text)

    def test_no_dataset(self):
        self.session.dataset_path = None
        self.error(self.post(), 400, "no_dataset")

    def test_strict_nested_types(self):
        for key, value in (("schema_version", True), ("created_at", 123), ("spec_digest", 123)):
            payload = {"spec": self.spec.to_dict()}
            payload["spec"][key] = value
            self.error(self.post(payload), 422)

    def test_no_extra_request_fields(self):
        for key in ("root", "output_path", "inventory_token", "source_dataset", "split", "model"):
            payload = {"spec": self.spec.to_dict(), key: "forbidden"}
            self.error(self.post(payload), 422)

    def test_no_extra_nested_fields(self):
        payload = {"spec": self.spec.to_dict()}
        payload["spec"]["members"][0]["extra"] = "forbidden"
        self.error(self.post(payload), 422)

    def test_naive_timestamp(self):
        payload = {"spec": self.spec.to_dict()}
        payload["spec"]["created_at"] = "2026-10-05T00:00:00"
        self.error(self.post(payload), 422, "invalid_spec")

    def test_unknown_spec_schema(self):
        payload = {"spec": self.spec.to_dict()}
        payload["spec"]["schema_version"] = 2
        self.error(self.post(payload), 422, "unsupported_spec_schema")

    def test_spec_digest_mismatch(self):
        payload = {"spec": self.spec.to_dict()}
        payload["spec"]["spec_digest"] = "0" * 64
        self.error(self.post(payload), 422, "spec_digest_mismatch")

    def test_stale_rehashed_unapproved_evidence(self):
        self.revoke()
        self.error(self.post(), 409, "approval_changed")

    def test_client_rehash_cannot_forge_adoption_or_approval(self):
        self.write_annotation(self.images[0], "0 0.5 0.5 0.5 0.5\n")
        evidence = capture_app_output(self.dataset, self.images[0], self.session.labels).identity
        members = (replace(self.spec.members[0], current_raw_identity=evidence.raw_identity_digest,
                           adopted_identity=evidence.raw_identity_digest, approved_identity=evidence.raw_identity_digest),
                   *self.spec.members[1:])
        digest = logical._semantic_digest(
            schema_version=self.spec.schema_version, raw_identity_schema_version=self.spec.raw_identity_schema_version,
            class_map_digest_value=self.spec.class_map_digest, class_map=self.spec.class_map,
            members=members, summary=self.spec.summary,
        )
        forged = replace(self.spec, spec_id=digest, spec_digest=digest, members=members)
        logical.validate_snapshot_spec(forged)
        self.error(self.post({"spec": forged.to_dict()}), 409, "approval_changed")

    def test_source_changed(self):
        self.write_annotation(self.images[0], "0 0.5 0.5 0.5 0.5\n")
        self.error(self.post(), 409, "source_changed")

    def test_source_missing(self):
        (self.dataset / self.images[0]).unlink()
        self.error(self.post(), 409, "source_member_missing")

    def test_class_map_changed(self):
        self.session.labels.append("pothole")
        self.error(self.post(), 409, "class_map_changed")

    def test_session_changed_during_copy(self):
        original = engine._copy_image
        def copy(*args):
            original(*args)
            self.session.app_state = object()
        with patch.object(engine, "_copy_image", side_effect=copy):
            self.error(self.post(), 409, "dataset_changed")

    def test_post_new_and_reuse(self):
        new = self.post()
        self.assertEqual(new.status_code, 201, new.text)
        existing = self.post()
        self.assertEqual(existing.status_code, 200, existing.text)
        self.assertEqual(new.json()["snapshot_id"], existing.json()["snapshot_id"])
        self.assertFalse(new.json()["reused"])
        self.assertTrue(existing.json()["reused"])
        self.assertTrue(new.json()["materialized"])
        self.assertTrue(new.json()["verified"])
        self.assertNotIn(str(self.storage), new.text)
        self.assertNotIn(str(self.dataset), new.text)

    def test_post_roundtrip_optional_null_metadata(self):
        value = self.spec.to_dict()
        value["app_version"] = None
        self.assertEqual(self.post({"spec": value}).status_code, 201)

    def test_get_invalid_id(self):
        self.error(self.client.get("/api/trainer/snapshots/invalid"), 422, "unsafe_path")

    def test_get_unknown_id(self):
        self.error(self.client.get("/api/trainer/snapshots/" + "0" * 64), 404, "snapshot_not_found")

    def test_get_without_dataset(self):
        snapshot_id = self.post().json()["snapshot_id"]
        with patch.object(trainer, "get_session", side_effect=AssertionError("GET must not consult live session")):
            response = self.client.get("/api/trainer/snapshots/" + snapshot_id)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["verified"])

    def test_get_corrupt_snapshot(self):
        snapshot_id = self.post().json()["snapshot_id"]
        path = self.storage / "snapshots/v1" / snapshot_id / "spec.json"
        path.write_bytes(b"corrupt")
        self.error(self.client.get("/api/trainer/snapshots/" + snapshot_id), 409, "snapshot_corrupt")

    def test_no_listing_or_deletion(self):
        self.assertEqual(self.client.get("/api/trainer/snapshots").status_code, 405)
        self.assertEqual(self.client.delete("/api/trainer/snapshots/" + "0" * 64).status_code, 405)

    def test_api_injects_export_guard(self):
        calls = []
        @contextmanager
        def guard(root):
            calls.append(root)
            yield
        with patch.object(trainer, "dataset_export_lock", guard):
            self.assertEqual(self.post().status_code, 201)
        self.assertEqual(calls, [self.dataset])

    def test_inertness(self):
        original = dict(vars(self.session))
        response = self.post()
        self.assertEqual(response.status_code, 201)
        self.assertEqual(vars(self.session), original)
        self.assertFalse(self.session.can_start_training)
        self.assertEqual(set(response.json()), {"snapshot_id", "snapshot_digest", "spec_digest",
                                              "summary", "materialized", "verified", "reused"})

    def test_error_contract_storage_failure(self):
        with patch.object(engine.os, "rename", side_effect=PermissionError("private host details")):
            self.error(self.post(), 500, "snapshot_write_failed")


if __name__ == "__main__":
    unittest.main()

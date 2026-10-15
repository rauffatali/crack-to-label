from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.trainer import materialization as engine
from core.trainer.output_identity import capture_app_output
from core.trainer import snapshot_spec as logical
from core.storage import ownership
from gui.web.backend.api import trainer
from tests.core.trainer.test_materialization import SnapshotFixture


class TrainerMaterializationApiTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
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

    def test_post_publishes_in_project_application_storage(self):
        from pathlib import Path
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        before = {p.relative_to(self.dataset):p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        with patch.object(Path,"home",side_effect=AssertionError("real home forbidden")):
            response = self.post()
        self.assertEqual(response.status_code,201,response.text)
        expected = self.workspace/"app"/"projects"/"v1"/self.project_storage.scope_id/"trainer"
        snapshot = load_materialized_snapshot(expected,response.json()["snapshot_id"])
        self.assertEqual(snapshot.path,expected/"snapshots"/"v1"/response.json()["snapshot_id"])
        self.assertEqual({p.relative_to(self.dataset):p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()},before)

    def test_legacy_selector_conflict_is_explicit(self):
        old = self.workspace / "legacy"
        with patch.dict(os.environ,{"CRACK_TO_LABEL_TRAINING_ROOT":str(old)}):
            self.error(self.post(),409,"legacy_training_root_conflict")
        self.assertFalse(old.exists())
        self.assertFalse(self.storage.exists())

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
            response = self.client.get("/api/trainer/snapshots/" + snapshot_id,
                                       params={"project_scope": self.project_storage.scope_id})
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

    def storage_bytes(self):
        root = self.workspace / "app"
        return {p.relative_to(root).as_posix():p.read_bytes() if p.is_file() else None
                for p in root.rglob("*")}

    def assert_history_routes(self, snapshot_id, scope, status=200, code=None):
        params = {"project_scope":scope}
        responses = [self.client.get("/api/trainer/snapshots/"+snapshot_id,params=params),
                     self.client.post("/api/trainer/dataset-split-plans",params=params,
                                      json={"snapshot_id":snapshot_id,"split":{"kind":"automatic",
                                            "algorithm_version":1,"seed":123,"validation_percent":20}})]
        for response in responses:
            self.assertEqual(response.status_code,status,response.text)
            if code:
                self.assertEqual(response.json()["detail"]["code"],code)
            self.assertNotIn(str(self.workspace),response.text)
            self.assertNotIn("private failure",response.text)

    def test_public_locator_survives_unload_source_removal_and_project_switch(self):
        from core.trainer.paths import prepare_training_project
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        with patch.object(Path,"home",side_effect=AssertionError("real home forbidden")):
            response = self.post()
            self.assertEqual(response.status_code,201,response.text)
            scope = response.headers["X-Crack-To-Label-Project-Scope"]
            snapshot_id = response.json()["snapshot_id"]
            self.assertRegex(scope,r"^[0-9a-f]{64}$")
            root = self.workspace/"app"/"projects"/"v1"/scope/"trainer"
            self.assertEqual(load_materialized_snapshot(root,snapshot_id).response(),response.json())
            self.assertNotIn(str(self.workspace),str(dict(response.headers))+response.text)
            reused = self.post()
            self.assertEqual(reused.status_code,200)
            self.assertEqual(reused.headers["X-Crack-To-Label-Project-Scope"],scope)
            self.session.dataset_path = None
            shutil.rmtree(self.dataset)
            before = self.storage_bytes()
            with patch.object(trainer,"get_session",side_effect=AssertionError("offline session access")):
                self.assert_history_routes(snapshot_id,scope)
            self.assertFalse(self.dataset.exists())
            self.assertEqual(self.storage_bytes(),before)
            other = self.workspace/"other-project";other.mkdir()
            prepare_training_project(other)
            self.session.dataset_path = other
            before = self.storage_bytes()
            self.assert_history_routes(snapshot_id,scope)
            self.assertEqual(self.storage_bytes(),before)

    def test_locator_header_exposed_with_existing_cors_policy(self):
        import ast
        from fastapi.middleware.cors import CORSMiddleware
        source = Path(trainer.__file__).parents[1]/"main.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        call = next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
                    and isinstance(node.func,ast.Attribute) and node.func.attr=="add_middleware"
                    and node.args and isinstance(node.args[0],ast.Name) and node.args[0].id=="CORSMiddleware")
        policy = {item.arg:ast.literal_eval(item.value) for item in call.keywords}
        app = FastAPI();app.include_router(trainer.router);app.add_middleware(CORSMiddleware,**policy)
        with TestClient(app) as client:
            response = client.post("/api/trainer/snapshots",json={"spec":self.spec.to_dict()},
                                   headers={"Origin":"http://localhost:5173"})
        self.assertEqual(response.status_code,201,response.text)
        self.assertEqual(response.headers["access-control-allow-origin"],"http://localhost:5173")
        self.assertIn("x-crack-to-label-project-scope",
                      response.headers["access-control-expose-headers"].lower().split(","))
        self.assertRegex(response.headers["x-crack-to-label-project-scope"],r"^[0-9a-f]{64}$")

    def test_unreadable_application_and_project_markers_are_unavailable(self):
        response = self.post();snapshot_id=response.json()["snapshot_id"]
        scope=response.headers["X-Crack-To-Label-Project-Scope"]
        before=self.storage_bytes()
        original=ownership.os.open
        for marker in ("application.json","project.json"):
            for error in (PermissionError,OSError):
                def denied(path,*args,**kwargs):
                    if Path(path).name==marker:raise error("private failure")
                    return original(path,*args,**kwargs)
                with self.subTest(marker=marker,error=error),patch.object(ownership.os,"open",denied):
                    self.assert_history_routes(snapshot_id,scope,503,"storage_unavailable")
                self.assertEqual(self.storage_bytes(),before)

    def test_incomplete_and_corrupt_markers_are_not_missing_history(self):
        response=self.post();snapshot_id=response.json()["snapshot_id"]
        scope=response.headers["X-Crack-To-Label-Project-Scope"]
        root=self.workspace/"app"
        for path in (root/"application.json",root/"projects"/"v1"/scope/"project.json",root/".storage.lock"):
            original=path.read_bytes()
            try:
                path.unlink();before=self.storage_bytes()
                self.assert_history_routes(snapshot_id,scope,503,"storage_unavailable")
                self.assertEqual(self.storage_bytes(),before)
            finally:path.write_bytes(original)
        for path in (root/"application.json",root/"projects"/"v1"/scope/"project.json"):
            original=path.read_bytes()
            try:
                path.write_bytes(b"{");before=self.storage_bytes()
                self.assert_history_routes(snapshot_id,scope,422,"unsafe_path")
                self.assertEqual(self.storage_bytes(),before)
            finally:path.write_bytes(original)

    def test_history_absence_scope_validation_and_conflicts_remain_distinct(self):
        response=self.post();snapshot_id=response.json()["snapshot_id"]
        scope=response.headers["X-Crack-To-Label-Project-Scope"]
        before=self.storage_bytes()
        self.assert_history_routes("f"*64,scope,404,"snapshot_not_found")
        self.assert_history_routes(snapshot_id,"f"*64,404,"snapshot_not_found")
        for invalid in ("","../outside","A"*64):
            self.assert_history_routes(snapshot_id,invalid,422,"unsafe_path")
        with patch.dict(os.environ,{"CRACK_TO_LABEL_TRAINING_ROOT":str(self.workspace/"old")}):
            self.assert_history_routes(snapshot_id,scope,409,"legacy_training_root_conflict")
        self.assertEqual(self.storage_bytes(),before)
        with patch.dict(os.environ,{"CRACK_TO_LABEL_APP_ROOT":str(self.workspace/"absent-app")}):
            self.assert_history_routes(snapshot_id,scope,404,"snapshot_not_found")
        self.assertFalse((self.workspace/"absent-app").exists())

    def test_failed_publication_does_not_return_locator_header(self):
        with patch.object(engine.os,"rename",side_effect=PermissionError("private failure")):
            response=self.post()
        self.error(response,500,"snapshot_write_failed")
        self.assertNotIn("X-Crack-To-Label-Project-Scope",response.headers)


if __name__ == "__main__":
    unittest.main()

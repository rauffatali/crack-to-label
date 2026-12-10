"""Explicit bounded bulk approval; no fixture uses the user's dataset."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from core.trainer import output_inventory as inv, readiness as r, training_run as domain
from core.trainer.candidate_index import CandidateIndex
from gui.web.backend.api import trainer
from tests.backend.api import test_trainer_inventory_api as fixtures


class ReviewedApprovalsTests(TestCase):
    def setUp(self):
        self.fixture=fixtures.TrainerInventoryApiTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root=self.fixture.root
        self.session=self.fixture.session
        self.session.is_loaded=lambda: True
        self.service=self.fixture.service
        # The exact original PR schema, with a split including a held-out image.
        self.paths=["train/images/%03d.png"%i for i in range(20)]+["test/images/000.png"]
        for path in self.paths:
            image=self.root/path
            image.parent.mkdir(parents=True,exist_ok=True)
            Image.new("RGB",(16,16)).save(image)
            self.fixture.write_yolo(path)
            record=r.content_record_path(self.root,path)
            record.parent.mkdir(parents=True,exist_ok=True)
            record.write_text(json.dumps({"schema_version":1,"rel_path":path,
                "annotation_digest":"a"*64,"class_map_digest":"b"*64,
                "annotation_count":1,"box_count":1,"polygon_count":0,"class_count":1,
                "class_instance_counts":{"crack":1},"has_unresolved_review":False,
                "invalid_labels":[]}),encoding="utf-8")
        for paths in (self.paths[:-1],self.paths[-1:]):
            manifest=r.approval_manifest_path(self.root,paths[0])
            manifest.write_text(json.dumps({"schema_version":1,"approvals":{
                p:{"annotation_digest":"a"*64,"class_map_digest":"b"*64,
                   "reviewed_at":"2026-01-01T00:00:00Z","reviewer":"","state":r.APPROVED_FOR_TRAINING}
                for p in paths}}),encoding="utf-8")
        self.session.images=self.paths
        self.scope=trainer._dataset_scope(self.root)
        self.index=CandidateIndex()
        self.before=self.index.scan(self.session)
        self.rows=[row for row in self.before.items if row["normalized_rel_path"].startswith("train/")]
        self.app=FastAPI()
        self.app.include_router(trainer.router)
        self.client=self.enterContext(TestClient(self.app))
        self.enterContext(patch.object(trainer,"get_session",return_value=self.session))

    def body(self,rows=None):
        return {"project_scope":self.scope,"dataset_binding":self.before.dataset_binding,
                "members":[{"stable_image_id":row["stable_image_id"],
                            "expected_raw_identity":row["current_raw_identity"],
                            "state":r.APPROVED_FOR_TRAINING}
                           for row in (self.rows if rows is None else rows)]}

    def post(self,body=None):
        return self.client.post("/api/trainer/reviewed-approvals",json=self.body() if body is None else body)

    def test_held_out_readiness_only_checks_test_members_and_explicit_reapproval(self):
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        train_before=manifest.read_bytes()
        test_manifest=r.approval_manifest_path(self.root,self.paths[-1])
        test_before=test_manifest.read_bytes()
        reply=self.client.get("/api/trainer/held-out-candidates",params={"project_scope":self.scope})
        self.assertEqual(reply.status_code,200,reply.text)
        data=reply.json()
        self.assertEqual(data["dataset_binding"],self.before.dataset_binding)
        self.assertEqual(data["total_test_images"],1)
        self.assertEqual(len(data["items"]),1)
        row=data["items"][0]
        self.assertEqual(row["normalized_rel_path"],self.paths[-1])
        self.assertFalse(row["eligible"])
        self.assertEqual(test_manifest.read_bytes(),test_before)
        self.assertEqual(self.client.get("/api/trainer/held-out-candidates",params={"project_scope":"f"*64}).status_code,404)
        wrong=self.post({**self.body([self.rows[0]]),"purpose":"held_out_evaluation"})
        self.assertGreaterEqual(wrong.status_code,400,wrong.text)
        self.assertEqual(manifest.read_bytes(),train_before)
        self.assertGreaterEqual(self.post(self.body([row])).status_code,400)
        reply=self.post({**self.body([row]),"purpose":"held_out_evaluation"})
        self.assertEqual(reply.status_code,200,reply.text)
        self.assertTrue(reply.json()["items"][0]["eligible"])
        self.assertEqual(manifest.read_bytes(),train_before)
        from core.trainer.snapshot_spec import create_selected_snapshot_spec
        spec=create_selected_snapshot_spec(self.session,dataset_binding=data["dataset_binding"],members=[{
            "stable_image_id":row["stable_image_id"],"current_raw_identity":row["current_raw_identity"],
            "approval_state":r.APPROVED_FOR_TRAINING}])
        self.assertEqual(spec.members[0].normalized_rel_path,self.paths[-1])
        from core.trainer.held_out import assert_training_members
        with self.assertRaises(domain.TrainingRunError):
            assert_training_members(spec.members)
        self.assertTrue(self.client.get("/api/trainer/held-out-candidates",params={"project_scope":self.scope}).json()["items"][0]["eligible"])

    def test_sixty_held_out_approvals_in_one_request_preserve_training_bound(self):
        for index in range(1, 60):
            relative = f"test/images/{index:03d}.png"
            image = self.root / relative
            Image.new("RGB", (16, 16), (index, 40, 50)).save(image)
            self.fixture.write_yolo(relative)
            self.paths.append(relative)
        self.session.images = list(self.paths)
        self.before = self.index.scan(self.session)
        self.rows = [row for row in self.before.items if row["normalized_rel_path"].startswith("train/")]
        test_rows = [row for row in self.before.items if row["normalized_rel_path"].startswith("test/")]
        self.assertEqual(len(test_rows), 60)
        response = self.post({**self.body(test_rows), "purpose": "held_out_evaluation"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["items"]), 60)
        self.assertEqual(response.json()["failed"], [])
        self.assertEqual(self.post(self.body(self.rows + test_rows[:1])).status_code, 422)
        self.assertFalse(any(row["eligible"] for row in self.index.scan(self.session).items
                             if row["normalized_rel_path"].startswith("train/")))
        import tempfile
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        from core.trainer.paths import prepare_training_project
        selected = [{key: row[key] for key in ("stable_image_id", "current_raw_identity", "approval_state")}
                    for row in response.json()["items"]]
        body = {"project_scope": self.scope, "dataset_binding": self.before.dataset_binding,
                "members": selected}
        with tempfile.TemporaryDirectory(prefix="ctl-heldout-app-") as app_root, \
                patch.dict("os.environ", {"CRACK_TO_LABEL_APP_ROOT": app_root}):
            frozen = self.client.post("/api/trainer/held-out-snapshots", json=body)
            self.assertEqual(frozen.status_code, 201, frozen.text)
            self.assertEqual(frozen.headers["X-Crack-To-Label-Project-Scope"], self.scope)
            self.assertEqual(frozen.json()["summary"]["member_count"], 60)
            snapshot = load_materialized_snapshot(prepare_training_project(self.root).trainer_root,
                                                   frozen.json()["snapshot_id"])
            self.assertEqual({m.stable_image_id for m in snapshot.manifest.members},
                             {row["stable_image_id"] for row in selected})
            for invalid in ({**body, "project_scope": "f"*64},
                            {**body, "dataset_binding": "f"*64},
                            {**body, "members": [selected[0], selected[0]]}):
                self.assertGreaterEqual(self.client.post("/api/trainer/held-out-snapshots",
                                                         json=invalid).status_code, 400)

    def test_explicit_bulk_approval_persists_and_refresh_enables_selection(self):
        before={p:(self.root/p).read_bytes() for p in self.paths}
        test_manifest=r.approval_manifest_path(self.root,self.paths[-1])
        test_bytes=test_manifest.read_bytes()
        reply=self.post()
        self.assertEqual(reply.status_code,200,reply.text)
        self.assertEqual(len(reply.json()["items"]),20)
        self.assertTrue(all(item["eligible"] for item in reply.json()["items"]))
        self.assertEqual(reply.json()["failed"],[])
        result=self.index.scan(self.session)
        self.assertEqual(result.reused,21)
        self.assertEqual(sum(row["eligible"] for row in result.items),20)
        self.assertEqual({p:(self.root/p).read_bytes() for p in self.paths},before)
        self.assertEqual(test_manifest.read_bytes(),test_bytes)
        # Repeated confirmation is idempotent.
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        saved=manifest.read_bytes()
        self.assertEqual(self.post().status_code,200)
        self.assertEqual(manifest.read_bytes(),saved)

    def test_five_real_http_batches_approve_one_hundred_training_images(self):
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        value=json.loads(manifest.read_text())
        record_template=json.loads(r.content_record_path(self.root,self.paths[0]).read_text())
        approval_template=value["approvals"][self.paths[0]]
        for i in range(20,100):
            path=f"train/images/{i:03d}.png"
            image=self.root/path
            Image.new("RGB",(16,16)).save(image)
            self.fixture.write_yolo(path)
            record=r.content_record_path(self.root,path)
            record.write_text(json.dumps({**record_template,"rel_path":path}),encoding="utf-8")
            value["approvals"][path]=dict(approval_template)
            self.paths.insert(-1,path)
        manifest.write_text(json.dumps(value),encoding="utf-8")
        self.before=self.index.scan(self.session)
        self.rows=[row for row in self.before.items if row["normalized_rel_path"].startswith("train/")]
        self.assertEqual(len(self.rows),100)
        self.assertEqual(sum(row["eligible"] for row in self.before.items),0)
        for i in range(0,100,20):
            reply=self.post(self.body(self.rows[i:i+20]))
            self.assertEqual(reply.status_code,200,reply.text)
            self.assertEqual(len(reply.json()["items"]),20)
            self.assertFalse(reply.json()["failed"])
        result=self.index.scan(self.session)
        self.assertEqual(result.reused,101)
        self.assertEqual(sum(row["eligible"] for row in result.items),100)
        self.assertEqual(len(json.loads(manifest.read_text())["approvals"]),100)
        self.assertFalse(next(row for row in result.items if row["normalized_rel_path"].startswith("test/"))["eligible"])
        from core.trainer.snapshot_spec import create_selected_snapshot_spec
        selected=[{"stable_image_id":row["stable_image_id"],
                   "current_raw_identity":row["current_raw_identity"],
                   "approval_state":row["approval_state"]} for row in result.items if row["eligible"]][:2]
        spec=create_selected_snapshot_spec(self.session,dataset_binding=result.dataset_binding,members=selected)
        self.assertEqual(len(spec.members),2)

    def test_session_change_before_publication_refuses_all_writes(self):
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        before=manifest.read_bytes()
        original=inv.InventoryReadContext.verify_cached_inputs
        session=self.session
        def switch(context,*args,**kwargs):
            original(context,*args,**kwargs)
            session.app_state=object()
        with patch.object(inv.InventoryReadContext,"verify_cached_inputs",switch):
            reply=self.post()
        self.assertEqual(reply.status_code,409,reply.text)
        self.assertEqual(manifest.read_bytes(),before)

    def test_approval_readback_detects_same_size_same_mtime_edit_before_publication(self):
        import os
        row=self.rows[0]
        label=self.fixture.write_yolo(row["normalized_rel_path"])
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        before=manifest.read_bytes()
        signature=label.stat()
        original=inv.InventoryReadContext.verify_cached_inputs
        def change(context,*args,**kwargs):
            label.write_text("0 0.5 0.5 0.35 0.25\n",encoding="utf-8")
            os.utime(label,ns=(signature.st_atime_ns,signature.st_mtime_ns))
            return original(context,*args,**kwargs)
        with patch.object(inv.InventoryReadContext,"verify_cached_inputs",change):
            reply=self.post()
        self.assertEqual(reply.status_code,409,reply.text)
        self.assertEqual(manifest.read_bytes(),before)

    def test_wrong_project_binding_duplicate_or_test_member_rejected_without_writes(self):
        manifest=r.approval_manifest_path(self.root,self.paths[0])
        before=manifest.read_bytes()
        for body in ({**self.body(),"project_scope":"f"*64},
                     {**self.body(),"dataset_binding":"f"*64},
                     self.body([self.rows[0],self.rows[0]]),
                     self.body([self.before.items[0]])):
            reply=self.post(body)
            self.assertGreaterEqual(reply.status_code,400,reply.text)
            self.assertEqual(manifest.read_bytes(),before)

    def test_changed_member_not_approved_other_members_can_succeed(self):
        changed=self.rows[0]
        self.fixture.write_yolo(changed["normalized_rel_path"],"0 0.5 0.5 0.4 0.25\n")
        reply=self.post()
        self.assertEqual(reply.status_code,200,reply.text)
        self.assertEqual(len(reply.json()["items"]),19)
        self.assertEqual(reply.json()["failed"][0]["code"],"identity_conflict")
        self.assertFalse(self.service.status(changed["normalized_rel_path"]).eligible)

    def test_failed_publication_cannot_restore_an_old_approval(self):
        path=self.rows[0]["normalized_rel_path"]
        record=r.content_record_path(self.root,path)
        old=self.rows[0]["current_raw_identity"]
        manifest=r.approval_manifest_path(self.root,path)
        manifest.write_text(json.dumps({"schema_version":2,"approvals":{
            path:{"schema_version":2,"state":r.APPROVED_FOR_TRAINING,
                  "approved_identity_digest":old,"approved_at":"2026-01-01T00:00:00Z"}}}),encoding="utf-8")
        original=r._write_json_atomic
        def fail_content(target,payload,root):
            if target==record:
                raise r.LifecycleError("metadata_write_failed","fixture interruption")
            return original(target,payload,root)
        with patch.object(r,"_write_json_atomic",side_effect=fail_content):
            reply=self.post(self.body([self.rows[0]]))
        self.assertGreaterEqual(reply.status_code,400,reply.text)
        self.assertFalse(self.service.status(path).eligible)
        self.assertNotIn(path,json.loads(manifest.read_text())["approvals"])

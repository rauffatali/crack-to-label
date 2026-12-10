"""Partition invariants; every fixture is disposable."""
import unittest
from copy import deepcopy
from unittest.mock import patch
from tests.core.trainer.test_materialization import SnapshotFixture
from core.trainer import partition_planning as planning
from core.trainer import partition_store as store


def record(i, *, group=None, digest=None, annotation=None, path=None, features=None):
    return {"id":f"{i:064x}","path":path or f"images/{i:03}.png",
            "image_sha256":digest or f"{i+1000:064x}",
            "annotation_sha256":annotation or "a"*64,
            "features":features or {"images":1,"class_images:crack":1,"components:crack":i%3},
            "group_keys":[] if group is None else [group]}


class AssignmentTests(unittest.TestCase):
    def config(self, **kw):
        return {**planning.DEFAULT_SETTINGS,**kw}

    def test_seeded_group_balancing_is_order_independent(self):
        rows=[record(i,group=f"session-{i//3}") for i in range(1,31)]
        a=planning.assign(rows,self.config())
        b=planning.assign(list(reversed(rows)),self.config())
        self.assertEqual(a,b)
        self.assertEqual(sum(a["counts"].values()),30)
        for group in a["groups"]:
            self.assertEqual({a["assignments"][m] for m in group["members"]},{group["role"]})
        self.assertTrue(all(a["counts"][role]>0 for role in planning.ROLES))

    def test_exact_family_and_conflicts_are_atomic(self):
        rows=[record(i) for i in range(1,21)]
        rows[1]["image_sha256"]=rows[0]["image_sha256"]
        rows[3]["image_sha256"]=rows[2]["image_sha256"]
        rows[3]["annotation_sha256"]="b"*64
        result=planning.assign(rows,self.config())
        a=result["assignments"]
        self.assertEqual(a[rows[0]["id"]],a[rows[1]["id"]])
        self.assertEqual(a[rows[2]["id"]],"excluded")
        self.assertEqual(a[rows[3]["id"]],"excluded")
        self.assertEqual(result["counts"]["excluded"],2)

    def test_existing_folder_policy_and_group_conflict(self):
        rows=[record(i,path=f"{role}/images/{i}.png") for i,role in enumerate(
            ["train"]*8+["val"]*2+["test"]*2,1)]
        plan=planning.assign(rows,self.config(policy="existing"))
        self.assertEqual(plan["counts"],{"train":8,"validation":2,"test":2,"excluded":0})
        rows[0]["group_keys"]=["same"];rows[-1]["group_keys"]=["same"]
        with self.assertRaises(planning.PartitionError):
            planning.assign(rows,self.config(policy="existing"))

    def test_manual_group_edits_cannot_break_exact_duplicates(self):
        rows=[record(i) for i in range(1,20)]
        rows[1]["image_sha256"]=rows[0]["image_sha256"]
        with self.assertRaises(planning.PartitionError):
            planning.assign(rows,self.config(),manual_roles={rows[0]["id"]:"train",rows[1]["id"]:"test"})

    def test_partial_existing_split_preserves_test_members(self):
        rows=[record(i,path=f"{'train' if i<=18 else 'test'}/images/{i}.png") for i in range(1,21)]
        plan=planning.assign(rows,self.config(policy="existing"))
        self.assertEqual(plan["counts"]["test"],2)
        self.assertGreater(plan["counts"]["validation"],0)
        self.assertEqual(plan["assignments"][rows[-1]["id"]],"test")


class PartitionStorageTests(SnapshotFixture,unittest.TestCase):
    def test_freeze_reuse_and_training_reservation_without_source_mutation(self):
        self.use_project_storage()
        parent=self.materialize(self.make_spec(self.images))
        features=store.extract_records(parent,planning.DEFAULT_SETTINGS)
        proposal=planning.assign(features,planning.DEFAULT_SETTINGS)
        before={p:(self.dataset/p).read_bytes() for p in self.images}
        frozen=store.freeze(self.project_storage,parent.manifest.snapshot_id,features,proposal,
                            planning.DEFAULT_SETTINGS,review_confirmed=True)
        again=store.freeze(self.project_storage,parent.manifest.snapshot_id,features,proposal,
                            planning.DEFAULT_SETTINGS,review_confirmed=True)
        self.assertEqual(frozen,again)
        self.assertEqual(store.list_plans(self.project_storage),[frozen])
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        train=load_materialized_snapshot(self.storage,frozen["training_snapshot_id"])
        test=load_materialized_snapshot(self.storage,frozen["test_snapshot_id"])
        self.assertEqual(len(train.spec.members),2)
        self.assertEqual(len(test.spec.members),1)
        self.assertEqual({p:(self.dataset/p).read_bytes() for p in self.images},before)
        store.assert_training_allowed(self.project_storage,train,proposal["assignments"])
        with self.assertRaises(planning.PartitionError):
            store.assert_training_allowed(self.project_storage,parent,{m.stable_image_id:"train" for m in parent.spec.members})
        self.assertIn(test.spec.members[0].stable_image_id,store.reserved_ids(self.project_storage))

    def test_native_polygons_and_unlinked_geometry_features(self):
        self.use_project_storage()
        relative=self.images[0]
        self.write_annotation(relative,"0 0.3 0.3 0.1 0.1\n0 0.7 0.7 0.1 0.1\n")
        polygon_path=self.annotation_path(relative).parent.parent.parent/"mask"/"yolo"/"a.txt"
        polygon_path.parent.mkdir(parents=True,exist_ok=True)
        polygon_path.write_text("0 0.25 0.25 0.375 0.25 0.375 0.375 0.25 0.375\n0 0.625 0.625 0.75 0.625 0.75 0.75 0.625 0.75\n",encoding="utf-8")
        self.approve(relative)
        parent=self.materialize(self.make_spec(self.images))
        rows=store.extract_records(parent,planning.DEFAULT_SETTINGS)
        row=next(row for row in rows if row["path"]==relative)
        self.assertEqual(row["features"]["components:crack"],2)
        self.assertEqual(row["features"]["foreground_pixels:crack"],18)
        self.assertEqual(row["features"]["class_images:crack"],1)
        self.assertEqual(row["features"]["unlinked_boxes:crack"],2)
        self.assertEqual(row["features"]["unlinked_polygons:crack"],2)

    def test_api_round_trip_reuse_and_explicit_review(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from gui.web.backend.api import trainer
        from gui.web.backend.services.training_submissions import TrainingSubmissions
        self.use_project_storage()
        parent=self.materialize(self.make_spec(self.images))
        scope=self.project_storage.scope_id
        jobs=TrainingSubmissions()
        self.addCleanup(jobs.close)
        app=FastAPI()
        app.include_router(trainer.router)
        app.state.training_submissions=jobs
        self.enterContext(patch.object(trainer,"get_session",return_value=self.session))
        self.session.is_loaded=lambda: True
        client=self.enterContext(TestClient(app,base_url="http://127.0.0.1:7878",client=("127.0.0.1",45000)))
        params={"project_scope":scope}
        headers={"X-Trainer-Control":jobs.token(scope)}
        base="/api/trainer/partitions"
        self.assertEqual(client.get(base,params=params).status_code,403)
        self.assertEqual(client.get(base,params=params,headers=headers).json()["items"],[])
        body={"snapshot_id":parent.manifest.snapshot_id,"settings":planning.DEFAULT_SETTINGS}
        response=client.post(base+"/analyze",params=params,headers=headers,json=body)
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        second=client.post(base+"/analyze",params=params,headers=headers,json=body)
        self.assertEqual(second.status_code,200,second.text)
        self.assertTrue(second.json()["reused_features"])
        self.assertEqual(second.json()["analysis_id"],result["analysis_id"])
        member=result["members"][0]["id"]
        preview=client.get(base+"/analysis/"+result["analysis_id"]+"/preview/"+member,params=params,headers=headers)
        self.assertEqual(preview.status_code,200,preview.text[:100])
        self.assertEqual(preview.headers["content-type"],"image/jpeg")
        self.assertEqual(client.post(base+"/freeze",params=params,headers=headers,json={"analysis_id":result["analysis_id"],"review_confirmed":False}).status_code,422)
        response=client.post(base+"/freeze",params=params,headers=headers,json={"analysis_id":result["analysis_id"],"review_confirmed":True})
        self.assertEqual(response.status_code,201,response.text)
        plan=response.json()
        self.assertEqual(plan["counts"],{"train":1,"validation":1,"test":1,"excluded":0})
        listing=client.get(base,params=params,headers=headers).json()
        self.assertEqual(listing["items"],[plan])
        self.assertEqual(listing["roles"][plan["test_member_ids"][0]],"test")
        export=client.get(base+"/"+plan["partition_id"],params=params,headers=headers)
        self.assertEqual(export.status_code,200,export.text)
        self.assertEqual(export.json()["partition_id"],plan["partition_id"])
        foreign="f"*64
        self.assertEqual(client.get(base,params={"project_scope":foreign},headers={"X-Trainer-Control":jobs.token(foreign)}).status_code,404)

    def test_frozen_hash_rejects_renamed_test_copy_and_manifest_corruption(self):
        from types import SimpleNamespace
        self.use_project_storage()
        parent=self.materialize(self.make_spec(self.images))
        rows=store.extract_records(parent,planning.DEFAULT_SETTINGS)
        proposal=planning.assign(rows,planning.DEFAULT_SETTINGS)
        plan=store.freeze(self.project_storage,parent.manifest.snapshot_id,rows,proposal,planning.DEFAULT_SETTINGS,review_confirmed=True)
        test_id=next(i for i,role in proposal["assignments"].items() if role=="test")
        member=next(m for m in parent.manifest.members if m.stable_image_id==test_id)
        alias="f"*64
        snapshot=SimpleNamespace(manifest=SimpleNamespace(members=[SimpleNamespace(stable_image_id=alias,image_path=member.image_path)],files=parent.manifest.files))
        with self.assertRaises(planning.PartitionError) as caught:
            store.assert_training_allowed(self.project_storage,snapshot,{alias:"train"})
        self.assertEqual(caught.exception.code,"partition_membership_conflict")
        path=store._base(self.project_storage)/(plan["partition_id"]+".json")
        path.write_text("{}",encoding="utf-8")
        with self.assertRaises(planning.PartitionError):
            store.assert_training_allowed(self.project_storage,parent,proposal["assignments"])


class AnalysisTests(unittest.TestCase):
    def test_similarity_reports_only_cross_split_nonidentical_candidates(self):
        import numpy as np
        rows=[record(i) for i in range(1,5)]
        features={row["id"]:(np.full((36,64),i,dtype=np.uint8),0,0) for i,row in enumerate(rows)}
        assignments={row["id"]:role for row,role in zip(rows,["train","train","validation","test"])}
        result=store.screen_similarity(rows,features,planning.DEFAULT_SETTINGS,assignments)
        self.assertEqual(result["review_count"],5)
        self.assertEqual(result["high_count"],5)
        self.assertTrue(result["complete_within_threshold"])
        self.assertTrue(all(assignments[a]!=assignments[b] for a,b in (pair["members"] for pair in result["pairs"])))

    def test_reviewed_merges_are_transitive_and_role_constraints_apply(self):
        rows=[record(i) for i in range(1,15)]
        ids=[row["id"] for row in rows]
        result=planning.assign(rows,planning.DEFAULT_SETTINGS,merges=[[ids[0],ids[1]],[ids[1],ids[2]]])
        self.assertEqual(len({result["assignments"][i] for i in ids[:3]}),1)
        with self.assertRaises(planning.PartitionError):
            planning.assign(rows,planning.DEFAULT_SETTINGS,merges=[[ids[0],ids[1]]],manual_roles={ids[0]:"train",ids[1]:"test"})

from tests.backend.api.test_trainer_training_submissions import ApplicationFixture


class PartitionAdmissionTests(ApplicationFixture,unittest.TestCase):
    def test_real_submission_refuses_frozen_test_before_provider_preparation(self):
        import hashlib
        from models.ultralytics.train import checkpoint_catalog
        from gui.web.backend.services import training_submissions
        from core.trainer.training_run_store import TrainingRunStore
        payload=b"opaque pinned checkpoint fixture"
        catalog={"yolov8n.pt":checkpoint_catalog.CheckpointAsset(1,len(payload),hashlib.sha256(payload).hexdigest())}
        self.enterContext(patch.object(checkpoint_catalog,"CHECKPOINTS",catalog))
        self.enterContext(patch.object(training_submissions,"CHECKPOINTS",catalog))
        self.enterContext(patch.object(training_submissions,"capabilities",return_value={"profiles":{"trusted-local-v1":["cpu"]}}))
        self.weights.joinpath(self.reference.removeprefix("managed:")).write_bytes(payload)
        body=self.proposal(self.images)
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        parent=load_materialized_snapshot(self.storage,body["snapshot_id"])
        rows=store.extract_records(parent,planning.DEFAULT_SETTINGS)
        manual={row["id"]:("test" if row["path"].endswith("empty.png") else "train" if row["path"].endswith("a.png") else "validation") for row in rows}
        review={"manual_roles":manual,"manual_groups":{},"merges":[],"dismissed":[]}
        proposal=planning.assign(rows,planning.DEFAULT_SETTINGS,manual_roles=manual)
        plan=store.freeze(self.project_storage,parent.manifest.snapshot_id,rows,proposal,planning.DEFAULT_SETTINGS,
                          review_confirmed=True,review=review)
        headers={"X-Trainer-Control":self.jobs.token(self.scope)}
        with patch.object(training_submissions.dataset_preparation,"prepare_detection_dataset") as prepare, patch.object(training_submissions.TrainingRunSupervisor,"start") as launch:
            reply=self.client.post("/api/trainer/submissions",json=body,headers=headers)
            self.assertEqual(reply.status_code,202,reply.text)
            self.wait_for_job()
            receipt=self.client.get("/api/trainer/submissions/"+body["submission_id"],params={"project_scope":self.scope},headers=headers)
            self.assertEqual(receipt.status_code,200,receipt.text)
            self.assertEqual(receipt.json()["status"],"failed",receipt.text)
            self.assertEqual(receipt.json()["error"],"partition_membership_conflict",receipt.text)
            prepare.assert_not_called()
            launch.assert_not_called()
        from gui.web.backend.schemas import TrainerStartRequest
        from types import SimpleNamespace
        body["snapshot_id"]=plan["training_snapshot_id"]
        body["split"]["train_member_ids"]=[i for i,role in manual.items() if role=="train"]
        body["split"]["validation_member_ids"]=[i for i,role in manual.items() if role=="validation"]
        with patch.object(training_submissions.dataset_preparation,"prepare_detection_dataset",return_value=SimpleNamespace(publication_id="f"*64)) as prepare:
            admitted,_=training_submissions._plan_and_request(self.project_storage,TrainerStartRequest.model_validate(body),mode="resume")
            prepare.assert_called_once()
            store.assert_plan_allowed(self.project_storage,admitted)

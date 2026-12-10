"""Failed preparation recovery never launches training or rewrites history."""
import unittest
from unittest.mock import patch
from threading import Event
from core.trainer import training_submission_store as receipts
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.schemas import TrainerStartRequest
from gui.web.backend.services import training_submissions as service
from tests.backend.api.test_trainer_training_submissions import ApplicationFixture


class PreparationRecoveryTests(ApplicationFixture, unittest.TestCase):
    def test_preparation_activity_is_persisted_and_does_not_grant_readiness(self):
        body = self.proposal(self.images)
        body.update(prepare_only=True)
        intent = TrainerStartRequest.model_validate(body).model_dump(mode="json")
        store = TrainingRunStore.initialize(project=self.project_storage)
        accepted, _, _ = receipts.accept(store, kind="training", intent=intent)
        preparing = receipts.transition(store, body["submission_id"], accepted["revision"], "preparing")
        rid = body["submission_id"]
        receipts.record_activity(store, rid, mode="prepare", stage="checkpoint", begin=True)
        receipts.record_activity(store, rid, mode="prepare", stage="convert", completed=1, total=2)
        owner = service.TrainingSubmissions()
        self.addCleanup(owner.close)
        observed = owner.get(self.project_storage, rid)
        self.assertEqual(observed["status"], "preparation_unverified")
        self.assertEqual(observed["revision"], preparing["revision"])
        self.assertEqual(observed["preparation_activity"]["stage"], "convert")
        self.assertEqual(observed["preparation_activity"]["completed"], 1)
        self.assertIsNone(observed["preparation"])
        from core.trainer.training_run import TrainingRunError
        with self.assertRaises(TrainingRunError):
            receipts.record_activity(store, rid, mode="prepare", stage="convert", completed=3, total=2)
        with self.assertRaises(TrainingRunError):
            receipts.record_activity(store, rid, mode="prepare", stage="convert", completed=0, total=2)
        receipts.record_activity(store, rid, mode="prepare", stage="checkpoint", begin=True)
        self.assertEqual(owner.get(self.project_storage, rid)["preparation_activity"]["stage"], "checkpoint")
        receipts.record_preparation(store, rid, "b"*64, 6, 6, ready=True)
        receipts.record_activity(store, rid, mode="prepare", stage="ready")
        self.assertEqual(owner.get(self.project_storage, rid)["status"], "preparation_ready")
        receipts.record_activity(store, rid, mode="launch", stage="checkpoint", begin=True)
        recorded = owner.get(self.project_storage, rid)
        self.assertEqual(recorded["preparation_activity"]["mode"], "launch")
        self.assertEqual(recorded["preparation"]["phase"], "ready")
        self.assertIsNone(recorded["run_id"])

    def test_failed_preparation_retry_is_linked_and_idempotent_after_reopening(self):
        body = self.proposal(self.images, research=True)
        body.update(prepare_only=True, experiment_name="Recovered experiment",
                    experiment_description="Keep configuration", training_seed=42)
        intent = TrainerStartRequest.model_validate(body).model_dump(mode="json")
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        params = {"project_scope": self.scope}
        base = "/api/trainer/submissions"
        old = base + "/" + body["submission_id"]
        with patch.object(service,"_plan_and_request",side_effect=service.SubmissionError("unsupported_preparation_geometry")):
            reply = self.client.post(base,json=body,headers=headers)
            self.assertEqual(reply.status_code,202,reply.text)
            self.wait_for_job()
        original = self.client.get(old,params=params,headers=headers).json()
        self.assertEqual(original["status"],"failed")
        self.assertIsNone(original["run_id"])
        self.assertEqual(self.client.get(old+"/configuration",params=params).status_code,403)
        self.assertEqual(self.client.get(old+"/configuration",params=params,headers=headers).json()["intent"],intent)
        owner = service.TrainingSubmissions()
        self.addCleanup(owner.close)
        client = self.client_for(owner)
        headers = {"X-Trainer-Control": owner.token(self.scope)}
        action = {"project_scope":self.scope,"expected_revision":original["revision"]}
        url = old+"/retry-preparation"
        self.assertEqual(client.post(url,json=action).status_code,403)
        self.assertEqual(client.post(url,json={**action,"expected_revision":1},headers=headers).status_code,409)
        self.assertEqual(client.post(old+"/resume-preparation",json=action,headers=headers).status_code,409)
        entered,release=Event(),Event()
        def verify(project,request,*,preparation,recorded_publication,mode,stage_progress=None):
            self.assertNotEqual(request.submission_id,body["submission_id"])
            self.assertEqual(request.model_dump(mode="json"),{**intent,"submission_id":request.submission_id})
            self.assertEqual(mode,"resume")
            self.assertIsNone(recorded_publication)
            entered.set()
            if not release.wait(15):raise AssertionError("test release timeout")
            preparation("b"*64,6,6,ready=True)
            return None,None
        with patch.object(service,"_plan_and_request",side_effect=verify) as prepare, patch.object(service,"create_provider_training_run") as launch:
            try:
                reply=client.post(url,json=action,headers=headers)
                self.assertEqual(reply.status_code,202,reply.text)
                child=reply.json()
                child_id=child["submission_id"]
                self.assertEqual(child["preparation_retry_of"],body["submission_id"])
                self.assertTrue(entered.wait(10))
                again=client.post(url,json=action,headers=headers)
                self.assertEqual(again.status_code,202,again.text)
                self.assertEqual(again.json()["submission_id"],child_id)
            finally:release.set()
            self.wait_for_job(owner)
            prepare.assert_called_once()
            launch.assert_not_called()
        store=TrainingRunStore.open(project=self.project_storage)
        self.assertEqual(store.list_runs(),())
        current=client.get(old,params=params,headers=headers).json()
        self.assertEqual(current,original)
        child_url=base+"/"+child_id
        ready=client.get(child_url,params=params,headers=headers).json()
        self.assertEqual(ready["status"],"preparation_ready",ready)
        self.assertEqual(ready["preparation_retry_of"],body["submission_id"])
        self.assertEqual(ready["preparation"]["completed"],6)
        self.assertEqual(client.get(child_url+"/configuration",params=params,headers=headers).json()["intent"],{**intent,"submission_id":child_id})
        self.assertEqual(client.post(child_url+"/retry-preparation",json={"project_scope":self.scope,"expected_revision":ready["revision"]},headers=headers).status_code,409)
        newest=service.TrainingSubmissions()
        self.addCleanup(newest.close)
        reopened=self.client_for(newest)
        reply=reopened.post(url,json=action,headers={"X-Trainer-Control":newest.token(self.scope)})
        self.assertEqual(reply.status_code,202,reply.text)
        self.assertEqual(reply.json(),ready)
        self.assertEqual(len(receipts.list_recent(store)[0]),2)

    def test_real_preparation_after_geometry_failure_preserves_snapshot_and_source_receipt(self):
        import hashlib
        from models.ultralytics.train import checkpoint_catalog, dataset_preparation
        from core.trainer import provider_dataset_publication as publications
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        payload=b"opaque pinned test checkpoint"
        catalog={"yolov8n.pt":checkpoint_catalog.CheckpointAsset(1,len(payload),hashlib.sha256(payload).hexdigest())}
        self.enterContext(patch.object(checkpoint_catalog,"CHECKPOINTS",catalog))
        self.enterContext(patch.object(service,"CHECKPOINTS",catalog))
        self.enterContext(patch.object(service,"capabilities",return_value={"profiles":{"trusted-local-v1":["cpu"]}}))
        self.weights.joinpath(self.reference.removeprefix("managed:")).write_bytes(payload)
        body=self.proposal(self.images)
        body.update(prepare_only=True,experiment_name="Geometry recovery")
        sealed=load_materialized_snapshot(self.storage,body["snapshot_id"])
        before={item.relative_path:item.sha256 for item in sealed.manifest.files}
        headers={"X-Trainer-Control":self.jobs.token(self.scope)}
        params={"project_scope":self.scope}
        base="/api/trainer/submissions"
        old=base+"/"+body["submission_id"]
        with patch.object(dataset_preparation,"serialize_labels",side_effect=publications.PublicationError("unsupported_preparation_geometry")):
            reply=self.client.post(base,json=body,headers=headers)
            self.assertEqual(reply.status_code,202,reply.text)
            self.wait_for_job()
        failed=self.client.get(old,params=params,headers=headers).json()
        self.assertEqual(failed["error"],"unsupported_preparation_geometry")
        self.assertEqual(failed["preparation_activity"]["stage"],"convert")
        self.assertEqual(failed["preparation_activity"]["completed"],0)
        action={"project_scope":self.scope,"expected_revision":failed["revision"]}
        with patch.object(service,"create_provider_training_run",wraps=service.create_provider_training_run) as associate, patch.object(service.TrainingRunSupervisor,"start",side_effect=AssertionError("launch boundary")) as launch:
            reply=self.client.post(old+"/retry-preparation",json=action,headers=headers)
            self.assertEqual(reply.status_code,202,reply.text)
            child_id=reply.json()["submission_id"]
            self.wait_for_job()
            ready=self.client.get(base+"/"+child_id,params=params,headers=headers).json()
            self.assertEqual(ready["status"],"preparation_ready",ready)
            self.assertEqual(ready["preparation_retry_of"],body["submission_id"])
            self.assertEqual(ready["preparation"]["total"],ready["preparation"]["completed"])
            self.assertEqual(ready["preparation_activity"]["stage"],"ready")
            associate.assert_not_called();launch.assert_not_called()
            destination=self.project_storage.provider_dataset_destination()
            dataset=publications.read_publication(destination,ready["preparation"]["publication_id"],include_assets=True)
            self.assertTrue(dataset.assets)
            self.assertEqual({name:hashlib.sha256((sealed.path/name).read_bytes()).hexdigest() for name in before},before)
            self.assertEqual(self.client.get(old,params=params,headers=headers).json(),failed)
            self.assertEqual(self.client.post(base+"/"+child_id+"/launch-prepared",json={"project_scope":self.scope,"expected_revision":ready["revision"]},headers=headers).status_code,202)
            self.wait_for_job()
            associate.assert_called_once();launch.assert_called_once()
        store=TrainingRunStore.open(project=self.project_storage)
        child,run=receipts.get(store,child_id)
        self.assertIsNotNone(run)
        self.assertEqual(child["phase"],"associated")
        self.assertEqual(child["preparation_retry_of"],body["submission_id"])
        self.assertEqual(len(store.list_runs()),1)
        self.assertEqual(self.client.get(old,params=params,headers=headers).json(),failed)

    def test_linked_attempts_reject_changed_intent_and_corrupt_lineage(self):
        import hashlib
        import uuid
        from core.trainer import training_run as domain
        body=self.proposal(self.images,research=True)
        body["prepare_only"]=True
        intent=TrainerStartRequest.model_validate(body).model_dump(mode="json")
        store=TrainingRunStore.initialize(project=self.project_storage)
        accepted,_,_=receipts.accept(store,kind="training",intent=intent)
        source=receipts.transition(store,intent["submission_id"],accepted["revision"],"failed",error="unsupported_preparation_geometry")
        child_intent={**intent,"submission_id":uuid.uuid4().hex}
        with self.assertRaises(domain.TrainingRunError):
            receipts.accept(store,kind="training",intent={**child_intent,"training_seed":intent["training_seed"]+1},
                preparation_retry_of=source["submission_id"],preparation_retry_revision=source["revision"])
        child,_,created=receipts.accept(store,kind="training",intent=child_intent,
                preparation_retry_of=source["submission_id"],preparation_retry_revision=source["revision"])
        self.assertTrue(created)
        with self.assertRaises(domain.TrainingRunError):
            receipts.accept(store,kind="training",intent={**child_intent,"submission_id":uuid.uuid4().hex},
                preparation_retry_of=source["submission_id"],preparation_retry_revision=source["revision"])
        terminal=receipts.transition(store,child["submission_id"],child["revision"],"failed",error="test_failure")
        third,_,_=receipts.accept(store,kind="training",intent={**child_intent,"submission_id":uuid.uuid4().hex},
                preparation_retry_of=child["submission_id"],preparation_retry_revision=terminal["revision"])
        self.assertEqual(receipts.get(store,third["submission_id"])[0],third)
        self.assertEqual(receipts.preparation_successor(store,source["submission_id"])[0],terminal)
        # Recompute the record hash to verify that lineage checking is more
        # than a checksum check. This database is the disposable fixture only.
        altered={**terminal,"intent":{**child_intent,"training_seed":99}}
        altered["intent_sha256"]=receipts._digest({"kind":"training","intent":altered["intent"]})
        encoded=domain._canonical(altered)
        with store._session(write=True) as connection:
            connection.execute("UPDATE submissions SET record=?,record_sha256=? WHERE submission_id=?",
                (encoded,hashlib.sha256(encoded).hexdigest(),terminal["submission_id"]))
            connection.commit()
        with self.assertRaises(domain.TrainingRunError):
            receipts.get(store,third["submission_id"])

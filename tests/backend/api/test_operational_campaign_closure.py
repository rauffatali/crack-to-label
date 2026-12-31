"""Campaign closure through the real HTTP routes, receipt store and registry.

Native execution and checkpoint capture are substituted. Declaration, receipts,
run transitions, evidence replay, admission and registry decisions are real.
"""
from contextlib import contextmanager
import hashlib
import threading
import unittest
from unittest.mock import Mock, patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.trainer import operational_campaign as campaign, training_run as domain
from core.trainer import training_submission_store as receipts
from core.trainer.evaluation import DEFAULT_SETTINGS
from core.trainer.model_lake import REGISTRY, ModelLake, ModelLakeError
from core.trainer.training_capacity import SMOKE_RECIPE
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.api import model_lake, trainer
from gui.web.backend.local_security import install_local_security
from gui.web.backend.services import training_submissions
from models.ultralytics.train import dataset_preparation, execution_adapter as adapter
from tests.core.trainer.test_training_run import CONTROLLER, IDENTITY, NONCE, WORKER
from tests.models.ultralytics.train import test_tensor_initialization as tensors

MISMATCH = (409, "campaign_population_mismatch", False)
ACCEPTED = (202, None, True)


class OperationalCampaignClosure(unittest.TestCase):
    def setUp(self):
        self.base = tensors.TensorBinding("test_exact_binding_and_rejection")
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.project, self.lake = self.base.project_storage, self.base.lake
        self.scope = self.project.scope_id
        self.partition, self.preparation, self.store, criteria, self.settings = self.base._operational_preparation()
        self.enterContext(patch.object(trainer, "get_session", return_value=self.base.session))
        self.enterContext(patch.object(model_lake, "get_session", return_value=self.base.session))
        self.reopen()
        self.record = self.lake.begin_operational_campaign(
            intake_id=self.base.row["id"], partition_id=self.partition["partition_id"],
            preparation_id=self.preparation["submission_id"], criteria=criteria, settings=self.settings,
            reviewed=True, independence_attested=True, reason="Reviewed independent target", revision=2)

    def reopen(self):
        """Fresh owner, client and registry reader, as after an application restart."""
        self.jobs = training_submissions.TrainingSubmissions()
        self.addCleanup(self.jobs.close)
        self.schedule = self.enterContext(patch.object(self.jobs, "_schedule"))
        app = FastAPI()
        app.include_router(trainer.router)
        app.include_router(model_lake.router)
        install_local_security(app)
        app.state.training_submissions = self.jobs
        self.client = self.enterContext(TestClient(app, base_url="http://127.0.0.1:7878",
                                                   client=("127.0.0.1", 45000)))
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.lake = ModelLake(self.project)

    # Requests ---------------------------------------------------------------

    def submit(self, body):
        response = self.client.post("/api/trainer/evaluations", json=body, headers=self.headers)
        stored = receipts.get(self.store, body["submission_id"])[0] is not None
        return *self.code(response), stored

    def exploratory(self, **changes):
        return {"project_scope": self.scope, "submission_id": uuid.uuid4().hex,
                "source_run_id": uuid.uuid4().hex, "checkpoint_role": "best", "model_version_id": None,
                "dataset": "training_validation", "snapshot_id": None, "profile": "trusted-local-v1",
                "device": "cpu", "settings": dict(DEFAULT_SETTINGS), **changes}

    def original_request(self, **changes):
        return {"project_scope": self.scope, "submission_id": uuid.uuid4().hex, "preparation": self.preparation,
                "dataset": "independent_test", "snapshot_id": self.partition["test_snapshot_id"],
                "profile": "trusted-local-v1", "device": "cpu", "settings": self.settings, **changes}

    def candidate_request(self, **changes):
        return {**self.exploratory(), "source_run_id": self.child["source"]["run_id"],
                "checkpoint_role": self.child["source"]["role"], "model_version_id": self.child["id"],
                "dataset": "independent_test", "snapshot_id": self.partition["test_snapshot_id"],
                "settings": self.settings, **changes}

    def decide(self, path, **body):
        return self.client.post("/api/model-lake" + path, params={"project_scope": self.scope},
                                json=body, headers=self.headers)

    def close(self, *, revision=None, campaign_id=None, reason="The reserved comparison cannot succeed"):
        return self.decide("/operational/close", campaign_id=campaign_id or self.record["id"], reason=reason,
                           revision=self.lake.snapshot()["revision"] if revision is None else revision)

    @staticmethod
    def code(response):
        detail = response.json().get("detail")
        return response.status_code, detail.get("code") if isinstance(detail, dict) else detail

    def phase(self):
        response = self.client.get("/api/model-lake/operational/preconditions",
                                   params={"project_scope": self.scope}, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    # Real run transitions ---------------------------------------------------

    def associate(self, submission_id, plan, request):
        record, _ = receipts.get(self.store, submission_id)
        if record["phase"] == "accepted":
            receipts.transition(self.store, submission_id, record["revision"], "preparing")
        wire = request.to_dict()
        return self.store._create(plan, request_sha256=request.sha256, evaluation=wire.get("evaluation"),
            submission_id=submission_id, publication_id=wire["publication_id"], execution_request=request)

    def finish(self, run, state="SUCCEEDED", output=None):
        credentials = dict(nonce=NONCE, controller_id=CONTROLLER, worker_identity=WORKER)
        store = self.store
        run = store._claim_launch(run.run_id, expected_revision=run.revision, nonce=NONCE, controller_id=CONTROLLER)
        run = store._register_runtime(run.run_id, expected_revision=run.revision, nonce=NONCE,
                                      controller_id=CONTROLLER, runtime_identity=IDENTITY)
        run = store._worker_ready(run.run_id, expected_revision=run.revision, **credentials)
        run = store._admit_worker(run.run_id, expected_revision=run.revision, **credentials)
        wire = run.to_dict()
        total = wire["progress"]["total"]
        result, error = None, {"code": "worker_exit_nonzero"}
        if state == "SUCCEEDED":
            run = store._progress(run.run_id, expected_revision=run.revision,
                                  progress=domain.ProviderProgress(total, total), **credentials)
            result = {"kind": domain.PROVIDER_KIND, "worker_protocol_version": 2, "completed_epochs": total,
                      "request_sha256": wire["executor_identity"]["request_sha256"], "output_sha256": output}
            error = None
        run = store._observe_exit(run.run_id, expected_revision=run.revision,
                                  exit_code=0 if state == "SUCCEEDED" else 1, **credentials)
        return store._terminal(run.run_id, expected_revision=run.revision, state=state,
                               result=result, error=error, **credentials)

    def evidence(self, run, request, *, positive):
        """Bind synthetic output to this run, then align its lifecycle after completion."""
        assets = dict(request.inputs)
        wire = run.to_dict()
        with patch("uuid.uuid4", return_value=uuid.UUID(run.run_id)):
            proof = self.base._portable_evaluation(request.to_dict(), assets, store_id=wire["store_id"],
                                                   positive=positive, when=wire["created_at"])
        done = self.finish(run, output=proof["run"]["output_sha256"]).to_dict()
        proof["run"].update({key: done[key] for key in ("created_at", "started_at", "finished_at")
                             if key in proof["run"] and key in done})
        return proof

    def evaluate_original(self):
        from core.trainer.model_lake_evidence import replay_intake
        from core.trainer.model_lake_science import _projection
        body = self.original_request()
        self.assertEqual(self.submit(body), ACCEPTED)
        plan = self.base.plan_for("evaluate")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.base.destination, reuse=True)
        request = adapter.create_tensor_evaluation_request(plan, project=self.project,
            publication_id=publication.publication_id, settings=self.settings,
            snapshot_id=self.partition["test_snapshot_id"])
        proof = self.evidence(self.associate(body["submission_id"], plan, request), request, positive=False)
        key = proof["run"]["output_sha256"]
        entry = _projection(proof, replay_intake(proof, self.base.row, self.scope, key))
        with patch("core.trainer.model_lake_evidence.capture_intake", return_value=entry):
            self.lake.attach_intake(self.base.row["id"], proof["run"]["run_id"], revision=3)
        self.original_evidence = key

    def launch(self):
        record, _ = receipts.get(self.store, self.preparation["submission_id"])
        response = self.client.post(
            f"/api/trainer/submissions/{self.preparation['submission_id']}/launch-prepared",
            json={"project_scope": self.scope, "expected_revision": record["revision"]}, headers=self.headers)
        return response

    def adapt(self, state="SUCCEEDED"):
        self.assertEqual(self.launch().status_code, 202)
        plan = self.base.plan_for("adapt")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.base.destination, reuse=True)
        request = adapter.create_trusted_local_request(plan, project=self.project,
            publication_id=publication.publication_id, checkpoint=self.base.data,
            recipe_profile=SMOKE_RECIPE, scientific_results=True)
        run = self.finish(self.associate(self.preparation["submission_id"], plan, request), state, "a" * 64)
        if state != "SUCCEEDED":
            return
        data, wire, assets = b"synthetic adapted checkpoint", request.to_dict(), dict(publication.assets)
        source = {"run_id": run.run_id, "store_id": self.record["store_id"], "role": "last",
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "output_sha256": "a" * 64,
            "request_sha256": request.sha256, "publication_id": publication.publication_id,
            "manifest_sha256": hashlib.sha256(publication.manifest).hexdigest(), "plan": plan.to_dict(),
            "software": wire["software"], "classes": ["crack"], "platform": "windows",
            "execution_profile": "trusted-local-v1", "device": "cpu", "recipe_profile": SMOKE_RECIPE,
            "train_images": {m: hashlib.sha256(assets[m + ".png"]).hexdigest()
                             for m in plan.to_dict()["split_plan"]["train_member_ids"]},
            "epoch": None, "metrics": None, "effective_settings": None}

        @contextmanager
        def capture(project, run_id, role):
            from core.trainer.training_workspace import _write
            yield source, lambda directory, pending: _write(directory, pending, data)

        with patch("core.trainer.model_lake.capture_training", capture):
            self.child = self.lake.register(run.run_id, "last")

    def evaluate_candidate(self, state="SUCCEEDED", *, positive=False):
        from core.trainer.model_lake_evidence import replay
        from core.trainer.model_lake_science import _projection
        body = self.candidate_request()
        self.assertEqual(self.submit(body), ACCEPTED)
        source = self.child["source"]
        plan, request = adapter.create_evaluation_request(project=self.project, source_run_id=source["run_id"],
            role="last", dataset="independent_test", settings=self.settings, profile="trusted-local-v1", device="cpu",
            snapshot_id=self.partition["test_snapshot_id"], model_version_id=self.child["id"])
        run = self.associate(body["submission_id"], plan, request)
        if state != "SUCCEEDED":
            return self.finish(run, state)
        proof = self.evidence(run, request, positive=positive)
        key = proof["run"]["output_sha256"]
        entry = _projection(proof, replay(proof, source, self.child["id"], self.scope, key))
        with patch("core.trainer.model_lake_science.evidence", return_value=entry):
            self.lake.attach(self.child["id"], run.run_id, revision=5)
        self.candidate_evidence = key

    def assess(self, revision):
        return self.lake.operational_assessment(self.record["id"], self.original_evidence, self.child["id"],
                                                self.candidate_evidence, revision=revision)

    def adopt(self, report, revision):
        return self.lake.adopt_operational(self.record["id"], self.original_evidence, self.child["id"],
            self.candidate_evidence, report, revision=revision, reason="Explicit decision",
            limitations_acknowledged=True)

    # Outcomes ---------------------------------------------------------------

    def assert_closure_restores_exploration(self):
        """Refused while open; after explicit closure only ordinary evaluation is available."""
        before = self.lake.snapshot()
        history = [receipts.list_recent(self.store, limit=100)[0], self.store.list_runs()]
        self.schedule.reset_mock()
        self.assertEqual(self.submit(self.exploratory()), MISMATCH)
        self.schedule.assert_not_called()

        response = self.close()
        self.assertEqual(response.status_code, 200, response.text)
        after = self.lake.snapshot()
        self.assertEqual(after["events"][:-1], before["events"])
        self.assertEqual({k: after[k] for k in ("versions", "intake", "active", "baseline", "policy")},
                         {k: before[k] for k in ("versions", "intake", "active", "baseline", "policy")})
        event = after["events"][-1]
        self.assertEqual((event["action"], event["campaign_id"], event["reason"]),
                         ("close_operational_campaign", self.record["id"], "The reserved comparison cannot succeed"))
        self.assertEqual([receipts.list_recent(self.store, limit=100)[0], self.store.list_runs()], history)
        self.assertEqual(self.phase()["phase"], "closed")

        self.reopen()
        body = self.exploratory()
        self.assertEqual(self.submit(body), ACCEPTED)
        self.assertEqual(self.submit(body), ACCEPTED)
        self.schedule.assert_called_once()
        self.assertEqual(self.submit(self.exploratory(settings=dict(DEFAULT_SETTINGS, image_size=160))), ACCEPTED)
        self.assertEqual(self.lake.snapshot(), after)
        self.assertEqual(self.phase()["phase"], "closed")

    def test_unsuccessful_assessment_requires_closure_and_cannot_be_adopted(self):
        self.evaluate_original()
        self.adapt()
        self.evaluate_candidate(positive=False)
        report = self.assess(6)
        self.assertFalse(report["eligible"])
        with self.assertRaisesRegex(ModelLakeError, "operational_adoption_ineligible"):
            self.adopt(report["id"], 6)
        self.assert_closure_restores_exploration()
        for action in (lambda: self.assess(7), lambda: self.adopt(report["id"], 7)):
            with self.assertRaisesRegex(ModelLakeError, "campaign_closed"):
                action()
        for action in (lambda: self.lake.select(self.child["id"], revision=7, reason="Bypass"),
                       lambda: self.lake.set_baseline(self.child["id"], self.candidate_evidence, revision=7,
                                                      replace=False, reason="Bypass")):
            with self.assertRaises(ModelLakeError):
                action()
        self.assertIsNone(self.lake.snapshot()["active"])
        self.assertIsNone(campaign.selection(self.lake.snapshot()))

    def test_failed_candidate_evaluation_requires_closure(self):
        self.evaluate_original()
        self.adapt()
        self.evaluate_candidate("FAILED")
        status = self.phase()
        self.assertEqual(status["phase"], "blocked")
        self.assertTrue(status["reasons"])
        self.assertEqual(self.submit(self.candidate_request()), MISMATCH)
        self.assert_closure_restores_exploration()

    def test_failed_submission_requires_closure(self):
        body = self.original_request()
        self.assertEqual(self.submit(body), ACCEPTED)
        record, _ = receipts.get(self.store, body["submission_id"])
        receipts.transition(self.store, body["submission_id"], record["revision"], "failed",
                            error="provider_preflight_failed")
        self.assert_closure_restores_exploration()

    def test_cancelled_adaptation_requires_closure(self):
        self.evaluate_original()
        record, _ = receipts.get(self.store, self.preparation["submission_id"])
        response = self.client.post(f"/api/trainer/submissions/{record['submission_id']}/discard",
            json={"project_scope": self.scope, "expected_revision": record["revision"],
                  "expected_updated_at": record["updated_at"], "expected_status": "preparation_ready"},
            headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assert_closure_restores_exploration()

    def test_rejected_candidate_requires_closure(self):
        self.evaluate_original()
        self.adapt()
        self.evaluate_candidate(positive=True)
        self.assertTrue(self.assess(6)["eligible"])
        self.lake.reject(self.child["id"], revision=6, reason="Operator rejection")
        self.assert_closure_restores_exploration()

    def test_active_campaign_stays_restricted_in_every_phase(self):
        def restricted(phase):
            self.assertEqual(self.phase()["phase"], phase)
            self.schedule.reset_mock()
            self.assertEqual(self.submit(self.exploratory()), MISMATCH)
            self.schedule.assert_not_called()
        restricted("evaluate_original")
        self.evaluate_original()
        restricted("adapt")
        self.adapt()
        restricted("evaluate_candidate")
        for changes in ({"settings": dict(self.settings, image_size=192)}, {"model_version_id": None},
                        {"snapshot_id": "c" * 64}, {"checkpoint_role": "best"}):
            self.assertEqual(self.submit(self.candidate_request(**changes)), MISMATCH)
        body = self.candidate_request()
        self.assertEqual(self.submit(body), ACCEPTED)
        self.assertEqual(self.submit(body), ACCEPTED)
        self.schedule.assert_called_once()
        self.assertEqual(self.submit(self.candidate_request()), MISMATCH)
        restricted("await_candidate")

    def test_adopted_campaign_is_unchanged_and_cannot_be_closed(self):
        self.evaluate_original()
        self.adapt()
        self.evaluate_candidate(positive=True)
        self.adopt(self.assess(6)["id"], 6)
        before = self.lake.snapshot()
        self.assertEqual(self.submit(self.exploratory()), ACCEPTED)
        self.assertEqual(self.code(self.close()), (409, "campaign_closure_ineligible"))
        self.assertEqual(self.lake.snapshot(), before)
        self.lake.rollback_operational(revision=7, reason="Restore original")
        self.assertEqual(self.code(self.close()), (409, "campaign_closure_ineligible"))
        self.assertEqual(self.phase()["phase"], "restored")

    def test_closure_is_authorized_bound_and_final(self):
        url = "/api/model-lake/operational/close"
        body = {"campaign_id": self.record["id"], "revision": 3, "reason": "Abandon"}
        params = {"project_scope": self.scope}
        self.assertEqual(self.client.post(url, params=params, json=body).status_code, 403)
        for changes in ({"reason": ""}, {"revision": True}, {"campaign_id": "x"}, {"force": True}):
            self.assertEqual(self.client.post(url, params=params, json={**body, **changes},
                                              headers=self.headers).status_code, 422)
        for changes, code in (({"revision": 2}, "stale_revision"), ({"reason": "  "}, "decision_reason_required"),
                              ({"campaign_id": "f" * 64}, "campaign_not_found")):
            self.assertEqual(self.code(self.close(**{"revision": 3, **changes})), (409, code))
        self.assertEqual(self.lake.snapshot()["revision"], 3)
        self.assertEqual(self.close(revision=3).status_code, 200)
        # A lost response is resolved by the stale revision, then by the recorded closure.
        self.assertEqual(self.code(self.close(revision=3)), (409, "stale_revision"))
        self.assertEqual(self.code(self.close(revision=4)), (409, "campaign_closed"))
        self.assertEqual(self.lake.snapshot()["revision"], 4)
        with self.assertRaisesRegex(ModelLakeError, "campaign_already_declared"):
            self.lake.begin_operational_campaign(
                intake_id=self.base.row["id"], partition_id=self.partition["partition_id"],
                preparation_id=self.preparation["submission_id"], criteria=self.record["criteria"],
                settings=self.settings, reviewed=True, independence_attested=True, reason="Again", revision=4)
        with patch.object(model_lake.inference, "runtime", return_value=None):
            inventory = self.client.get("/api/model-lake", params=params, headers=self.headers).json()
        summary = inventory["operational_campaigns"][0]
        self.assertEqual(summary["status"], "closed")
        self.assertEqual(summary["closure"]["reason"], "The reserved comparison cannot succeed")

    def test_pending_campaign_operation_blocks_closure(self):
        body = self.original_request()
        self.assertEqual(self.submit(body), ACCEPTED)
        self.assertEqual(self.code(self.close()), (409, "campaign_operation_pending"))
        record, _ = receipts.get(self.store, body["submission_id"])
        record = receipts.transition(self.store, body["submission_id"], record["revision"], "preparing")
        self.assertEqual(self.code(self.close()), (409, "campaign_operation_pending"))
        receipts.transition(self.store, body["submission_id"], record["revision"], "cancelled")
        self.assertEqual(self.close().status_code, 200)

    def test_running_adaptation_blocks_closure(self):
        self.evaluate_original()
        plan = self.base.plan_for("adapt")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.base.destination, reuse=True)
        request = adapter.create_trusted_local_request(plan, project=self.project,
            publication_id=publication.publication_id, checkpoint=self.base.data,
            recipe_profile=SMOKE_RECIPE, scientific_results=True)
        run = self.associate(self.preparation["submission_id"], plan, request)
        self.assertEqual(self.code(self.close()), (409, "campaign_operation_pending"))
        self.finish(run, "FAILED")
        self.assertEqual(self.close().status_code, 200)

    def test_closed_preparation_follows_ordinary_rules(self):
        self.assertEqual(self.code(self.launch()), (409, "campaign_chronology_unverified"))
        other = dict(dataset="training_validation", settings=dict(DEFAULT_SETTINGS))
        exploratory = self.original_request(**other)
        exploratory.pop("snapshot_id")
        self.assertEqual(self.submit(exploratory), MISMATCH)
        self.assertEqual(self.close().status_code, 200)
        self.assertEqual(self.submit(exploratory), ACCEPTED)
        self.assertEqual(self.launch().status_code, 202)

    def test_prepared_launch_holds_submission_lease_through_scheduling(self):
        self.evaluate_original()
        self.assertEqual(self.phase()["phase"], "adapt")
        at_schedule = threading.Event()
        allow_schedule = threading.Event()

        def pause_schedule(*args, **kwargs):
            at_schedule.set()
            if not allow_schedule.wait(15):
                raise TimeoutError("prepared launch did not resume")

        responses = []
        self.schedule.reset_mock()
        self.schedule.side_effect = pause_schedule
        launch = threading.Thread(target=lambda: responses.append(self.launch()), daemon=True)
        launch.start()
        try:
            self.assertTrue(at_schedule.wait(15), "prepared launch did not reach scheduling")
            closed = self.close(revision=4)
        finally:
            allow_schedule.set()
            launch.join(15)

        self.assertFalse(launch.is_alive())
        self.assertEqual(self.code(closed), (409, "submission_busy"))
        self.assertEqual(self.lake.snapshot()["revision"], 4)
        self.assertEqual([self.code(response) for response in responses], [(202, None)])
        self.schedule.assert_called_once()

    def test_prepared_launch_worker_uses_the_admitted_lease(self):
        self.evaluate_original()
        plan = self.base.plan_for("adapt")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.base.destination, reuse=True)
        request = adapter.create_trusted_local_request(plan, project=self.project,
            publication_id=publication.publication_id, checkpoint=self.base.data,
            recipe_profile=SMOKE_RECIPE, scientific_results=True)
        submission_id = self.preparation["submission_id"]

        def schedule(project, job, **options):
            return training_submissions.TrainingSubmissions._schedule(self.jobs, project, job, **options)

        self.schedule.reset_mock()
        self.schedule.side_effect = schedule
        with patch.object(self.jobs, "_prepare", return_value=(plan, request)), patch.object(
                training_submissions.TrainingRunSupervisor, "start",
                side_effect=lambda run_id, **options: self.store.get(run_id)) as start:
            self.assertEqual(self.launch().status_code, 202)
            worker = self.jobs._thread
            worker.join(15)
            self.assertFalse(worker.is_alive())
            record, run = receipts.get(self.store, submission_id)
            self.assertEqual(record["phase"], "associated")
            start.assert_called_once()
            self.assertEqual(start.call_args.args[0], run.run_id)
        with receipts.lease(self.store):
            self.assertEqual(len(self.store.list_runs()), 2)

    def test_prepared_launch_thread_start_failure_releases_lease(self):
        self.evaluate_original()
        submission_id = self.preparation["submission_id"]
        before = receipts.get(self.store, submission_id)
        self.schedule.side_effect = lambda project, job, **options: (
            training_submissions.TrainingSubmissions._schedule(self.jobs, project, job, **options))

        with patch.object(training_submissions, "threading", wraps=threading) as worker_threads:
            worker = Mock()
            worker.start.side_effect = RuntimeError("thread unavailable")
            worker_threads.Thread.return_value = worker
            self.assertEqual(self.code(self.launch()), (409, "executor_unavailable"))

        with receipts.lease(self.store):
            self.assertEqual(receipts.get(self.store, submission_id), before)
        self.assertIsNone(self.jobs._active)
        self.schedule.side_effect = None
        self.assertEqual(self.launch().status_code, 202)

    def test_closure_can_win_before_prepared_launch_admission(self):
        self.evaluate_original()
        closing = threading.Event()
        allow_close = threading.Event()
        original_close = campaign.close

        def pause_close(*args, **kwargs):
            closing.set()
            if not allow_close.wait(15):
                raise TimeoutError("campaign closure did not resume")
            return original_close(*args, **kwargs)

        responses = []
        self.schedule.reset_mock()
        with patch.object(campaign, "close", side_effect=pause_close):
            close = threading.Thread(target=lambda: responses.append(self.close(revision=4)), daemon=True)
            close.start()
            try:
                self.assertTrue(closing.wait(15), "closure did not acquire the submission lease")
                denied = self.launch()
            finally:
                allow_close.set()
                close.join(15)

        self.assertFalse(close.is_alive())
        self.assertEqual(self.code(denied), (409, "submission_busy"))
        self.assertEqual([self.code(response) for response in responses], [(200, None)])
        self.assertEqual(self.phase()["phase"], "closed")
        self.schedule.assert_not_called()
        self.assertEqual(self.launch().status_code, 202)
        self.schedule.assert_called_once()

    def submission_action(self, mode):
        body = {**self.preparation, "submission_id": uuid.uuid4().hex}
        if mode == "submit":
            return lambda: self.client.post("/api/trainer/submissions", json=body, headers=self.headers), body
        record, _, _ = receipts.accept(self.store, kind="training", intent=body)
        if mode == "retry":
            record = receipts.transition(self.store, body["submission_id"], record["revision"], "failed",
                                         error="executor_unavailable")
        action = "retry-preparation" if mode == "retry" else "resume-preparation"
        url = f"/api/trainer/submissions/{body['submission_id']}/{action}"
        payload = {"project_scope": self.scope, "expected_revision": record["revision"]}
        return lambda: self.client.post(url, json=payload, headers=self.headers), body

    def assert_reader_cannot_enter_scheduling_gap(self, mode):
        action, body = self.submission_action(mode)
        status = []

        def schedule(project, job, **options):
            state = self.client.get("/api/model-lake/operational/preconditions",
                                    params={"project_scope": self.scope}, headers=self.headers)
            status.append(self.code(state))
            return training_submissions.TrainingSubmissions._schedule(self.jobs, project, job, **options)

        self.schedule.side_effect = schedule
        with patch.object(self.jobs, "_prepare", return_value=(None, None)) as prepare:
            response = action()
            self.assertEqual(self.code(response), (202, None))
            self.jobs._thread.join(15)
            self.assertFalse(self.jobs._thread.is_alive())
            self.assertEqual(status, [(409, "submission_busy")])
            prepare.assert_called_once()
            submission_id = response.json()["submission_id"]
            record, run = receipts.get(self.store, submission_id)
            self.assertEqual(record["phase"], "preparing")
            self.assertIsNone(run)
            self.assertEqual(record["intent"], {**body, "submission_id": submission_id})
            if mode == "retry":
                duplicate = action()
                self.assertEqual(duplicate.json()["submission_id"], submission_id)
                self.schedule.assert_called_once()
            elif mode == "submit":
                self.assertEqual(action().json()["submission_id"], submission_id)
                self.schedule.assert_called_once()
        with receipts.lease(self.store):
            pass

    def test_submit_holds_lease_through_worker_handover(self):
        self.assert_reader_cannot_enter_scheduling_gap("submit")

    def test_resume_holds_lease_through_worker_handover(self):
        self.assert_reader_cannot_enter_scheduling_gap("resume")

    def test_retry_preparation_holds_lease_through_worker_handover(self):
        self.assert_reader_cannot_enter_scheduling_gap("retry")

    def test_scheduling_failure_preserves_receipt_recovery_for_each_path(self):
        self.schedule.side_effect = lambda project, job, **options: (
            training_submissions.TrainingSubmissions._schedule(self.jobs, project, job, **options))
        for mode in ("submit", "resume", "retry"):
            with self.subTest(mode=mode):
                action, body = self.submission_action(mode)
                key = body["submission_id"]
                before = receipts.get(self.store, key)
                thread = Mock()
                thread.start.side_effect = RuntimeError("thread unavailable")
                with patch.object(training_submissions, "threading", wraps=threading) as native:
                    native.Thread.return_value = thread
                    self.assertEqual(self.code(action()), (409, "executor_unavailable"))
                self.assertIsNone(self.jobs._active)
                with receipts.lease(self.store):
                    if mode == "resume":
                        self.assertEqual(receipts.get(self.store, key), before)
                    else:
                        if mode == "retry":
                            self.assertEqual(receipts.get(self.store, key), before)
                            record, run = receipts.preparation_successor(self.store, key)
                        else:
                            record, run = receipts.get(self.store, key)
                        self.assertIsNone(run)
                        self.assertEqual((record["phase"], record["error"]), ("failed", "executor_unavailable"))
        self.schedule.side_effect = None
        self.assertEqual(action().json()["submission_id"], record["submission_id"])
        self.assertEqual(self.schedule.call_count, 3)

    def test_unexpected_worker_admission_error_is_logged_and_receipt_recovers(self):
        action, body = self.submission_action("submit")
        original_get = receipts.get
        failed = False

        def get(store, submission_id):
            nonlocal failed
            if threading.current_thread().name == "ctl-training-owner" and not failed:
                failed = True
                raise OSError("worker could not read its admission receipt")
            return original_get(store, submission_id)

        self.schedule.side_effect = lambda project, job, **options: (
            training_submissions.TrainingSubmissions._schedule(self.jobs, project, job, **options))
        with self.assertLogs(training_submissions.__name__, level="ERROR") as logs, patch.object(
                receipts, "get", side_effect=get):
            response = action()
            self.assertEqual(self.code(response), (202, None))
            self.jobs._thread.join(15)
            self.assertFalse(self.jobs._thread.is_alive())
        self.assertIn("worker could not read its admission receipt", "\n".join(logs.output))
        self.assertNotIn("worker could not read", response.text)
        with receipts.lease(self.store):
            record, run = receipts.get(self.store, body["submission_id"])
            self.assertEqual((record["phase"], record["error"], run), ("failed", "trainer_submission_failed", None))

    def test_closure_races_have_one_winner(self):
        def race(*actions):
            barrier, results = threading.Barrier(len(actions)), [None] * len(actions)

            def run(index, action):
                barrier.wait()
                results[index] = action()
            threads = [threading.Thread(target=run, args=item) for item in enumerate(actions)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
            return results
        self.evaluate_original()
        self.adapt()
        closed, admitted = race(self.close, lambda: self.submit(self.candidate_request()))
        events = [event["action"] for event in self.lake.snapshot()["events"]]
        if closed.status_code == 200:
            self.assertEqual(events.count("close_operational_campaign"), 1)
            # Admission either lost the lease or ran afterwards as ordinary work.
            self.assertIn(admitted, (ACCEPTED, (409, "submission_busy", False)))
        else:
            self.assertIn(self.code(closed), ((409, "campaign_operation_pending"), (409, "submission_busy")))
            self.assertNotIn("close_operational_campaign", events)
            self.assertEqual(self.phase()["phase"], "await_candidate" if admitted == ACCEPTED else "evaluate_candidate")

    def test_closure_and_adoption_race_has_one_winner(self):
        self.evaluate_original()
        self.adapt()
        self.evaluate_candidate(positive=True)
        report = self.assess(6)["id"]
        barrier, outcome = threading.Barrier(2), {}

        def adopt():
            barrier.wait()
            try:
                self.adopt(report, 6)
                outcome["adopt"] = None
            except (ModelLakeError, domain.TrainingRunError) as error:
                outcome["adopt"] = error.code

        def close():
            barrier.wait()
            response = self.close(revision=6)
            outcome["close"] = None if response.status_code == 200 else self.code(response)[1]
        threads = [threading.Thread(target=target) for target in (adopt, close)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertEqual(sum(code is None for code in outcome.values()), 1, outcome)
        self.assertIn(next(code for code in outcome.values() if code), ("stale_revision", "submission_busy"))
        state = ModelLake(self.project).snapshot()
        self.assertEqual(state["active"], self.child["id"] if outcome["adopt"] is None else None)

    def test_altered_closure_does_not_replay(self):
        self.assertEqual(self.close().status_code, 200)
        state = self.lake.snapshot()
        state.pop("capacity")
        original = (self.lake.root / REGISTRY).read_bytes()
        closing = state["events"][-1]
        for event in ({**closing, "campaign_id": "f" * 64}, {**closing, "reason": " "},
                      {**closing, "extra": 1}, {k: v for k, v in closing.items() if k != "reason"}):
            with self.subTest(event=event):
                with self.lake._locked() as directory:
                    self.lake._write_registry(directory, {**state, "events": [*state["events"][:-1], event]})
                with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
                    self.lake.snapshot()
                self.assertEqual(self.submit(self.exploratory())[0::2], (409, False))
        repeated = {**closing, "revision": state["revision"] + 1}
        with self.lake._locked() as directory:
            self.lake._write_registry(directory, {**state, "revision": state["revision"] + 1,
                                                  "events": [*state["events"], repeated]})
        with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
            self.lake.snapshot()
        (self.lake.root / REGISTRY).write_bytes(original)
        self.assertEqual(self.lake.snapshot()["events"][-1], closing)


if __name__ == "__main__":
    unittest.main()

"""Human Loop admission, provenance and recovery over disposable project storage."""

from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from core.storage import ApplicationStorage
from core.trainer import annotation_feedback as feedback, human_loop as loop, partition_planning, partition_store
from core.trainer import dataset_split_plan, training_submission_store
from core.trainer.dataset_composition import CompositionError
from core.trainer.model_lake import ModelLake, ModelLakeError
from core.trainer.storage_resources import inventory
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.api import model_lake
from gui.web.backend.schemas import TrainerStartRequest
from gui.web.backend.services.human_loop import capture_cycle
from gui.web.backend.services.training_submissions import TrainingSubmissions
from tests.backend.api import test_adaptation_corrections
from tests.backend.api.test_adaptation_native import concrete_surface
from tests.backend.api.test_trainer_training_submissions import ApplicationFixture


class HumanLoopTests(ApplicationFixture, TestCase):
    plan = test_adaptation_corrections.AdaptationCorrections.plan
    register = test_adaptation_corrections.AdaptationCorrections.register

    def client_for(self, jobs, peer="127.0.0.1"):
        client = super().client_for(jobs, peer)
        client.app.include_router(model_lake.router)
        return client

    def setUp(self):
        super().setUp()
        self.session._dataset_load_attempt_id = 1
        self.session.is_current_dataset_load_attempt = lambda value: value == 1
        self.enterContext(patch.object(model_lake, "get_session", return_value=self.session))
        self.enterContext(patch.object(model_lake.inference, "runtime", return_value={"version_id": None}))
        self.lake = ModelLake(self.project_storage)
        snapshot = self.materialize()
        parent = self.register(self.plan(snapshot.manifest.snapshot_id))
        self.baseline = parent["version_id"]
        self.sha = parent["checkpoint_sha256"]
        self.lake.set_policy([{"metric": "box.map50_95", "direction": "maximize", "minimum": 0, "required": True}],
                             revision=self.lake.snapshot()["revision"])
        self.params = {"project_scope": self.scope}
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}

    def post(self, operation, **values):
        return self.client.post("/api/model-lake/human-loop/" + operation, params=self.params,
                                headers=self.headers, json=values)

    def get(self, *, client=None, jobs=None, **params):
        return (client or self.client).get("/api/model-lake/human-loop",
            params=self.params | params, headers={"X-Trainer-Control": (jobs or self.jobs).token(self.scope)})

    def start(self, *, target=1, scopes=None):
        revision = self.lake.snapshot()["revision"]
        body = {"revision": revision, "baseline_id": self.baseline, "scopes": scopes or [self.scope], "target": target}
        response = self.post("start", **body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.post("start", **body).json()["detail"]["code"], "stale_revision")
        return response.json()["cycle_id"]

    def populations(self):
        names = [f"{role}/images/loop-{index}.png" for index, role in enumerate(("train", "validation", "test"))]
        for index, name in enumerate(names):
            path = self.dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            concrete_surface(148 + index).save(path)
            self.session.images.append(name)
            self.write_annotation(name, "0 0.5 0.5 0.25 0.25\n")
            self.approve(name)
        materialized = self.materialize(self.make_spec(names))
        settings = {**partition_planning.DEFAULT_SETTINGS, "policy": "existing", "capture_metadata": False,
                    "visual_similarity": False, "morphology": False}
        rows = partition_store.extract_records(materialized, settings)
        proposal = partition_planning.assign(rows, settings)
        plan = partition_store.freeze(self.project_storage, materialized.manifest.snapshot_id,
                                      rows, proposal, settings, review_confirmed=True)
        return names, plan

    def runner(self, **overrides):
        return {"project_scope": self.scope, "destination_scope": self.scope, "version_id": self.baseline,
                "checkpoint_sha256": self.sha, "preview": False} | overrides

    def record(self, path, cycle_id, *, preview=False, outcome="corrected"):
        runner = self.runner(preview=preview)
        root = self.dataset
        saved = self.lifecycle.current_identity(path).raw_identity_digest
        image_sha = feedback.file_digest(root, path)
        shape = feedback.FeedbackShape(kind="box", label="crack", geometry=[96, 96, 160, 160])
        runtime = {"runner": runner, "human_loop_cycle": cycle_id}
        proposal = feedback.Proposal(image_sha256=image_sha, annotation_revision="d" * 64,
                                     shape=shape, inference=runtime, assignment_labels=["crack"])
        batch_id, save_id, observation_id = (uuid4().hex for _ in range(3))
        batch = feedback.InferenceBatch(image_sha256=image_sha, annotation_revision="d" * 64,
            proposal_ids=[proposal.id], before={}, inference=runtime, assignment_labels=["crack"],
            kind="box", complete_search=True)
        decision = feedback.FeedbackDecision(outcome=outcome, result=shape if outcome == "corrected" else None)
        observation = feedback.Observation(request_hash="c" * 64, proposal_id=proposal.id, decision=decision,
            reviewed_empty=False, saved_identity=saved, image_sha256=image_sha, save_id=save_id, batch_id=batch_id)
        journal = feedback.FeedbackJournal(schema_version=3, project_scope=self.scope, image=path, save_id=save_id,
            proposals={proposal.id: proposal}, observations={observation_id: observation}, batches={batch_id: batch})
        location = feedback.journal_path(root, path)
        location.parent.mkdir(parents=True, exist_ok=True)
        feedback.write_journal(location, journal)

    def collect(self, **overrides):
        runner = self.runner(**overrides)
        return capture_cycle({"model_lake_scope": runner["project_scope"],
                              "model_version_id": runner["version_id"],
                              "model_lake_preview": runner["preview"],
                              "checkpoint_sha256": runner["checkpoint_sha256"],
                              "destination_scope": runner["destination_scope"]})

    def test_scope_checkpoint_and_cycle_identity_survive_restart(self):
        cycle = self.start()
        self.assertEqual(self.collect(), cycle)
        self.assertIsNone(self.collect(preview=True))
        self.assertIsNone(self.collect(checkpoint_sha256="a" * 64))
        self.assertIsNone(self.collect(destination_scope="b" * 64))
        self.assertEqual(self.lake.snapshot()["active"], self.baseline)
        self.assertIsNone(self.lake.snapshot()["baseline"])
        self.assertEqual(self.client.get("/api/model-lake/human-loop", params=self.params).status_code, 403)
        response = self.post("decision", cycle_id=cycle, revision=self.lake.snapshot()["revision"],
                             decision="end", reason="Stop collection")
        self.assertEqual(response.status_code, 200, response.text)
        next_cycle = self.start()
        self.assertNotEqual(cycle, next_cycle)
        self.assertEqual(self.collect(), next_cycle)
        response = self.post("decision", cycle_id=cycle, revision=self.lake.snapshot()["revision"],
                             decision="end", reason="Stale cycle")
        self.assertEqual(response.status_code, 409, response.text)
        reopened = TrainingSubmissions()
        self.addCleanup(reopened.close)
        response = self.get(client=self.client_for(reopened), jobs=reopened, cycle_id=cycle)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["current"], next_cycle)
        self.assertEqual(data["cycles"][0]["decision"]["reason"], "Stop collection")
        self.assertIsNone(data["runtime"]["version_id"])

    def test_destination_workspace_uses_the_owner_campaign(self):
        destination = self.workspace / "another-survey"
        destination.mkdir()
        project = ApplicationStorage.open().register_project(destination)
        cycle = self.start(scopes=[project.scope_id])
        self.assertIsNone(self.collect())
        self.assertEqual(self.collect(destination_scope=project.scope_id), cycle)
        self.session.dataset_path = destination
        response = self.client.get("/api/model-lake/human-loop",
            params={"project_scope": project.scope_id, "scan": True},
            headers={"X-Trainer-Control": self.jobs.token(project.scope_id)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["collections"][0]["cycle_id"], cycle)
        self.assertEqual(response.json()["collections"][0]["scope"], self.scope)

    def test_preview_unresolved_and_revoked_feedback_do_not_enter_composition(self):
        cycle = self.start()
        names, partition = self.populations()
        train = names[0]
        self.record(names[-1], cycle)
        self.record(train, cycle, preview=True)
        body = {"cycle_id": cycle, "revision": self.lake.snapshot()["revision"], "replay_count": 0,
                "sources": [{"scope": self.scope, "partition_id": partition["partition_id"]}]}
        self.assertEqual(self.post("prepare", **body).status_code, 409)
        self.record(train, cycle, outcome="unresolved")
        counts = self.get(scan=True).json()["datasets"][0]["feedback"]
        self.assertEqual((counts["eligible"], counts["unresolved"]), (0, 1))
        self.assertEqual(self.post("prepare", **body).status_code, 409)
        self.record(train, cycle)
        counts = self.get(scan=True).json()["datasets"][0]["feedback"]
        self.assertEqual((counts["eligible"], counts["unresolved"]), (1, 0))
        identity = self.lifecycle.current_identity(train).raw_identity_digest
        self.lifecycle.revoke(train, expected_raw_identity=identity)
        self.assertEqual(self.post("prepare", **body).status_code, 409)
        self.lifecycle.approve(train, expected_raw_identity=identity, state="approved_for_training")
        with patch("gui.web.backend.services.human_loop.adaptation.compose",
                   side_effect=CompositionError("Interrupted after retaining the preparation intent")):
            self.assertEqual(self.post("prepare", **body).status_code, 409)
        reopened = TrainingSubmissions()
        self.addCleanup(reopened.close)
        resumed = self.get(client=self.client_for(reopened), jobs=reopened).json()
        self.assertEqual(resumed["cycles"][0]["intent"]["sources"], body["sources"])
        self.assertNotIn("preparation", resumed["cycles"][0])
        body["revision"] = resumed["revision"]
        response = self.post("prepare", **body)
        self.assertEqual(response.status_code, 200, response.text)
        snapshot = response.json()["snapshot_id"]
        self.assertEqual(self.post("prepare", **body).status_code, 409)
        self.assertIsNone(self.collect())
        view = self.get().json()
        self.assertEqual(view["cycles"][0]["preparation"]["snapshot_id"], snapshot)
        self.assertEqual(view["attempts"], [])
        self.assertEqual(view["metric_labels"], {"box.map50_95": "Box AP · class macro"})
        item = next(row for row in inventory(self.project_storage)["items"] if row["id"] == snapshot)
        self.assertIn("retained_cycle_snapshot", item["blocking_reasons"])
        split = dataset_split_plan.create_dataset_split_plan(snapshot, {
            "kind": "automatic", "algorithm_version": 1, "seed": 0, "validation_percent": 20,
        }, root=self.storage)["split_plan"]
        submission = uuid4().hex
        intent = TrainerStartRequest.model_validate({"project_scope": self.scope, "submission_id": submission,
            "snapshot_id": snapshot, "registered_parent": {"version_id": self.baseline, "role": "last"},
            "model": "yolov8n.pt", "profile": "trusted-local-v1", "workload": "smoke",
            "device": "cpu", "epochs": 1, "batch_size": 1, "training_seed": 7,
            "split": dict(split["split_policy"], train_member_ids=split["train_member_ids"],
                          validation_member_ids=split["validation_member_ids"])}).model_dump(mode="json")
        store = TrainingRunStore.initialize(project=self.project_storage)
        training_submission_store.accept(store, kind="training", intent=intent)
        admitted = self.get().json()["attempts"]
        self.assertEqual([(row["submission_id"], row["state"]) for row in admitted], [(submission, "accepted")])
        cancelled = self.client.post(f"/api/trainer/submissions/{submission}/cancel",
                                     params=self.params, headers=self.headers)
        self.assertEqual(cancelled.status_code, 200, cancelled.text)
        response = self.post("decision", cycle_id=cycle, revision=self.lake.snapshot()["revision"],
                             decision="end", reason="Cancelled qualification attempt")
        self.assertEqual(response.status_code, 200, response.text)
        new_cycle = self.start()
        previous = self.get(cycle_id=cycle).json()
        self.assertEqual(previous["attempts"][0]["state"], "cancelled")
        recent = self.get(cycle_id=new_cycle, scan=True).json()
        self.assertEqual(recent["datasets"][0]["feedback"]["eligible"], 0)
        self.assertEqual(recent["attempts"], [])

    def test_existing_registry_replay_preserves_rejection_and_guards_rollback(self):
        cycle = self.start()
        baseline = self.lake.get(self.baseline)
        with self.assertRaises(ModelLakeError):
            loop.apply(self.lake.snapshot(), {"action": loop.ROLLBACK, "cycle_id": cycle,
                                             "previous_active": self.baseline})
        state = self.lake.snapshot()
        proposed = {**baseline, "status": "candidate", "id": "a" * 64}
        state["versions"][proposed["id"]] = proposed
        with self.assertRaises(ModelLakeError):
            loop.apply(state, {"action": loop.DECIDE, "cycle_id": cycle, "previous_active": self.baseline,
                               "decision": "reject", "candidate_id": proposed["id"], "evidence": None})
        self.assertEqual(state["versions"][proposed["id"]]["status"], "candidate")

    def test_adoption_requires_exact_matched_evidence_and_rolls_back_only_its_candidate(self):
        key = self.start()
        state = self.lake.snapshot()
        population = "a" * 64
        held_out = "b" * 64
        candidate_id = "c" * 64
        test = {"scope": self.scope, "partition_id": "d" * 64, "snapshot_id": held_out}
        intent = {"action": loop.PLAN, "cycle_id": key, "intent": {
            "sources": [{"scope": self.scope, "partition_id": test["partition_id"]}],
            "replay_count": 0, "replay_seed": 0,
        }}
        loop.apply(state, intent)
        state["events"].append(intent)
        prepare = {"action": loop.PREPARE, "cycle_id": key, "snapshot_id": population,
                   "eligible_images": 1, "tests": [test]}
        loop.apply(state, prepare)
        state["events"].append(prepare)
        baseline = state["versions"][self.baseline]
        candidate = {**baseline, "id": candidate_id, "status": "candidate", "evaluations": {},
                     "source": baseline["source"] | {"sha256": "e" * 64}}
        state["versions"][candidate_id] = candidate
        dimensions = ("population", "images", "settings", "algorithm", "metric_schema",
                      "geometry", "pixels", "task", "framework", "environment")
        common = dict.fromkeys(dimensions, {})
        common["dataset_role"] = "independent_test"

        def evidence(version, identity, score, contract):
            version["evaluations"][identity] = {"contract": contract,
                "observations": {"box.map50_95": score},
                "result": {"evaluation": {"dataset": "independent_test", "settings": {},
                                          "selection": {"snapshot_id": held_out}}}}

        first, second = "1" * 64, "2" * 64
        evidence(baseline, first, .3, common)
        adopt = {"action": loop.DECIDE, "cycle_id": key, "decision": "adopt",
                 "previous_active": self.baseline, "candidate_id": candidate_id, "reason": "Matched test",
                 "evidence": [{"snapshot_id": held_out, "baseline_evaluation_id": first,
                               "candidate_evaluation_id": second}]}
        with patch.object(loop, "candidate_of", return_value=True):
            with self.assertRaises(ModelLakeError):
                loop.apply(state, adopt)
            evidence(candidate, second, .31, common | {"settings": {"image_size": 160}})
            with self.assertRaises(ModelLakeError):
                loop.apply(state, adopt)
            evidence(candidate, second, .29, common)
            with self.assertRaises(ModelLakeError):
                loop.apply(state, adopt)
            self.assertEqual(state["active"], self.baseline)
            evidence(candidate, second, .31, common)
            loop.apply(state, adopt)
        state["events"].append(adopt)
        self.assertEqual(state["active"], candidate_id)
        self.assertEqual(baseline["status"], "superseded")
        self.assertIsNone(state["baseline"])
        rollback = {"action": loop.ROLLBACK, "cycle_id": key, "previous_active": candidate_id,
                    "reason": "Restore original", "at": "2026-12-29T12:00:00+00:00"}
        loop.apply(state, rollback)
        state["events"].append(rollback)
        self.assertEqual(state["active"], self.baseline)
        self.assertEqual(candidate["status"], "superseded")
        self.assertEqual(loop.cycles(state)[0]["decision"]["evidence"], adopt["evidence"])
        with self.assertRaises(ModelLakeError):
            loop.apply(state, rollback)

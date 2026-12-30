import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

from core.storage import ApplicationStorage


class ModelLakeTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source"
        source.mkdir()
        # This fixture owns an explicit temporary root. Do not let a
        # qualification-wide environment selector conflict with it.
        with patch.dict(os.environ):
            os.environ.pop("CRACK_TO_LABEL_APP_ROOT", None)
            self.app = ApplicationStorage.initialize(root_override=root / "storage")
        self.project = self.app.register_project(source)
        from core.trainer.model_lake import ModelLake
        self.lake = ModelLake(self.project)
        self.run_id = "00000000000040008000000000000001"
        self.data = b"checkpoint"
        self.digest = hashlib.sha256(self.data).hexdigest()

    @contextmanager
    def capture(self, project, run_id, role):
        self.assertEqual(project.scope_id, self.project.scope_id)
        from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values, rehash_split, split_wire, wire_from_values
        from core.trainer.dataset_split_plan import dataset_split_plan_from_dict
        from core.trainer.output_identity import class_map_digest
        from core.trainer.checkpoint_identity import checkpoint_identity_from_dict
        from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS

        asset = CHECKPOINTS["yolov8n.pt"]
        split = rehash_split({**split_wire(), "class_map_digest": class_map_digest(["crack"])})
        values = intent_values(dataset_split_plan_from_dict(split), epochs=1)
        values["checkpoint_identity"] = checkpoint_identity_from_dict(checkpoint_wire(asset.byte_count, asset.sha256))
        plan = wire_from_values(values)
        yield {
            "run_id": run_id, "store_id": "00000000000040008000000000000002", "role": role,
            "sha256": self.digest, "bytes": len(self.data), "output_sha256": "1" * 64, "plan": plan,
            "request_sha256": "2" * 64, "publication_id": "3" * 64, "manifest_sha256": "4" * 64,
            "classes": ["crack"], "platform": "linux", "device": "cpu",
            "execution_profile": "strict-linux-cpu-v1", "recipe_profile": "cpu-smoke-v1",
            "software": {"application_version": "0.2.16.dev0", "python_version": "3.12.8",
                         "torch_version": "2.8.0+cu126", "ultralytics_version": "8.4.2"},
            "train_images": {member: "5" * 64 for member in plan["split_plan"]["train_member_ids"]},
            "epoch": None, "metrics": None, "effective_settings": None,
        }, lambda directory, name: self.write(directory, name)

    def write(self, directory, name):
        from core.trainer.training_workspace import _write
        _write(directory, name, self.data)

    def register(self, role="best"):
        with patch("core.trainer.model_lake.capture_training", self.capture):
            return self.lake.register(self.run_id, role)

    def test_explicit_role_idempotency_and_shared_bytes(self):
        best = self.register()
        self.assertEqual(best, self.register())
        last = self.register("last")
        self.assertNotEqual(best["id"], last["id"])
        state = self.lake.snapshot()
        self.assertEqual(state["active"], None)
        self.assertEqual(state["revision"], 2)
        self.assertEqual(state["capacity"]["artifact_bytes"], len(self.data))
        for version in (best, last):
            with self.lake.checkpoint(version["id"]) as stream:
                self.assertEqual(stream.read(), self.data)

    def test_unregister_preserves_evidence_and_can_register_same_identity_again(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError
        from core.trainer.training_run_store import TrainingRunStore

        TrainingRunStore.initialize(project=self.project)
        item = self.register()
        evidence = self.add_evidence(item, 0.4)
        version = item["id"]
        with patch("core.trainer.model_lake.capture_training", self.capture):
            with self.assertRaisesRegex(ModelLakeError, "stale_revision"):
                self.lake.unregister(version, revision=1)
            removed = self.lake.unregister(version, revision=2)
            self.assertEqual(removed["status"], "unregistered")
            self.assertIn(evidence, removed["evaluations"])
            reopened = ModelLake(self.project)
            state = reopened.snapshot()
            self.assertEqual(state["events"][-1]["action"], "unregister")
            self.assertEqual(state["versions"][version]["source"], item["source"])
            self.assertEqual((reopened.root / (self.digest + ".pt")).read_bytes(), self.data)
            with self.assertRaisesRegex(ModelLakeError, "version_not_found"):
                reopened.registered_initialization(version, "best")
            with self.assertRaisesRegex(ModelLakeError, "version_not_found"):
                reopened.get(version)
            restored = reopened.register(self.run_id, "best")
            self.assertEqual(restored["id"], version)
            self.assertEqual(restored["status"], "candidate")
            self.assertIn(evidence, restored["evaluations"])
            self.assertEqual(reopened.snapshot()["events"][-1]["action"], "reregister")
            self.assertEqual(reopened.register(self.run_id, "best"), restored)
            self.assertEqual(reopened.snapshot()["revision"], 4)

    def test_withdrawn_candidates_release_run_deletion_guards_but_keep_audit_evidence(self):
        from core.trainer.training_history_deletion import _blockers
        from core.trainer.training_run_store import TrainingRunStore

        TrainingRunStore.initialize(project=self.project)
        best, last = self.register(), self.register("last")
        best_evidence = self.add_evidence(best, .4)
        last_evidence = self.add_evidence(last, .5)
        initial = self.lake.snapshot()
        best_run = initial["versions"][best["id"]]["evaluations"][best_evidence]["result"]["run_id"]
        last_run = initial["versions"][last["id"]]["evaluations"][last_evidence]["result"]["run_id"]
        def entry(run_id):
            return {"kind": "run", "id": run_id, "revision": 8, "run_id": None, "run_revision": None}
        selected = [entry(self.run_id), entry(best_run), entry(last_run)]
        def guards(entries=selected, runs=()):
            return {(row["code"], row["id"]) for row in
                    _blockers(runs, (), self.lake.snapshot(), entries, {"revision":0, "entries":[]})}

        self.assertEqual(guards(), {
            ("registered_checkpoint", best["id"]), ("registered_checkpoint", last["id"]),
            ("registered_evaluation_evidence", best_evidence),
            ("registered_evaluation_evidence", last_evidence)})
        with patch("core.trainer.model_lake.capture_training", self.capture):
            self.lake.unregister(best["id"], revision=4)
            self.assertEqual(guards([entry(best_run)]), set())
            self.assertEqual(guards(), {("registered_checkpoint", last["id"]),
                                       ("registered_evaluation_evidence", last_evidence)})
            self.lake.unregister(last["id"], revision=5)
            self.assertEqual(guards(), set())
            self.assertEqual(guards([entry(self.run_id)], runs=[{
                "run_id":best_run, "state":"SUCCEEDED", "plan":best["source"]["plan"],
                "evaluation":{"source_run_id":self.run_id}}]),
                {("dependent_evaluation", best_run)})
            withdrawn = self.lake.snapshot()
            for item in (best, last):
                actual = withdrawn["versions"][item["id"]]
                self.assertEqual(actual["status"], "unregistered")
                self.assertEqual(actual["source"], initial["versions"][item["id"]]["source"])
                self.assertEqual(actual["evaluations"], initial["versions"][item["id"]]["evaluations"])
            self.assertEqual((self.lake.root / (self.digest + ".pt")).read_bytes(), self.data)
            self.lake.register(self.run_id, "best")
            self.assertEqual(guards(), {("registered_checkpoint", best["id"]),
                                       ("registered_evaluation_evidence", best_evidence)})

    def test_unregister_refuses_dependencies_and_unverified_source(self):
        from core.trainer.model_lake import ModelLakeError
        from core.trainer.training_run_store import TrainingRunStore

        TrainingRunStore.initialize(project=self.project)
        item = self.register()
        version = item["id"]
        def loaded():
            raise ModelLakeError("unregister_loaded")
        with patch("core.trainer.model_lake.capture_training", self.capture):
            with self.assertRaisesRegex(ModelLakeError, "unregister_loaded"):
                self.lake.unregister(version, revision=1, check_runtime=loaded)
            for runs, receipts in (
                ([{"plan": {"initialization": {"kind": "registered_parent", "version_id": version}}}], []),
                ([], [{"intent": {"registered_parent": {"version_id": version}}, "phase": "preparing"}]),
                ([], [{"intent": {"model_version_id": version}, "phase": "accepted"}]),
            ):
                with patch("core.trainer.storage_resources._run_state", return_value=(runs, receipts)):
                    with self.assertRaisesRegex(ModelLakeError, "unregister_dependency"):
                        self.lake.unregister(version, revision=1)
            with patch("core.trainer.model_lake.capture_training", side_effect=ModelLakeError("training_source_unverified")):
                with self.assertRaisesRegex(ModelLakeError, "training_source_unverified"):
                    self.lake.unregister(version, revision=1)
            evidence = self.add_evidence(item, 0.4)
            self.lake.set_baseline(version, evidence, revision=2, replace=False, reason="Protect reference")
            with self.assertRaisesRegex(ModelLakeError, "unregister_ineligible"):
                self.lake.unregister(version, revision=3)
            self.assertEqual(self.lake.snapshot()["revision"], 3)

    def test_cleared_training_config_recovery_is_bound_to_original_bytes(self):
        from core.trainer import provider_dataset_publication as publication
        from core.trainer import storage_reclamation, training_run as domain, training_runtime as native
        from core.trainer import training_workspace as workspace, training_workspace_reclamation as cleanup
        from core.trainer.model_lake import ModelLakeError, _training_dataset_config
        from core.trainer.training_run_store import TrainingRunStore
        from core.trainer.training_verified_output import VerifiedRunOutput

        with self.capture(self.project, self.run_id, "best") as (source, _):
            plan = source["plan"]
        config = {"train": "train.txt", "val": "validation.txt", "names": ["crack"]}
        encoded = publication.canonical(config)
        digest = publication.digest(encoded)
        TrainingRunStore.initialize(project=self.project)
        destination = self.project.provider_dataset_destination()
        publication_id = "a" * 64
        dataset = publication.publish(destination, publication_id, provenance={
            "preparation_contract": "ultralytics-png-vectors-v1", "plan": plan,
            "class_order": [{"class_id": 0, "label": "crack"}],
        }, assets=(("data.yaml", encoded),), include_assets=False)
        execution = {"publication_id": publication_id, "manifest_sha256": publication.digest(dataset.manifest),
                     "plan": plan, "files": [["data.yaml", len(encoded), digest]]}

        with TemporaryDirectory() as temporary:
            home = Path(temporary)
            (home / "inputs").mkdir()
            (home / "artifacts").mkdir()
            (home / "inputs" / "data.yaml").write_bytes(encoded)
            (home / "artifacts" / "best.pt").write_bytes(self.data)
            with native._pin(home) as directory:
                owner = {"scope_id": self.project.scope_id, "store_id": source["store_id"],
                         "run_id": self.run_id, "launch_nonce": "00000000000040008000000000000003",
                         "controller_id": "00000000000040008000000000000004",
                         "request_sha256": "e" * 64, "identity": directory.identity}
                workspace._write(directory, "owner.json", domain._canonical(owner))
                run = {"run_id": self.run_id, "scope_id": owner["scope_id"], "store_id": owner["store_id"],
                       "revision": 7, "state": "SUCCEEDED", "execution_kind": domain.PROVIDER_KIND,
                       "launch": {"nonce": owner["launch_nonce"], "controller_id": owner["controller_id"]},
                       "executor_identity": {"request_sha256": owner["request_sha256"]},
                       "result": {"output_sha256": cleanup._digest(workspace.inventory(directory))}}
                output = VerifiedRunOutput(directory, workspace.inventory(directory))
                self.assertEqual(_training_dataset_config(self.project, output, execution), config)
                receipt, leaves = cleanup._capture(directory, run, preserve_weights=True)
                storage_reclamation._publish_marker(directory, cleanup.STARTED, receipt, pending=cleanup.PENDING)
                for path, *binding in leaves:
                    with cleanup._file_parent(directory, path) as (parent, name):
                        storage_reclamation._remove_asset(parent, name, *binding)
                storage_reclamation._publish_marker(directory, cleanup.COMPLETE, receipt, pending=cleanup.PENDING)
                proof = cleanup.proof(directory, run)
                output = VerifiedRunOutput(directory, proof[2], proof)
                self.assertEqual(_training_dataset_config(self.project, output, execution), config)
                self.assertFalse((home / "inputs" / "data.yaml").exists())
                with self.assertRaisesRegex(domain.TrainingRunError, "provider_output_invalid"):
                    _training_dataset_config(self.project, VerifiedRunOutput(directory, proof[2]), execution)
                for changed in (
                    {**execution, "manifest_sha256": "f" * 64},
                    {**execution, "files": [["data.yaml", len(encoded), "f" * 64]]},
                    {**execution, "publication_id": "b" * 64},
                ):
                    with self.subTest(changed=changed), self.assertRaisesRegex(ModelLakeError, "training_source_unverified"):
                        _training_dataset_config(self.project, output, changed)
                self.assertEqual((home / "artifacts" / "best.pt").read_bytes(), self.data)

    def test_concurrent_duplicate_creates_one_event(self):
        with patch("core.trainer.model_lake.capture_training", self.capture):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first, second = list(executor.map(lambda _: self.lake.register(self.run_id, "best"), range(2)))
        self.assertEqual(first, second)
        self.assertEqual(self.lake.snapshot()["revision"], 1)

    def test_changed_bytes_fail_before_registration(self):
        from core.trainer.model_lake import ModelLakeError
        self.digest = "3" * 64
        with self.assertRaises(ModelLakeError) as error:
            self.register()
        self.assertEqual(error.exception.code, "artifact_invalid")
        self.assertFalse(self.lake.snapshot()["versions"])
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.assertEqual(self.register()["source"]["sha256"], self.digest)

    def test_corrupted_artifact_fails_closed_after_reopening(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError
        item = self.register()
        path = self.lake.root / (self.digest + ".pt")
        path.write_bytes(b"x" * len(self.data))
        reopened = ModelLake(self.app.open_project(self.project.scope_id))
        self.assertEqual(reopened.snapshot()["versions"][item["id"]]["status"], "candidate")
        with self.assertRaises(ModelLakeError), reopened.checkpoint(item["id"]):
            self.fail("corrupted checkpoint opened")

    def test_registered_initialization_checks_scope_role_and_artifact_at_read(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError

        item = self.register()
        descriptor, data = self.lake.registered_initialization(item["id"], "best", contents=True)
        self.assertEqual((descriptor["project_scope"], descriptor["checkpoint_sha256"], data),
                         (self.project.scope_id, self.digest, self.data))
        with self.assertRaisesRegex(ModelLakeError, "checkpoint_role_unavailable"):
            self.lake.registered_initialization(item["id"], "last", contents=True)
        foreign_root = self.app.root.parent / "other-project"
        foreign_root.mkdir()
        foreign = ModelLake(self.app.register_project(foreign_root))
        with self.assertRaisesRegex(ModelLakeError, "version_not_found"):
            foreign.registered_initialization(item["id"], "best", contents=True)
        (self.lake.root / (self.digest + ".pt")).write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ModelLakeError, "artifact_invalid"):
            self.lake.registered_initialization(item["id"], "best", contents=True)

    def test_child_registration_requires_exact_parent_source_and_replays_parent_first(self):
        from core.trainer.model_lake import ModelLakeError
        from core.trainer.training_initialization import describe_parent
        from tests.core.trainer.test_training_plan import checkpoint_wire, rehash_plan

        parent = self.register()
        other = self.register("last")
        self.run_id = "00000000000040008000000000000003"
        self.data = b"child checkpoint"
        self.digest = hashlib.sha256(self.data).hexdigest()
        initialization = describe_parent(self.project.scope_id, parent)

        @contextmanager
        def capture(project, run_id, role):
            with self.capture(project, run_id, role) as (source, transfer):
                source["plan"] = rehash_plan({
                    **source["plan"], "initialization": initialization,
                    "checkpoint_identity": checkpoint_wire(parent["source"]["bytes"], parent["source"]["sha256"]),
                })
                yield source, transfer

        with patch("core.trainer.model_lake.capture_training", capture):
            exact = initialization.copy()
            initialization["source_plan_digest"] = "9" * 64
            with self.assertRaisesRegex(ModelLakeError, "training_source_unverified"):
                self.lake.register(self.run_id, "best")
            initialization.update(exact)
            child = self.lake.register(self.run_id, "best")
            self.assertEqual(child["parent"], parent["id"])
        state = self.lake.snapshot()
        self.assertEqual(state["versions"][child["id"]]["status"], "candidate")
        self.assertIsNone(state["active"])
        self.assertNotEqual(child["parent"], other["id"])
        with self.lake._locked() as directory:
            ordered = self.lake._read(directory)
            ordered["events"][0]["version_id"], ordered["events"][-1]["version_id"] = (
                ordered["events"][-1]["version_id"], ordered["events"][0]["version_id"])
            self.lake._write_registry(directory, ordered)
        with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
            self.lake.snapshot()

    def test_registered_output_proof_requires_the_exact_parent_and_changed_parameters(self):
        from core.trainer.training_initialization import describe_parent, validate_parent_output
        from core.trainer.training_run import TrainingRunError

        parent = describe_parent(self.project.scope_id, self.register())
        proof = {"version_id": parent["version_id"], "sha256": parent["checkpoint_sha256"],
                 "parameters_verified": 42, "parameters_changed": 36}
        validate_parent_output(parent, proof)
        for changes in ({"version_id": "8" * 64}, {"sha256": "9" * 64},
                        {"parameters_changed": 0}, {"parameters_changed": 43}):
            with self.subTest(changes=changes), self.assertRaises(TrainingRunError):
                validate_parent_output(parent, {**proof, **changes})

    def test_linked_retry_refuses_replaced_parent_descriptor_with_equal_bytes(self):
        from gui.web.backend.schemas import TrainerStartRequest

        from core.trainer.training_initialization import describe_parent
        from gui.web.backend.services import training_submissions
        from tests.core.trainer.test_training_plan import checkpoint_wire, rehash_plan

        item = self.register()
        parent = describe_parent(self.project.scope_id, item)
        original = rehash_plan({
            **item["source"]["plan"], "initialization": parent,
            "checkpoint_identity": checkpoint_wire(len(self.data), self.digest),
        })
        body = TrainerStartRequest(
            project_scope=self.project.scope_id, submission_id="11111111111141118111111111111111",
            snapshot_id=original["snapshot_id"], model="yolov8n.pt", device="cpu",
            profile=training_submissions.TRUSTED, workload="smoke", epochs=1, batch_size=2, training_seed=1,
            split={"kind": "explicit", "policy_version": 1,
                   "train_member_ids": original["split_plan"]["train_member_ids"],
                   "validation_member_ids": original["split_plan"]["validation_member_ids"]},
            registered_parent={"version_id": item["id"], "role": "best"})
        with patch.object(training_submissions, "capabilities", return_value={"profiles": {body.profile: ["cpu"]}}):
            with patch.object(type(self.lake), "registered_initialization",
                              return_value=({**parent, "source_plan_digest": "9" * 64}, self.data)):
                with self.assertRaisesRegex(training_submissions.SubmissionError, "retry_initialization_changed"):
                    training_submissions._plan_and_request(self.project, body, original={"plan": original})

    def test_baseline_and_active_are_independent_and_rollback_uses_history(self):
        from core.trainer.model_lake import ModelLakeError
        baseline = self.register()
        candidate = self.register("last")
        baseline_evidence = self.add_evidence(baseline, 0.3)
        candidate_evidence = self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], baseline_evidence, revision=4, replace=False, reason="Initial reference")
        self.assertIsNone(self.lake.snapshot()["active"])
        self.lake.select(baseline["id"], revision=5, reason="Select baseline")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize",
                               "minimum": 0.1, "required": True}], revision=6)
        assessment = self.lake.assess(candidate["id"], candidate_evidence, revision=7)
        self.assertTrue(assessment["eligible"])
        with self.assertRaises(ModelLakeError) as error:
            self.lake.promote(candidate["id"], assessment["id"], revision=7, reason="Stale request")
        self.assertEqual(error.exception.code, "stale_revision")
        self.lake.promote(candidate["id"], assessment["id"], revision=8, reason="Policy passed")
        self.assertEqual(self.lake.snapshot()["active"], candidate["id"])
        self.lake.rollback(None, revision=9, reason="Restore annotation model")
        state = self.lake.snapshot()
        self.assertEqual(state["active"], baseline["id"])
        self.assertEqual(state["baseline"]["version_id"], baseline["id"])
        self.assertEqual(state["events"][-1]["previous_active"], candidate["id"])

    def evidence_record(self, item, score, *, cpu_policy=None, platform="linux"):
        from core.trainer.evaluation import DEFAULT_SETTINGS
        from core.trainer.model_lake_evidence import replay
        from core.trainer.model_lake_science import _projection
        from core.trainer.training_run import PROVIDER_KIND, _canonical
        from core.trainer.training_capacity import PRODUCTION_STAGING_INODES, production_envelope, scientific_roles
        import uuid

        source = item["source"]
        member, = source["plan"]["split_plan"]["validation_member_ids"]
        run_id = uuid.uuid4().hex
        intent = {"schema_version": 1, "source_run_id": source["run_id"], "dataset": "training_validation",
                  "source_output_sha256": source["output_sha256"], "checkpoint_role": source["role"],
                  "checkpoint_bytes": source["bytes"], "checkpoint_sha256": source["sha256"],
                  "settings": DEFAULT_SETTINGS.copy()}
        assets = {"data.yaml": _canonical({"names": source["classes"], "train": "train.txt", "val": "validation.txt"}),
                  "validation.txt": f"./{member}.png\n".encode(),
                  member + ".txt": b"0 0.5 0.5 0.5 0.5\n", member + ".png": b"sealed-image",
                  "yolov8n.pt": (self.lake.root / (source["sha256"] + ".pt")).read_bytes()}
        rows = lambda values: [[key, len(data), hashlib.sha256(data).hexdigest()]
                               for key, data in sorted(values.items())]
        execution = {key: source[key] for key in ("plan", "publication_id", "manifest_sha256", "software", "recipe_profile")}
        envelope = production_envelope("yolov8n.pt")
        ceilings = scientific_roles(envelope.checkpoint)
        roles = {key: ceilings[key] for key in ("metrics", "summary")}
        execution.update(schema_version=1, kind=PROVIDER_KIND, evaluation=intent, files=rows(assets),
                         model={"resource_name": "yolov8n.pt", "checkpoint_input": "yolov8n.pt"},
                         recipe=source["plan"]["training_config"],
                         producer_staging={"schema_version": 1, "capacity_bytes": envelope.staging,
                                           "inode_limit": PRODUCTION_STAGING_INODES},
                         artifact_policy={"schema_version": 4, "roles": roles, "aggregate_bytes": sum(roles.values()),
                                          "max_artifacts": len(roles), "required_roles": sorted(roles),
                                          "checkpoint_selection": "none", "binding": {
                                              "plan_digest": source["plan"]["plan_digest"],
                                              "publication_id": source["publication_id"],
                                              "manifest_sha256": source["manifest_sha256"],
                                              "checkpoint_sha256": source["sha256"]}})
        if cpu_policy is not None:
            execution["cpu_policy"] = cpu_policy
        request = hashlib.sha256(_canonical(execution)).hexdigest()
        owner = {"scope_id": self.project.scope_id, "store_id": source["store_id"],
                 "run_id": run_id, "request_sha256": request}
        scores = {name: score for name in ("map50", "map50_95", "precision", "recall")}
        metrics = {"schema_version": 1, "images": 1, "instances": 1, "duration_ms": 1, "box": scores,
                   "mask": None, "classes": [{"class_id": 0, "instances": 1, "box": scores, "mask": None}]}
        values = {"owner.json": _canonical(owner),
                  "artifacts/summary.json": _canonical({"schema_version": 1, "evaluation": intent}),
                  "artifacts/metrics.jsonl": _canonical(metrics) + b"\n",
                  **{"inputs/" + key: value for key, value in assets.items()}}
        inventory = rows(values)
        output = hashlib.sha256(_canonical(inventory)).hexdigest()
        when = "2026-12-03T00:00:00.000000Z"
        run = {**owner, "created_at": when, "started_at": when, "finished_at": when, "state": "SUCCEEDED",
               "exit_code": 0, "platform": platform, "output_sha256": output}
        proof = {"schema_version": 1, "run": run, "execution": execution, "inventory": inventory,
                 "files": {key: value.hex() for key, value in values.items() if not key.endswith((".png", ".pt"))}}
        return _projection(proof, replay(proof, source, item["id"], self.project.scope_id, output))

    def test_strict_cpu_policy_is_retained_and_bound_to_the_request(self):
        from copy import deepcopy
        from core.trainer.model_lake import ModelLakeError
        from core.trainer.model_lake_evidence import _hash, replay
        from core.trainer.training_cpu_policy import cpu_policy

        item = self.register()
        policy = cpu_policy()
        record = self.evidence_record(item, .4, cpu_policy=policy)
        self.assertEqual(record["result"]["provenance"]["cpu_policy"], policy)
        self.assertNotIn("cpu_policy", self.evidence_record(item, .4)["result"]["provenance"])
        for value in ({**policy, "framework_threads": 2}, {"schema_version": 1}, []):
            with self.subTest(value=value), self.assertRaisesRegex(ModelLakeError, "evaluation_evidence_invalid"):
                self.evidence_record(item, .4, cpu_policy=value)
        with self.assertRaisesRegex(ModelLakeError, "evaluation_evidence_invalid"):
            self.evidence_record(item, .4, cpu_policy=policy, platform="windows")
        for overwrite_request in (False, True):
            modified = deepcopy(record["proof"])
            del modified["execution"]["cpu_policy"]
            if overwrite_request:
                modified["run"]["request_sha256"] = _hash(modified["execution"])
            with self.assertRaisesRegex(ModelLakeError, "evaluation_evidence_invalid"):
                replay(modified, item["source"], item["id"], self.project.scope_id, modified["run"]["output_sha256"])

    def add_evidence(self, item, score):
        record = self.evidence_record(item, score)
        with patch("core.trainer.model_lake_science.evidence", return_value=record):
            return self.lake.attach(item["id"], record["result"]["run_id"], revision=self.lake.snapshot()["revision"])

    def test_inference_descriptor_comes_from_registered_semantic_identity(self):
        from gui.web.backend.services.model_lake_inference import descriptor_for
        from models.ultralytics.train.model_support import create_ultralytics_model_identity

        for family, label in (("yolov8", "YOLOv8"), ("yolo11", "YOLO11"), ("yolo26", "YOLO26")):
            for head, suffix in (("detect", ""), ("instance_segment", " Segmentation")):
                model = create_ultralytics_model_identity(model_family=family, model_scale="s", architecture_head=head)
                entry = {"source": {"plan": {"model_identity": model.to_dict()}}}
                descriptor, target = descriptor_for(entry)
                self.assertEqual(descriptor.name, label + suffix)
                self.assertEqual(target.model_identity.model_scale, "s")

    def test_explicit_capacity_and_interrupted_transfer_recovery(self):
        from core.trainer.model_lake import ModelLakeError
        with patch("core.trainer.model_lake.MAX_PROJECT_BYTES", len(self.data) - 1):
            with self.assertRaises(ModelLakeError) as error:
                self.register()
        self.assertEqual(error.exception.code, "artifact_capacity")
        writer = self.write

        def interrupted(directory, name):
            writer(directory, name)
            raise RuntimeError("interrupted")

        with patch.object(self, "write", interrupted), self.assertRaisesRegex(RuntimeError, "^interrupted$"):
            self.register()
        self.assertEqual(self.lake.snapshot()["capacity"]["pending_bytes"], 0)
        self.assertFalse(self.lake.snapshot()["versions"])
        self.assertEqual(self.register()["source"]["sha256"], self.digest)

    def test_hardlinked_checkpoint_is_refused(self):
        import os
        from core.trainer.model_lake import ModelLakeError
        item = self.register()
        target = self.lake.root / (self.digest + ".pt")
        os.link(target, self.lake.root.parent / "linked.pt")
        with self.assertRaises(ModelLakeError):
            with self.lake.checkpoint(item["id"]):
                self.fail("hardlinked checkpoint opened")

    def test_copied_registry_cannot_authorize_another_project(self):
        import shutil
        from core.trainer.model_lake import ModelLake, ModelLakeError
        self.register()
        source = self.project.project_root.with_name("second-project")
        source.mkdir()
        other = ModelLake(self.app.register_project(source))
        shutil.copytree(self.lake.root, other.root)
        with self.assertRaises(ModelLakeError) as error:
            other.snapshot()
        self.assertEqual(error.exception.code, "registry_invalid")

    def test_malformed_registry_does_not_reset_selection(self):
        from core.trainer.model_lake import ModelLakeError
        self.register()
        (self.lake.root / "registry.json").write_text('{"registry": {}, "registry": {}}', encoding="utf-8")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.snapshot()
        self.assertEqual(error.exception.code, "registry_invalid")

    def test_concurrent_rejections_compare_and_swap(self):
        from core.trainer.model_lake import ModelLakeError
        best, last = self.register(), self.register("last")
        def reject(item):
            try:
                self.lake.reject(item["id"], revision=2, reason="Reviewed")
                return "accepted"
            except ModelLakeError as error:
                return error.code
        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(reject, (best, last)))
        self.assertCountEqual(outcomes, ("accepted", "stale_revision"))
        self.assertEqual(self.lake.snapshot()["revision"], 3)

    def test_artifact_path_links_are_rejected_after_registration(self):
        import os
        from core.trainer.model_lake import ModelLakeError
        item = self.register()
        artifact = self.lake.root / (self.digest + ".pt")
        outside = self.lake.root.parent / "outside.pt"
        artifact.rename(outside)
        try:
            os.symlink(outside, artifact)
        except OSError as error:
            self.skipTest(f"Symlink creation unavailable: {error.winerror if os.name == 'nt' else error.errno}")
        with self.assertRaises(ModelLakeError):
            with self.lake.checkpoint(item["id"]):
                self.fail("symlink was followed")
        self.assertEqual(outside.read_bytes(), self.data)

    def test_failed_runtime_request_keeps_the_loaded_identity(self):
        from gui.web.backend.services.model_lake_inference import _load_failed, runtime
        from gui.web.backend.session import SessionState
        session = SessionState()
        previous = {"model_version_id": "previous", "checkpoint_sha256": self.digest}
        previous["model"] = "YOLOv8"
        session.set_ai_runner(object(), previous)
        attempt = session.begin_ai_attempt({"model_version_id": "requested", "model": "YOLO11"})
        _load_failed(session, "stale-attempt", "artifact_invalid")
        self.assertTrue(runtime(session)["loading"])
        _load_failed(session, attempt, "artifact_invalid")
        status = runtime(session)
        self.assertFalse(status["loading"])
        self.assertEqual(status["version_id"], "previous")
        self.assertEqual(status["error"], "artifact_invalid")
        self.assertEqual(session.ai_config, previous)

    def test_baseline_replacement_invalidates_assessment_and_active_rejection_is_refused(self):
        from core.trainer.model_lake import ModelLakeError
        baseline, candidate = self.register(), self.register("last")
        baseline_evidence = self.add_evidence(baseline, 0.3)
        candidate_evidence = self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], baseline_evidence, revision=4, replace=False, reason="Initial")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.set_baseline(candidate["id"], candidate_evidence, revision=5, replace=False, reason="Initial")
        self.assertEqual(error.exception.code, "baseline_state_changed")
        self.lake.select(baseline["id"], revision=5, reason="Selected")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.reject(baseline["id"], revision=6, reason="Invalid")
        self.assertEqual(error.exception.code, "rejection_ineligible")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}],
                             revision=6)
        assessment = self.lake.assess(candidate["id"], candidate_evidence, revision=7)
        self.lake.set_baseline(candidate["id"], candidate_evidence, revision=8, replace=True, reason="New reference")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.promote(candidate["id"], assessment["id"], revision=9, reason="Stale")
        self.assertEqual(error.exception.code, "stale_assessment")
        self.assertEqual(self.lake.snapshot()["active"], baseline["id"])

    def test_rejected_candidate_cannot_be_loaded_or_rolled_back(self):
        from core.trainer.model_lake import ModelLakeError
        model = self.register()
        self.lake.reject(model["id"], revision=1, reason="Rejected")
        with self.assertRaises(ModelLakeError) as error:
            with self.lake.checkpoint(model["id"]):
                self.fail("rejected checkpoint opened")
        self.assertEqual(error.exception.code, "version_rejected")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.rollback(model["id"], revision=2, reason="Invalid rollback")
        self.assertEqual(error.exception.code, "rollback_ineligible")

    def test_corrupted_rollback_leaves_selection_at_previous_revision(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError
        baseline = self.register()
        self.data = b"second-model"
        self.digest = hashlib.sha256(self.data).hexdigest()
        candidate = self.register("last")
        baseline_evidence = self.add_evidence(baseline, 0.3)
        candidate_evidence = self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], baseline_evidence, revision=4, replace=False, reason="Initial")
        self.lake.select(baseline["id"], revision=5, reason="Selected")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}],
                             revision=6)
        assessment = self.lake.assess(candidate["id"], candidate_evidence, revision=7)
        self.lake.promote(candidate["id"], assessment["id"], revision=8, reason="Qualified")
        raw = self.lake.root / (baseline["source"]["sha256"] + ".pt")
        raw.write_bytes(b"corrupted")
        reopened = ModelLake(self.app.open_project(self.project.scope_id))
        with self.assertRaises(ModelLakeError) as error:
            reopened.rollback(None, revision=9, reason="Restore")
        self.assertEqual(error.exception.code, "artifact_invalid")
        state = reopened.snapshot()
        self.assertEqual((state["active"], state["revision"]), (candidate["id"], 9))

    def test_incomplete_checksummed_registry_fails_closed(self):
        from core.trainer.model_lake import ModelLakeError
        item = self.register()
        with self.lake._locked() as directory:
            state = self.lake._read(directory)
            del state["versions"][item["id"]]["evaluations"]
            self.lake._write_registry(directory, state)
        with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
            self.lake.snapshot()

    def comparison_fixture(self, *, scores=(0.80, 0.10)):
        baseline, candidate = self.register(), self.register("last")
        first = self.add_evidence(baseline, scores[0])
        second = self.add_evidence(candidate, scores[1])
        self.lake.set_baseline(baseline["id"], first, revision=4, replace=False, reason="Initial")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True},
                              {"metric": "pixel.micro.iou", "direction": "maximize", "minimum": 0.0, "required": False}],
                             revision=5)
        return candidate["id"], second

    def test_contradictory_scientific_projection_cannot_authorize_assessment_or_promotion(self):
        import copy
        from core.trainer.model_lake import ModelLake, ModelLakeError

        candidate, evidence_id = self.comparison_fixture()
        reopened = ModelLake(self.app.open_project(self.project.scope_id))
        self.assertEqual(reopened.attach(candidate, reopened.get(candidate)["evaluations"][evidence_id]["result"]["run_id"],
                                         revision=6), evidence_id)
        assessment = reopened.assess(candidate, evidence_id, revision=6)
        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["outcomes"][0]["improvement"], -0.7)
        self.assertEqual(assessment["outcomes"][1]["outcome"], "unavailable")
        with self.assertRaisesRegex(ModelLakeError, "promotion_ineligible"):
            reopened.promote(candidate, assessment["id"], revision=7, reason="Policy refusal")

        def changed(value, key, new):
            value[key] = new

        cases = {
            "contradictory observation": lambda e: changed(e["observations"], "box.map50", 0.90),
            "missing required observation": lambda e: e["observations"].pop("box.map50"),
            "aggregate metric": lambda e: changed(e["result"]["metrics"]["box"], "map50", 0.90),
            "checkpoint digest": lambda e: changed(e["result"]["evaluation"], "checkpoint_sha256", "a" * 64),
            "evaluation identity": lambda e: changed(e["result"], "run_id", self.run_id),
            "membership": lambda e: changed(e["contract"]["population"], "member_ids", ["a" * 64]),
            "annotations": lambda e: e["contract"]["annotations"].clear(),
            "classes": lambda e: changed(e["contract"]["population"], "labels", ["other"]),
            "settings": lambda e: changed(e["contract"]["settings"], "image_size", 320),
            "geometry": lambda e: changed(e["contract"], "geometry", "other"),
            "metric schema": lambda e: changed(e["contract"], "metric_schema", 999),
            "pixel aggregate": lambda e: changed(e["observations"], "pixel.micro.iou", 0.1),
        }
        original = reopened.snapshot()
        del original["capacity"]
        try:
            for name, mutate in cases.items():
                with self.subTest(name=name):
                    state = copy.deepcopy(original)
                    mutate(state["versions"][candidate]["evaluations"][evidence_id])
                    with self.lake._locked() as directory:
                        self.lake._write_registry(directory, state)
                    with self.assertRaisesRegex(ModelLakeError, "evaluation_evidence_invalid"):
                        reopened.assess(candidate, evidence_id, revision=7)
                    with self.assertRaisesRegex(ModelLakeError, "evaluation_evidence_invalid"):
                        reopened.promote(candidate, assessment["id"], revision=7, reason="Policy refusal")
        finally:
            with self.lake._locked() as directory:
                self.lake._write_registry(directory, original)
        self.assertEqual(reopened.snapshot()["revision"], 7)

    def test_unknown_import_ancestry_blocks_legacy_promotion(self):
        candidate, evaluation = self.comparison_fixture(scores=(.3, .5))
        state = self.lake.snapshot()
        self.assertTrue(self.lake._comparison(None, state, candidate, evaluation)["eligible"])
        state["versions"][candidate]["source"]["plan"]["initialization"] = {
            "kind": "imported_safetensors", "version_id": "a" * 64}
        self.assertFalse(self.lake._comparison(None, state, candidate, evaluation)["eligible"])

    def test_checksummed_nested_state_is_validated_against_events(self):
        import copy
        from core.trainer.model_lake import ModelLakeError

        candidate, evaluation = self.comparison_fixture(scores=(.3, .5))
        assessment = self.lake.assess(candidate, evaluation, revision=6)
        original = self.lake.snapshot()
        del original["capacity"]
        cases = {
            "missing source field": lambda state: state["versions"][candidate]["source"].pop("device"),
            "unknown source field": lambda state: state["versions"][candidate]["source"].update(extra=1),
            "invalid type": lambda state: state["versions"][candidate].update(name=1),
            "plan identity": lambda state: state["versions"][candidate]["source"]["plan"].update(plan_id="a"*64),
            "role": lambda state: state["versions"][candidate]["source"].update(role="checkpoint"),
            "digest": lambda state: state["versions"][candidate]["source"].update(sha256="invalid"),
            "evidence key": lambda state: state["versions"][candidate]["evaluations"].update(
                {"invalid": state["versions"][candidate]["evaluations"].pop(evaluation)}),
            "policy digest": lambda state: state["policy"].update(id="a"*64),
            "required semantics": lambda state: state["events"][5]["policy"]["rules"][0].update(required=False),
            "event action": lambda state: state["events"][0].update(action="unknown"),
            "missing field": lambda state: state["events"][0].pop("version_id"),
            "event revision": lambda state: state["events"][0].update(revision=2),
            "baseline reference": lambda state: state["baseline"].update(evaluation_id="a"*64),
            "active status": lambda state: state["versions"][candidate].update(status="active"),
            "multiple active": lambda state: [version.update(status="active") for version in state["versions"].values()],
            "rollback history": lambda state: state["events"].append({"action": "rollback", "revision": 8,
                "version_id": candidate, "previous_active": None, "reason": "Forged", "at": state["events"][-1]["at"]}),
            "assessment digest": lambda state: state["events"][-1]["assessment"].update(id="a"*64),
            "active pointer": lambda state: state.update(active=candidate),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                state = copy.deepcopy(original)
                mutate(state)
                state["revision"] = len(state["events"])
                with self.lake._locked() as directory:
                    self.lake._write_registry(directory, state)
                with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
                    self.lake.promote(candidate, assessment["id"], revision=7, reason="Refuse invalid registry")
        with self.lake._locked() as directory:
            self.lake._write_registry(directory, original)
        with patch("core.trainer.model_lake.MAX_REGISTRY_BYTES", 100):
            with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
                self.lake.snapshot()
        self.assertEqual(self.lake.snapshot()["revision"], 7)

    def test_assessment_requires_capacity_for_its_promotion(self):
        from core.trainer.model_lake import ModelLakeError
        candidate, evaluation = self.comparison_fixture(scores=(.3, .5))
        with patch("core.trainer.model_lake.MAX_EVENTS", 7):
            with self.assertRaisesRegex(ModelLakeError, "promotion_capacity"):
                self.lake.assess(candidate, evaluation, revision=6)
            self.assertEqual(self.lake.snapshot()["capacity"]["revisions_remaining"], 1)
        assessment = self.lake.assess(candidate, evaluation, revision=6)
        self.lake.promote(candidate, assessment["id"], revision=7, reason="Capacity available")
        self.assertEqual(self.lake.snapshot()["active"], candidate)

    def test_interrupted_publication_accounts_for_artifact_and_recovers_on_retry(self):
        original = self.lake._write_registry

        def interrupt(directory, state):
            if state["revision"]:
                raise RuntimeError("interrupted registry replacement")
            return original(directory, state)

        with patch.object(self.lake, "_write_registry", interrupt), self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.register()
        snapshot = self.lake.snapshot()
        self.assertEqual(snapshot["revision"], 0)
        self.assertEqual(snapshot["capacity"]["orphan_artifact_bytes"], len(self.data))
        self.register()
        snapshot = self.lake.snapshot()
        self.assertEqual(snapshot["revision"], 1)
        self.assertEqual(snapshot["capacity"]["orphan_artifact_bytes"], 0)
        self.assertEqual(snapshot["capacity"]["artifact_bytes"], len(self.data))

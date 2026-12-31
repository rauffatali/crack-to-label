import hashlib
import json
from unittest import TestCase
from unittest.mock import patch

from core.storage import StorageError
from core.trainer.model_lake import ModelLake, ModelLakeError, canonical_json
from core.trainer.training_initialization import version_identity
from tests.core.trainer import test_model_lake as legacy


def tensor_file(shape=None, dtype="F32", offsets=None):
    entry = {"shape": [1] if shape is None else shape, "dtype": dtype, "data_offsets": offsets or [0, 4]}
    header = json.dumps({"model.0.conv.weight": entry}).encode()
    return len(header).to_bytes(8, "little") + header + bytes(4)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class IntakeTests(TestCase):
    def setUp(self):
        self.fixture = legacy.ModelLakeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.lake = self.fixture.lake
        self.data = tensor_file()

    def stage(self, data=None, name="road", revision=0):
        data = self.data if data is None else data
        return self.lake.stage_weights(data, sha(data), name=name, revision=revision)

    def test_v1_history_and_golden_identity(self):
        blob = b"inert fixture"
        self.assertEqual(version_identity(sha(b"A"), "00000000-0000-4000-8000-000000000001",
                                          "best", sha(b"B"), len(blob), sha(blob)),
                         "98d2d1526c3ebf1a9b0fd6f75da4e06fe199cdbc706ce89e9a9cadb9af2381e1")
        candidate, evidence = self.fixture.comparison_fixture()
        report = self.lake.assess(candidate, evidence, revision=6)
        self.assertEqual(report["comparability"]["classification"], "strict")
        old = self.lake.snapshot()
        self.stage(revision=7)
        reopened = ModelLake(self.fixture.project).snapshot()
        self.assertEqual(reopened["schema_version"], 2)
        for key in ("baseline", "active", "policy", "versions"):
            self.assertEqual(canonical_json(old[key]), canonical_json(reopened[key]))
        self.assertEqual(canonical_json(old["events"]), canonical_json(reopened["events"][:7]))
        self.assertFalse(self.lake.prospective(candidate, evidence)["eligible"])

    def test_no_execution_or_duplicate_on_retry(self):
        item = self.stage()
        self.assertEqual(self.stage(), item)
        self.assertEqual(self.lake.snapshot()["revision"], 1)
        self.assertEqual(item["origin"]["kind"], "imported")
        with self.assertRaises(ModelLakeError):
            with self.lake.checkpoint(item["id"]):
                self.fail()
        self.assertNotEqual(item["id"], self.stage(name="different", revision=1)["id"])
        self.assertEqual(self.lake.snapshot()["capacity"]["artifact_count"], 1)
        self.assertEqual(self.lake.snapshot()["capacity"]["orphan_artifact_bytes"], 0)

    def test_malformed_and_stale(self):
        for data in (b"PK\x03\x04", b"", tensor_file([True]), tensor_file([2]),
                     tensor_file(dtype="BAD"), tensor_file(offsets=[1, 5]), self.data + b"x"):
            with self.subTest(data=data), self.assertRaises(ModelLakeError):
                self.stage(data)
        with self.assertRaises(ModelLakeError):
            self.lake.stage_weights(self.data, "a"*64, revision=0, name="x")
        with self.assertRaises(ModelLakeError):
            self.stage(revision=1)
        self.assertEqual(self.lake.snapshot()["revision"], 0)

    def test_verify_on_demand_rejects_replaced_bytes(self):
        item = self.stage()
        self.assertEqual(self.lake.verify_intake(item["id"], revision=1), item)
        with self.assertRaises(ModelLakeError):
            self.lake.verify_intake(item["id"], revision=0)
        artifact = self.lake.root / (sha(self.data) + ".safetensors")
        artifact.write_bytes(bytes(len(self.data)))
        with self.assertRaises(ModelLakeError):
            self.lake.verify_intake(item["id"], revision=1)

    def test_interruption_and_substitution(self):
        with patch.object(self.lake, "_commit", side_effect=OSError), self.assertRaises(StorageError) as failure:
            self.stage()
        self.assertEqual(failure.exception.code, "storage_unavailable")
        self.assertEqual(self.lake.snapshot()["capacity"]["orphan_artifact_bytes"], len(self.data))
        self.stage()
        artifact = self.lake.root / (sha(self.data) + ".safetensors")
        artifact.write_bytes(bytes(len(self.data)))
        with self.assertRaises(ModelLakeError):
            self.stage()

    def test_v2_rejects_unknown_events_claims_and_schema(self):
        import copy
        key = self.stage()["id"]
        original = self.lake.snapshot()
        original.pop("capacity")
        for mutation in (lambda s: s.update(schema_version=3),
                         lambda s: s.update(schema_version=1),
                         lambda s: s["events"][0].update(action="activate_import"),
                         lambda s: s["intake"][key].update(name="other"),
                         lambda s: s["intake"][key]["origin"].update(trusted=True),
                         lambda s: s.update(active=key)):
            state = copy.deepcopy(original)
            mutation(state)
            with self.lake._locked() as directory:
                self.lake._write_registry(directory, state)
            with self.assertRaisesRegex(ModelLakeError, "registry_invalid"):
                self.lake.snapshot()

    def test_capacity_rejected_before_publication(self):
        with patch("core.trainer.model_lake.MAX_REGISTRY_BYTES", 512):
            with self.assertRaisesRegex(ModelLakeError, "registry_capacity"):
                self.stage()
        self.assertEqual(self.lake.snapshot()["capacity"]["artifact_bytes"], 0)

    def test_hardlinked_intake_and_path_input_rejected(self):
        import os
        with self.assertRaises(ModelLakeError):
            self.lake.stage_weights("../file", sha(self.data), name="x", revision=0)
        self.stage()
        file = self.lake.root / (sha(self.data) + ".safetensors")
        os.link(file, self.fixture.project.project_root / "alias")
        with self.assertRaises((StorageError, ModelLakeError)):
            self.stage()

    def test_tensor_transfer_preserves_chain_and_rejects_cycles(self):
        import copy
        from core.trainer.model_intake import validate
        original = self.stage()
        def destination(name):
            root = self.fixture.project.project_root.parent / name
            root.mkdir()
            return ModelLake(self.fixture.app.register_project(root))

        second, third = destination("second"), destination("third")
        def copy_to(target, source, item):
            return target.transfer(source, item["id"], item["sha256"], source_revision=1, revision=0)

        first = copy_to(second, self.lake, original)
        self.assertEqual(copy_to(second, self.lake, original), first)
        last = copy_to(third, second, first)
        self.assertEqual(last["origin"]["source"]["origin"]["source"], original)
        self.assertEqual(third.verify_intake(last["id"], revision=1), last)
        self.assertEqual(ModelLake(third.project).snapshot()["intake"][last["id"]], last)
        with self.assertRaises(ModelLakeError):
            copy_to(self.lake, third, last)
        altered = copy.deepcopy(last)
        altered["origin"]["source"]["origin"]["source"]["name"] = "substitution"
        with self.assertRaises(ModelLakeError):
            validate(third.project.scope_id, altered)
        with self.assertRaises(ModelLakeError):
            second.transfer(self.lake, original["id"], "0"*64, source_revision=1, revision=1)

    def test_cross_scope_registered_transfer(self):
        source = self.fixture.register()
        root = self.fixture.project.project_root.parent / "other"
        root.mkdir()
        target = ModelLake(self.fixture.app.register_project(root))
        def transfer():
            return target.transfer(self.lake, source["id"], self.fixture.digest, source_revision=1, revision=0)
        row = transfer()
        self.assertEqual(transfer(), row)
        self.assertEqual(row["origin"]["source_scope"], self.fixture.project.scope_id)
        self.assertEqual(row["origin"]["source_version"], source["id"])
        self.assertEqual(target.snapshot()["versions"], {})
        self.assertEqual(target.snapshot()["intake"][row["id"]], row)
        self.assertEqual(self.lake.snapshot()["revision"], 1)

    def test_converted_registered_anchor_retains_known_upstream_conflicts(self):
        from tests.models.ultralytics.train.test_checkpoint_tensors import archive, dictionary, tensor
        from models.ultralytics.train.tensor_weights import graph_spec
        from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets
        from core.trainer import model_exposure
        self.fixture.data=archive(dictionary(("model.0.weight",tensor())))
        self.fixture.digest=sha(self.fixture.data)
        registered=self.fixture.register()
        root=self.fixture.project.project_root.parent/"upstream-target"
        root.mkdir()
        target=ModelLake(self.fixture.app.register_project(root))
        copied=target.transfer(self.lake,registered["id"],self.fixture.digest,source_revision=1,revision=0)
        model=next(m for m in enumerate_ultralytics_model_targets() if graph_spec(m.model_digest).resource=="yolov8n.pt")
        anchor=target.convert_weights(copied["id"],model.model_digest,["crack"],revision=1)
        source=registered["source"]
        training=set(source["train_images"].values())
        validation=set(source["plan"]["split_plan"]["validation_member_ids"])
        checks=model_exposure.upstream_conflicts(anchor,{"f"*64},training)
        self.assertEqual(checks,("conflict",["upstream_training_overlap"]))
        self.assertEqual(model_exposure.upstream_conflicts(anchor,validation,{"f"*64}),
                         ("conflict",["upstream_validation_overlap"]))
        self.assertEqual(model_exposure.upstream_conflicts(anchor,{"f"*64},{"f"*64}),("partial_recorded",[]))
        # Replay reads the same immutable provenance without source files.
        reopened=ModelLake(target.project).snapshot()["intake"][anchor["id"]]
        self.assertEqual(model_exposure.upstream_conflicts(reopened,{"f"*64},training),checks)

    def _resumed_transfer_fixture(self, *, interrupted=False):
        """Real registry/transfer custody; substitute only retained run/publication reads."""
        import copy
        import uuid
        from contextlib import contextmanager
        from types import SimpleNamespace
        from core.trainer import training_run as domain
        from core.trainer.training_initialization import describe_parent
        from tests.core.trainer.test_training_plan import checkpoint_wire, rehash_plan, rehash_split
        from tests.core.trainer.test_training_continuation import continuation_plan
        from tests.models.ultralytics.train.test_checkpoint_tensors import archive, dictionary, tensor

        self.fixture.data = archive(dictionary(("model.0.weight", tensor())))
        self.fixture.digest = sha(self.fixture.data)
        ancestor = self.fixture.register()
        self.fixture.project.trainer_root.mkdir()
        scope = self.fixture.project.scope_id
        a = ancestor["source"]
        b = copy.deepcopy(a["plan"])
        b["split_plan"] = rehash_split({**b["split_plan"],
            "train_member_ids": sorted(sha(("phase-train-" + str(i)).encode()) for i in range(4)),
            "validation_member_ids": [sha(b"phase-validation")]})
        b["initialization"] = describe_parent(scope, ancestor)
        b["checkpoint_identity"] = checkpoint_wire(a["bytes"], a["sha256"])
        if interrupted:
            b["training_config"]["epochs"] = 2
        b = rehash_plan(b)
        train = {m: sha(m.encode()) for m in b["split_plan"]["train_member_ids"]}
        val = {m: sha(m.encode()) for m in b["split_plan"]["validation_member_ids"]}
        manifest = canonical_json({"files": [{"name": m + ".png", "sha256": h}
                                            for m, h in {**train, **val}.items()]})
        resume = {**continuation_plan()["initialization"],
                  "project_scope": scope, "source_run_id": uuid.uuid4().hex,
                  "source_store_id": a["store_id"], "source_plan_digest": b["plan_digest"],
                  "snapshot_id": b["snapshot_id"], "split_plan_digest": b["split_plan"]["split_plan_digest"],
                  "model_digest": b["model_identity"]["model_digest"], "source_epoch": 1,
                  "checkpoint_bytes": b["checkpoint_identity"]["byte_count"],
                  "checkpoint_sha256": b["checkpoint_identity"]["sha256"],
                  "manifest_sha256": sha(manifest)}
        record = {"run_id": resume["source_run_id"], "state": "SUCCEEDED",
                  "execution_kind": domain.PROVIDER_KIND, "scope_id": scope,
                  "store_id": resume["source_store_id"], "plan": b,
                  "executor_identity": {"request_sha256": resume["source_request_sha256"]},
                  "submission": {"publication_id": resume["publication_id"]},
                  "submission_admission": {"manifest_sha256": resume["manifest_sha256"]},
                  "result": {"output_sha256": resume["source_output_sha256"], "completed_epochs": 1}}
        next_plan = {**copy.deepcopy(b), "initialization": resume}
        if interrupted:
            from core.trainer.training_capacity import LOCAL_RESEARCH_RECIPE
            from core.trainer.training_interruption import recovery_id
            record["state"] = "INTERRUPTED"
            record.pop("result")
            record["submission_admission"].update(profile="trusted-local-v1", recipe=LOCAL_RESEARCH_RECIPE)
            record["launch"] = {"nonce":uuid.uuid4().hex, "admitted_at":"2026-12-01T00:00:00Z",
                                "worker_identity":{}, "process_exit":{"exit_code":1},
                                "recovery_checkpoint":{"phase_epoch":1,
                                    "bytes":resume["checkpoint_bytes"],"sha256":resume["checkpoint_sha256"]}}
            resume.pop("source_output_sha256")
            resume.update(source_recovery_sha256=recovery_id(record), source_target_epoch=2)
            next_plan["training_config"]["epochs"] = 1
        c = {**copy.deepcopy(a), "run_id": uuid.uuid4().hex,
             "plan": rehash_plan(next_plan),
             "publication_id": resume["publication_id"], "manifest_sha256": sha(manifest),
             "train_images": train}
        @contextmanager
        def capture(project, run_id, role):
            self.assertEqual((project.scope_id, run_id, role), (scope, c["run_id"], "best"))
            yield c, lambda directory, name: self.fixture.write(directory, name)
        with patch("core.trainer.model_lake.capture_training", capture):
            resumed = self.lake.register(c["run_id"], "best")
        self.assertIsNone(resumed["parent"])
        root = self.fixture.project.project_root.parent / "resume-target"
        root.mkdir()
        target = ModelLake(self.fixture.app.register_project(root))
        def transfer():
            return target.transfer(self.lake, resumed["id"], c["sha256"], source_revision=2, revision=0)
        def publication(destination, publication_id, **kwargs):
            return SimpleNamespace(manifest=manifest) if publication_id == resume["publication_id"] else None
        return ancestor, record, target, transfer, publication, val

    def test_resumed_registered_transfer_retains_ancestor_exposure_and_replay(self):
        from types import SimpleNamespace
        from core.trainer.model_exposure import upstream_conflicts
        from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets
        from models.ultralytics.train.tensor_weights import graph_spec
        ancestor, record, target, transfer, publication, val = self._resumed_transfer_fixture()
        def get(run_id):
            self.assertEqual(run_id, record["run_id"])
            return SimpleNamespace(to_dict=lambda: record)
        with patch("core.trainer.training_run_store.TrainingRunStore.open",
                   return_value=SimpleNamespace(get=get)), patch(
                   "core.trainer.provider_dataset_publication.read_publication", side_effect=publication):
            copied = transfer()
        spec = next(m for m in enumerate_ultralytics_model_targets() if graph_spec(m.model_digest).resource=="yolov8n.pt")
        anchor = target.convert_weights(copied["id"], spec.model_digest, ["crack"], revision=1)
        source = ancestor["source"]
        train_hashes = set(source["train_images"].values())
        expected = ("conflict", ["upstream_training_overlap"])
        self.assertEqual(upstream_conflicts(anchor, {"f"*64}, train_hashes), expected)
        self.assertEqual(upstream_conflicts(anchor, set(source["plan"]["split_plan"]["train_member_ids"]), set()), expected)
        self.assertEqual(upstream_conflicts(anchor, set(source["plan"]["split_plan"]["validation_member_ids"]), set()),
                         ("conflict", ["upstream_validation_overlap"]))
        self.assertEqual(upstream_conflicts(anchor, set(), set(val.values())),
                         ("conflict", ["upstream_validation_overlap"]))
        self.assertEqual(upstream_conflicts(anchor, {"f"*64}, {"f"*64}), ("partial_recorded", []))
        with patch("core.trainer.training_run_store.TrainingRunStore.open", side_effect=AssertionError("replay must be offline")):
            reopened = ModelLake(target.project).snapshot()["intake"][anchor["id"]]
        self.assertEqual(reopened, anchor)
        self.assertEqual(upstream_conflicts(reopened, set(), train_hashes), expected)

    def test_resumed_transfer_refuses_missing_or_mismatched_source(self):
        from types import SimpleNamespace
        from core.trainer import training_run as domain
        ancestor, record, target, transfer, publication, val = self._resumed_transfer_fixture()
        for store in (SimpleNamespace(get=lambda _: domain._fail("run_not_found")),
                      SimpleNamespace(get=lambda _: SimpleNamespace(to_dict=lambda: {**record, "scope_id":"0"*64})),
                      SimpleNamespace(get=lambda _: SimpleNamespace(to_dict=lambda: {**record, "plan":{**record["plan"], "initialization":{**record["plan"]["initialization"], "version_id":"0"*64}}}))):
            with self.subTest(store=store), patch("core.trainer.training_run_store.TrainingRunStore.open", return_value=store), patch(
                    "core.trainer.provider_dataset_publication.read_publication", side_effect=publication):
                with self.assertRaisesRegex(ModelLakeError, "training_source_unverified"):
                    transfer()
            self.assertEqual(target.snapshot()["revision"], 0)


    def test_interrupted_registered_parent_transfer_preserves_ancestry(self):
        from types import SimpleNamespace
        from core.trainer.model_exposure import upstream_conflicts
        from core.trainer.training_interruption import eligible, recovery_id
        ancestor, record, target, transfer, publication, val = self._resumed_transfer_fixture(interrupted=True)
        self.assertTrue(eligible(record))
        def get(run_id):
            self.assertEqual(run_id, record["run_id"])
            return SimpleNamespace(to_dict=lambda: record)
        with patch("core.trainer.training_run_store.TrainingRunStore.open",
                   return_value=SimpleNamespace(get=get)), patch(
                   "core.trainer.provider_dataset_publication.read_publication", side_effect=publication):
            copied = transfer()
        source = ancestor["source"]
        self.assertEqual(upstream_conflicts(copied, set(), set(source["train_images"].values())),
                         ("conflict", ["upstream_training_overlap"]))
        self.assertEqual(upstream_conflicts(copied, {"f"*64}, {"f"*64}), ("partial_recorded", []))
        self.assertEqual(ModelLake(target.project).snapshot()["intake"][copied["id"]], copied)

    def test_resumed_transfer_refuses_unverified_historical_publication(self):
        from types import SimpleNamespace
        ancestor, record, target, transfer, publication, val = self._resumed_transfer_fixture()
        store = SimpleNamespace(get=lambda _: SimpleNamespace(to_dict=lambda: record))
        for value in (None, SimpleNamespace(manifest=b"substituted")):
            with self.subTest(value=value), patch("core.trainer.training_run_store.TrainingRunStore.open",
                    return_value=store), patch("core.trainer.provider_dataset_publication.read_publication",
                    return_value=value):
                with self.assertRaisesRegex(ModelLakeError, "training_source_unverified"):
                    transfer()
            self.assertEqual(target.snapshot()["revision"], 0)


    def test_object_checkpoint_conversion_retains_source_and_cross_scope_graph(self):
        from tests.models.ultralytics.train.test_checkpoint_tensors import archive, dictionary, tensor
        from models.ultralytics.train.tensor_weights import graph_spec, supports_training
        from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets
        from core.trainer.class_map_identity import class_map_digest
        from core.trainer.model_intake import graph_binding
        from core.trainer.training_initialization import describe_tensor
        model=next(m for m in enumerate_ultralytics_model_targets() if graph_spec(m.model_digest).resource=="yolo11n-seg.pt")
        data=archive(dictionary(("model.0.weight",tensor())))
        raw=self.lake.stage_weights(data,sha(data),name="Raw",revision=0,format="pt")
        self.assertEqual(raw["origin"]["kind"],"object_import")
        self.assertFalse(supports_training(raw))
        converted=self.lake.convert_weights(raw["id"],model.model_digest,["crack"],revision=1)
        self.assertEqual(converted["origin"]["source"],raw)
        self.assertEqual(converted["origin"]["selected_role"],"state_dict")
        self.assertEqual(graph_binding(converted)["model_digest"],model.model_digest)
        self.assertEqual(self.lake.snapshot()["revision"],2)
        self.assertEqual((self.lake.root/(sha(data)+".pt")).read_bytes(),data)
        descriptor,weights=self.lake.tensor_initialization(converted["id"],converted["sha256"],
            model=model,classes=class_map_digest(["crack"]),operation="adapt")
        self.assertEqual(descriptor["schema_version"],2)
        self.assertEqual(descriptor["checkpoint_sha256"],sha(weights))
        self.assertEqual(descriptor,describe_tensor(self.lake.project.scope_id,converted,model.model_digest,
                                                   class_map_digest(["crack"]),"adapt"))
        root=self.fixture.project.project_root.parent/"converted-other"
        root.mkdir()
        target=ModelLake(self.fixture.app.register_project(root))
        transferred=target.transfer(self.lake,converted["id"],converted["sha256"],source_revision=2,revision=0)
        self.assertEqual(transferred["origin"]["source"],converted)
        self.assertEqual(graph_binding(transferred),graph_binding(converted))
        new,other_weights=target.tensor_initialization(transferred["id"],transferred["sha256"],
            model=model,classes=class_map_digest(["crack"]),operation="adapt")
        self.assertEqual(weights,other_weights)
        self.assertNotEqual(new["version_id"],descriptor["version_id"])
        self.assertNotEqual(new["project_scope"],descriptor["project_scope"])
        self.assertEqual(ModelLake(target.project).snapshot()["intake"][transferred["id"]],transferred)
        with self.assertRaises(ModelLakeError):
            target.tensor_initialization(transferred["id"],transferred["sha256"],model=model,
                classes=class_map_digest(["wrong"]),operation="adapt")
        with self.assertRaises(ModelLakeError):
            self.lake.tensor_initialization(raw["id"],raw["sha256"],model=model,
                classes=class_map_digest(["crack"]),operation="adapt")

    def test_graph_import_has_explicit_version_and_keeps_legacy_identity(self):
        from models.ultralytics.train.tensor_weights import graph_spec, declarations
        from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets
        from models.ultralytics.train.checkpoint_tensors import extract
        from tests.models.ultralytics.train.test_checkpoint_tensors import archive, dictionary, tensor
        from core.trainer.model_intake import graph_binding
        spec=next(graph_spec(m.model_digest) for m in enumerate_ultralytics_model_targets()
                  if graph_spec(m.model_digest).resource=="yolo26n.pt")
        data,_=extract(archive(dictionary(("model.0.weight",tensor()))),spec,["crack"])
        row=self.lake.stage_weights(data,sha(data),name="Expanded",revision=0,format="graph")
        self.assertEqual(row["origin"]["kind"],"graph_imported")
        self.assertEqual(graph_binding(row)["model_digest"],spec.model_digest)
        with self.assertRaises(ModelLakeError):
            self.lake.stage_weights(self.data,sha(self.data),name="Missing metadata",revision=1,format="graph")

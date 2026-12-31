import hashlib
import json
from unittest import TestCase

from core.trainer import training_plan, training_run
from core.trainer.checkpoint_identity import checkpoint_content_identity
from core.trainer.evaluation import DEFAULT_SETTINGS, validate_intent
from core.trainer.model_lake import ModelLake, ModelLakeError
from core.trainer.training_capacity import SMOKE_RECIPE
from core.trainer.training_plan_builder import create_training_plan
from models.ultralytics.train import execution_adapter as adapter
from models.ultralytics.train import dataset_preparation
from tests.core.trainer.test_training_plan import intent_values, rehash_plan
from tests.models.ultralytics.train.test_dataset_preparation import PreparationFixture


class TensorBinding(PreparationFixture, TestCase):
    def setUp(self):
        super().setUp()
        from models.ultralytics.train.tensor_weights import BLUEPRINT
        self.lake = ModelLake(self.project_storage)
        self.args = intent_values(self.split, epochs=1)
        self.metadata = {"blueprint": BLUEPRINT, "resource": "yolov8n.pt",
                         "class_map_digest": self.split.class_map_digest}
        header = json.dumps({"__metadata__": self.metadata,
            "model.0.conv.weight": {"shape": [1], "dtype": "F32", "data_offsets": [0,4]}}).encode()
        self.data = len(header).to_bytes(8, "little") + header + bytes(4)
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.row = self.lake.stage_weights(self.data, self.digest, name="Fixture", revision=0)

    def plan_for(self, operation):
        descriptor, data = self.lake.tensor_initialization(self.row["id"], self.digest,
            model=self.args["model_identity"], classes=self.split.class_map_digest, operation=operation)
        self.assertEqual(self.data, data)
        return create_training_plan(root=self.storage, **{**self.args,
            "checkpoint_identity": checkpoint_content_identity(len(data), self.digest)}, initialization=descriptor)

    def test_research_adaptation_binds_exact_settings(self):
        from models.ultralytics.train.tensor_weights import adaptation_settings, tensor_recipe
        from core.trainer.training_capacity import TRUSTED_RESEARCH_RECIPE
        plan = self.plan_for("adapt").to_dict()
        settings = adaptation_settings()
        self.assertEqual(settings["learning_rate_ppm"], 100)
        self.assertEqual(tensor_recipe(plan), SMOKE_RECIPE)
        plan["research_settings"] = settings
        self.assertEqual(tensor_recipe(plan), TRUSTED_RESEARCH_RECIPE)
        for key in ("learning_rate_ppm", "mosaic_ppm", "image_size"):
            with self.assertRaises(training_run.TrainingRunError):
                tensor_recipe({**plan, "research_settings": {**settings, key: 10000}})

    def test_provider_graph_contracts_cover_catalog_without_granting_execution(self):
        from models.ultralytics.train import model_support, tensor_weights
        from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS
        from core.trainer.training_initialization import describe_tensor

        specs = [tensor_weights.graph_spec(model.model_digest)
                 for model in model_support.enumerate_ultralytics_model_targets()]
        self.assertEqual({spec.resource for spec in specs}, set(CHECKPOINTS))
        self.assertEqual(len({spec.model_digest for spec in specs}), 30)
        self.assertEqual(len({spec.blueprint for spec in specs}), 6)
        for spec in specs:
            self.assertEqual(spec.task, "segment" if spec.resource.endswith("-seg.pt") else "detect")
            declared = describe_tensor(self.lake.project.scope_id, self.row, spec.model_digest,
                                       self.split.class_map_digest, "evaluate")
            self.assertEqual(declared["blueprint"], spec.blueprint)
            self.assertEqual(declared["model_digest"], spec.model_digest)
            self.assertEqual(tensor_weights.qualified_graph(spec, tensor_weights.DETECT_LAYOUT, classes=1),
                             spec.resource == tensor_weights.RESOURCE)
            self.assertFalse(tensor_weights.qualified_graph(spec, tensor_weights.DETECT_LAYOUT, classes=2))
        with self.assertRaises(ValueError):
            tensor_weights.graph_spec("0"*64)

    def test_exact_binding_and_rejection(self):
        wire = self.plan_for("adapt").to_dict()
        for key in ("checkpoint_sha256", "version_id", "class_map_digest", "operation", "blueprint", "profile"):
            with self.subTest(key=key), self.assertRaises(training_plan.TrainingPlanError):
                training_plan.training_plan_from_dict(rehash_plan({**wire, "initialization": {
                    **wire["initialization"], key:"0"*64}}))
        for digest, classes in ((self.digest,"a"*64), ("1"*64,self.split.class_map_digest)):
            with self.assertRaises(ModelLakeError):
                self.lake.tensor_initialization(self.row["id"], digest, model=self.args["model_identity"],
                    classes=classes, operation="adapt")

    def test_out_of_profile_layout_refused_before_framework_access(self):
        from models.ultralytics.train.tensor_weights import install
        descriptor = self.plan_for("adapt").to_dict()["initialization"]
        with self.assertRaisesRegex(ValueError, "unsupported_tensor_layout"):
            install(self.data, ["crack"], descriptor, None, None, None)

    def _blueprint_path_fixture(self, directory):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from models.ultralytics.train import tensor_weights

        # A tiny inert substitute for the installed, hash-pinned YAML and
        # tensor layout. Only graph admission is substituted; the real
        # checkpoint and metadata checks, staging and loader call execute.
        raw = b"nc: 80 # fixture\nscales: {}\n"
        package = directory / "framework"
        installed = package / "cfg" / "models" / "v8" / "yolov8.yaml"
        installed.parent.mkdir(parents=True)
        installed.write_bytes(raw)
        descriptor = self.plan_for("evaluate").to_dict()["initialization"]
        spec = tensor_weights.GraphSpec(descriptor["model_digest"], "yolov8n.pt",
                                        "detect", "v8/yolov8.yaml", hashlib.sha256(raw).hexdigest())
        metadata = {**self.metadata, "blueprint": spec.blueprint}
        header = json.dumps({"__metadata__": metadata,
            "model.0.conv.weight": {"shape": [1], "dtype": "F32", "data_offsets": [0,4]}}).encode()
        data = len(header).to_bytes(8, "little") + header + bytes(4)
        descriptor.update(blueprint=spec.blueprint, checkpoint_bytes=len(data),
                          checkpoint_sha256=hashlib.sha256(data).hexdigest(),
                          layout=tensor_weights.inspect_layout(data))
        framework = SimpleNamespace(__file__=str(package / "__init__.py"))
        self.enterContext(patch.object(tensor_weights, "graph_spec", return_value=spec))
        self.enterContext(patch.object(tensor_weights, "qualified_graph", return_value=True))
        return tensor_weights, data, descriptor, framework, raw

    def test_graph_loading_does_not_parse_scale_markers_in_parent_directories(self):
        import re
        from pathlib import Path
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=self.workspace) as path:
            root = Path(path)
            weights, data, descriptor, framework, raw = self._blueprint_path_fixture(root)
            previous = Path.cwd()
            for parent in ("ordinary-stage", "stage-7x", "stage-42n", "stage-1m"):
                with self.subTest(parent=parent):
                    private = root / parent / "private"
                    private.mkdir(parents=True)
                    # Emulate the pinned loader's full-string substitution.
                    # If the directory is parsed as a scale, this decoy
                    # must not be used, even though its YAML exists.
                    decoy_dir = root / re.sub(r"(\d+)[nslmx]", r"\1", parent) / "private"
                    if decoy_dir != private:
                        decoy_dir.mkdir(parents=True)
                        (decoy_dir / "yolov8n.yaml").write_bytes(b"nc: 999\n")
                    observed = []
                    def construct(path, *, task, verbose):
                        selected = Path(re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", str(path)))
                        self.assertEqual(selected.resolve(), private / "yolov8.yaml")
                        self.assertEqual(selected.read_bytes(), raw.replace(b"nc: 80 ", b"nc: 1 "))
                        self.assertEqual(task, "detect")
                        # No real model or tensors are needed for this path
                        # regression. Empty state must still fail validation.
                        model = SimpleNamespace(cfg=str(path), model_name=str(path),
                            overrides={"model": str(path)}, model=SimpleNamespace(
                                args={"model": str(path)}, yaml={"yaml_file": str(path)},
                                state_dict=lambda: {}))
                        observed.append(model)
                        return model
                    framework.YOLO = construct
                    torch = SimpleNamespace(float32=object(), int64=object())
                    with self.assertRaisesRegex(ValueError, "incompatible_tensor_state"):
                        weights.install(data, ["crack"], descriptor, framework, torch, private)
                    self.assertEqual(len(observed), 1)
                    model = observed[0]
                    absolute = str(private / "yolov8n.yaml")
                    self.assertEqual(model.cfg, absolute)
                    self.assertEqual(model.model_name, absolute)
                    self.assertEqual(model.overrides["model"], absolute)
                    self.assertEqual(model.model.args["model"], absolute)
                    self.assertEqual(model.model.yaml["yaml_file"], absolute)
                    self.assertEqual(Path.cwd(), previous)

    def test_blueprint_constructor_failure_restores_worker_directory(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=self.workspace) as path:
            root = Path(path)
            weights, data, descriptor, framework, _ = self._blueprint_path_fixture(root)
            private = root / "stage-7x" / "private"
            private.mkdir(parents=True)
            previous = Path.cwd()
            class ConstructionFailure(Exception):
                pass
            def construct(path, **kwargs):
                self.assertEqual(Path.cwd(), private)
                raise ConstructionFailure()
            framework.YOLO = construct
            with self.assertRaises(ConstructionFailure):
                weights.install(data, ["crack"], descriptor, framework, None, private)
            self.assertEqual(Path.cwd(), previous)

    def test_legacy_evaluation_cannot_load_tensor_as_object(self):
        from core.trainer.training_initialization import validate_tensor_execution
        plan = self.plan_for("adapt").to_dict()
        with self.assertRaises(training_run.TrainingRunError):
            validate_tensor_execution({"plan": plan, "evaluation": {
                "schema_version": 2, "checkpoint_sha256": self.digest}})

    def test_worker_must_reject_incomplete_layout_before_copy(self):
        from models.ultralytics.train.tensor_weights import validate_state
        with self.assertRaises(ValueError):
            validate_state(self.data, self.metadata, {"model.0.conv.weight": ("F32", [1]),
                                                      "model.1.bias": ("F32", [2])})
        for row in (("I64", [1]), ("F32", [2])):
            with self.assertRaises(ValueError):
                validate_state(self.data, self.metadata, {"model.0.conv.weight": row})

    def test_evaluation_has_no_source_run_or_role_and_cannot_train(self):
        plan = self.plan_for("evaluate")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.destination)
        request = adapter.create_tensor_evaluation_request(plan, project=self.project_storage,
            publication_id=publication.publication_id, settings=DEFAULT_SETTINGS)
        value = request.to_dict()
        intent = value["evaluation"]
        self.assertNotIn("source_run_id", intent)
        self.assertNotIn("checkpoint_role", intent)
        self.assertEqual(intent["intake_id"], self.row["id"])
        with self.assertRaises(training_run.TrainingRunError):
            validate_intent(dict(intent, checkpoint_role="best"))
        with self.assertRaises(training_run.TrainingRunError):
            adapter.create_trusted_local_request(plan, project=self.project_storage,
                publication_id=publication.publication_id, checkpoint=self.data, recipe_profile=SMOKE_RECIPE,
                scientific_results=True)
        for key, bad in (("intake_id", "f"*64), ("checkpoint_sha256", "0"*64)):
            from core.trainer.training_workspace import ExecutionRequest
            with self.assertRaises(training_run.TrainingRunError):
                ExecutionRequest(training_run._canonical({**value,"evaluation":{**intent,key:bad}}),
                                 request.inputs).to_dict()

    def test_imported_independent_evaluation_seals_disjoint_population(self):
        from PIL import Image
        from core.trainer.provider_dataset_publication import read_publication
        from core.trainer.evaluation import evaluation_members
        from core.trainer.training_workspace import ExecutionRequest

        plan = self.plan_for("evaluate")
        source = dataset_preparation.prepare_detection_dataset(plan, destination=self.destination)
        relative = "images/independent-tensor.png"
        Image.new("RGB", (32, 32), (140, 50, 90)).save(self.dataset / relative)
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        held = self.materialize(self.make_spec([relative]))
        request = adapter.create_tensor_evaluation_request(plan, project=self.project_storage,
            publication_id=source.publication_id, settings=dict(DEFAULT_SETTINGS, max_detections=32),
            snapshot_id=held.manifest.snapshot_id)
        value = request.to_dict()
        intent = value["evaluation"]
        self.assertEqual(intent["dataset"], "independent_test")
        self.assertEqual(intent["selection"]["snapshot_id"], held.manifest.snapshot_id)
        self.assertEqual(evaluation_members(value), tuple(m.stable_image_id for m in held.manifest.members))
        self.assertEqual(intent["source_publication_id"], source.publication_id)
        self.assertEqual(intent["source_manifest_sha256"], hashlib.sha256(source.manifest).hexdigest())
        self.assertNotEqual(source.publication_id, value["publication_id"])
        self.assertNotIn("source_run_id", intent)
        self.assertNotIn("checkpoint_role", intent)
        self.assertEqual(dict(request.inputs)["train.txt"], b"")
        self.assertEqual(adapter.validate_execution_request(request, project=self.project_storage).task, "detect")
        self.assertEqual(read_publication(self.destination, source.publication_id).manifest, source.manifest)

        # A digest-only substitution must not allow a forged source population.
        for key in ("source_publication_id", "source_manifest_sha256"):
            changed = {**value, "evaluation": {**intent, key: "f"*64}}
            with self.assertRaises(training_run.TrainingRunError):
                adapter.validate_execution_request(
                    ExecutionRequest(training_run._canonical(changed), request.inputs), project=self.project_storage)
        # Training/validation members are forbidden in an independent request.
        from core.trainer.provider_dataset_publication import PublicationError
        with self.assertRaises(PublicationError) as caught:
            adapter.create_tensor_evaluation_request(plan, project=self.project_storage,
                publication_id=source.publication_id, settings=dict(DEFAULT_SETTINGS, max_detections=32),
                snapshot_id=self.snapshot.manifest.snapshot_id)
        self.assertEqual(caught.exception.code, "evaluation_dataset_overlap")

    def test_imported_independent_intent_requires_source_publication_binding(self):
        intent = {
            "schema_version": 4, "ranking_version": 1, "intake_id": self.row["id"],
            "checkpoint_sha256": self.digest, "checkpoint_bytes": len(self.data),
            "dataset": "independent_test", "selection": {"snapshot_id": "a"*64, "member_ids": ["b"*64]},
            "pixel_mode": "off", "max_image_pixels": 0, "settings": DEFAULT_SETTINGS,
            "source_publication_id": "c"*64, "source_manifest_sha256": "d"*64,
        }
        validate_intent(intent)
        for key in ("source_publication_id", "source_manifest_sha256"):
            with self.assertRaises(training_run.TrainingRunError):
                validate_intent({k: v for k, v in intent.items() if k != key})
        with self.assertRaises(training_run.TrainingRunError):
            validate_intent({**intent, "dataset": "training_validation", "selection": None})

    def test_ranked_child_run_requires_distinct_bound_tensor_parent(self):
        from tests.core.trainer.test_training_run import header
        from core.trainer.training_initialization import validate_tensor_execution

        base = header()
        plan = self.plan_for("adapt").to_dict()
        parent = plan["initialization"]
        base.update(plan=plan, scope_id=parent["project_scope"], execution_kind=training_run.PROVIDER_KIND,
                    executor_identity=training_run.provider_executor("d"*64))
        intent = {"schema_version": 2, "ranking_version": 1,
                  "source_run_id": "33333333333343338333333333333333", "source_output_sha256": "c"*64,
                  "checkpoint_role": "last", "checkpoint_sha256": "e"*64, "checkpoint_bytes": 4,
                  "dataset": "independent_test", "selection": {"snapshot_id": "a"*64, "member_ids": ["b"*64]},
                  "settings": dict(DEFAULT_SETTINGS), "pixel_mode": "off", "max_image_pixels": 0}
        base["evaluation"] = intent
        self.assertEqual(training_run._initial(base).to_dict()["evaluation"], intent)
        validate_tensor_execution({"plan": plan, "evaluation": intent, "execution_profile": parent["profile"]})
        for change in ({"checkpoint_sha256": self.digest}, {"dataset": "training_validation", "selection": None},
                       {"pixel_mode":"per_class","max_image_pixels":64}):
            with self.assertRaises(training_run.TrainingRunError):
                training_run._initial({**base, "evaluation": {**intent, **change}})
        ordinary = header()["plan"]
        with self.assertRaises(training_run.TrainingRunError):
            training_run._initial({**base, "plan": ordinary})
        for execution in ({"execution_profile": "strict-linux-cpu-v1"}, {"execution_profile": parent["profile"], "accelerator": {}}):
            with self.assertRaises(training_run.TrainingRunError):
                validate_tensor_execution({"plan": plan, "evaluation": intent, **execution})

    def _portable_evaluation(self, execution, assets, *, store_id=None, positive=False, when=None):
        """Synthetic output inventory, exercising the real retained evidence replay."""
        import uuid
        import numpy as np
        from models.ultralytics.train.evaluation_population import read_population
        from models.ultralytics.train.rank_evidence import commitment, encode_image, replay_ap
        from models.ultralytics.train.evaluation_charts import CURVE_NAMES

        intent = execution["evaluation"]
        population = read_population(execution, assets.__getitem__, segmentation=False)
        ranking = []
        from models.ultralytics.train.evaluation_population import parse_labels
        for member in population.members:
            labels = parse_labels(assets[member+".txt"], classes=1, segmentation=False)
            targets = np.array([label for label, _ in sorted({(label, box) for label, box, _ in labels})])
            size=len(targets) if positive else 0
            ranking.append(encode_image(member, np.full(size,.75,dtype=np.float32), targets[:size],
                np.ones((size,10),dtype=bool), None, targets, classes=1,max_det=intent["settings"]["max_detections"]))
        count = sum(population.evaluated_counts)
        scores = dict(precision=0., recall=0., map50=0., map50_95=0.) if count else None
        if positive and count:
            ap=replay_ap(ranking,1,"float32" if all(row["predictions"] for row in ranking) else "float64")
            scores=dict(precision=1.,recall=1.,map50=float(ap[:,0].mean()),map50_95=float(ap.mean()))
        metrics = dict(schema_version=4, images=len(population.members), instances=count, duration_ms=10,
            box=scores, mask=None, classes=[dict(class_id=0,instances=count,box=scores,mask=None)],
            pixel_rows=None, charts=dict(schema_version=1,
                curves={"box_"+name:[[0.,0.],[1.,0.]] for name in CURVE_NAMES} if count else {},
                confusion_counts=[[count,0],[0,0]] if positive else [[0,0],[count,0]]),
            ranking=dict(schema_version=1,population=population.digest,contract=commitment(intent),rows=ranking))
        request = hashlib.sha256(training_run._canonical(execution)).hexdigest()
        owner = dict(scope_id=self.project_storage.scope_id,store_id=store_id or uuid.uuid4().hex,
            run_id=uuid.uuid4().hex,request_sha256=request)
        summary = dict(schema_version=2,kind="ultralytics_validation",population=population.to_dict(),
            framework_version="8.4.2",torch_version="2.8.0+cu126",evaluation=intent)
        files = {"owner.json":training_run._canonical(owner),
                 "artifacts/summary.json":training_run._canonical(summary),
                 "artifacts/metrics.jsonl":training_run._canonical(metrics)+b"\n",
                 **{"inputs/"+name:data for name,data in assets.items()}}
        inventory = [[name,len(data),hashlib.sha256(data).hexdigest()] for name,data in sorted(files.items())]
        evidence = hashlib.sha256(training_run._canonical(inventory)).hexdigest()
        when=when or "2026-12-03T00:00:00.000000Z"
        retained={"owner.json","artifacts/summary.json","artifacts/metrics.jsonl","inputs/data.yaml",
            "inputs/validation.txt",*("inputs/"+m+".txt" for m in population.members)}
        return {"schema_version":1,"run":{**owner,"created_at":when,"started_at":when,"finished_at":when,
            "state":"SUCCEEDED","platform":"windows","exit_code":0,"output_sha256":evidence},
            "execution":execution,"files":{name:files[name].hex() for name in retained},"inventory":inventory}

    def test_imported_evidence_retained_replayed_and_revision_bound(self):
        import copy
        from unittest.mock import patch
        from core.trainer.model_lake_evidence import replay_intake
        from core.trainer.model_lake_science import _projection
        plan = self.plan_for("evaluate")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.destination)
        request = adapter.create_tensor_evaluation_request(plan, project=self.project_storage,
            publication_id=publication.publication_id, settings=DEFAULT_SETTINGS)
        proof = self._portable_evaluation(request.to_dict(), dict(request.inputs))
        run_id = proof["run"]["run_id"]
        key = proof["run"]["output_sha256"]
        result = replay_intake(proof,self.row,self.project_storage.scope_id,key)
        self.assertEqual(result["evaluation"]["intake_id"],self.row["id"])
        self.assertNotIn("source_run_id",result["evaluation"])
        entry = _projection(proof,result)
        with patch("core.trainer.model_lake_evidence.capture_intake",return_value=entry) as capture:
            with self.assertRaisesRegex(ModelLakeError,"stale_revision"):
                self.lake.attach_intake(self.row["id"],run_id,revision=0)
            capture.assert_not_called()
            self.assertEqual(self.lake.attach_intake(self.row["id"],run_id,revision=1),key)
            self.assertEqual(self.lake.attach_intake(self.row["id"],run_id,revision=2),key)
            self.assertEqual(capture.call_count,1)
        reopened=ModelLake(self.project_storage)
        self.assertEqual(reopened.snapshot()["intake"][self.row["id"]],self.row)
        self.assertEqual(reopened.snapshot()["schema_version"],3)
        self.assertEqual(reopened.snapshot()["revision"],2)
        self.assertEqual(reopened.intake_evidence(self.row["id"])[key],
            {k:v for k,v in entry.items() if k!="proof"})
        self.assertIsNone(reopened.snapshot()["active"])
        self.assertIsNone(reopened.snapshot()["baseline"])
        for bad in (dict(self.row,sha256="f"*64),dict(self.row,id="f"*64)):
            with self.assertRaises(ModelLakeError):
                replay_intake(proof,bad,self.project_storage.scope_id,key)
        # Later imports must not downgrade the schema or change old identities.
        other=reopened.stage_weights(self.data,self.digest,name="Second",revision=2)
        self.assertNotEqual(other["id"],self.row["id"])
        self.assertEqual(reopened.snapshot()["schema_version"],3)
        state=reopened.snapshot()
        state.pop("capacity")
        state["events"][1]["entry"]["observations"]["box.map50"]=.9
        with reopened._locked() as directory:
            reopened._write_registry(directory,state)
        with self.assertRaises(ModelLakeError):
            reopened.snapshot()

    def test_imported_pair_assessment_uses_verified_retained_results_and_no_legacy_promotion(self):
        from copy import deepcopy
        from contextlib import contextmanager
        from unittest.mock import patch
        import uuid
        from PIL import Image
        from core.trainer.model_lake_evidence import replay, replay_intake
        from core.trainer.model_lake_science import _projection
        from core.trainer.checkpoint_identity import canonical_json
        from core.trainer.training_capacity import SMOKE_RECIPE

        plan = self.plan_for("evaluate")
        publication = dataset_preparation.prepare_detection_dataset(plan, destination=self.destination)
        relative = "images/held-out-evidence.png"
        Image.new("RGB",(32,32),(143,52,93)).save(self.dataset/relative)
        self.session.images.append(relative)
        self.write_annotation(relative,"0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        held = self.materialize(self.make_spec([relative]))
        request = adapter.create_tensor_evaluation_request(plan, project=self.project_storage,
            publication_id=publication.publication_id, settings=dict(DEFAULT_SETTINGS,max_detections=32),
            snapshot_id=held.manifest.snapshot_id)
        execution = request.to_dict()
        assets = dict(request.inputs)
        proof = self._portable_evaluation(execution,assets)
        scope = self.project_storage.scope_id
        a_id = proof["run"]["output_sha256"]
        first = _projection(proof,replay_intake(proof,self.row,scope,a_id))
        with patch("core.trainer.model_lake_evidence.capture_intake",return_value=first):
            self.lake.attach_intake(self.row["id"],proof["run"]["run_id"],revision=1)

        # Use the real Model Lake registration/event validator with an inert
        # committed training artifact fixture, not a loaded object checkpoint.
        child_plan = self.plan_for("adapt").to_dict()
        child_data = b"inert adapted checkpoint"
        child_sha = hashlib.sha256(child_data).hexdigest()
        source_assets = dict(publication.assets)
        source = {
            "run_id":uuid.uuid4().hex,"store_id":proof["run"]["store_id"],"role":"last",
            "sha256":child_sha,"bytes":len(child_data),"output_sha256":"a"*64,"request_sha256":"b"*64,
            "publication_id":publication.publication_id,"manifest_sha256":hashlib.sha256(publication.manifest).hexdigest(),
            "plan":child_plan,"software":execution["software"],"classes":["crack"],"platform":"windows",
            "execution_profile":"trusted-local-v1","device":"cpu","recipe_profile":SMOKE_RECIPE,
            "train_images":{m:hashlib.sha256(source_assets[m+".png"]).hexdigest()
                            for m in child_plan["split_plan"]["train_member_ids"]},
            "epoch":None,"metrics":None,"effective_settings":None}
        @contextmanager
        def training(project,run_id,role):
            from core.trainer.training_workspace import _write
            yield source,lambda directory,pending:_write(directory,pending,child_data)
        with patch("core.trainer.model_lake.capture_training",training):
            child = self.lake.register(source["run_id"],"last")
        child_exec = deepcopy(execution)
        child_exec["plan"]=child_plan
        child_exec["evaluation"]={k:v for k,v in execution["evaluation"].items()
            if k not in ("intake_id","source_publication_id","source_manifest_sha256")}
        child_exec["evaluation"].update(schema_version=3,source_run_id=source["run_id"],
            source_output_sha256=source["output_sha256"],checkpoint_role="last",
            checkpoint_sha256=child_sha,checkpoint_bytes=len(child_data),model_version_id=child["id"])
        child_exec["artifact_policy"]["binding"].update(plan_digest=child_plan["plan_digest"],checkpoint_sha256=child_sha)
        child_assets = {**assets,"yolov8n.pt":child_data}
        child_exec["files"]=[[name,len(data),hashlib.sha256(data).hexdigest()] for name,data in sorted(child_assets.items())]
        child_proof=self._portable_evaluation(child_exec,child_assets,store_id=source["store_id"])
        v_id=child_proof["run"]["output_sha256"]
        second=_projection(child_proof,replay(child_proof,source,child["id"],scope,v_id))
        with patch("core.trainer.model_lake_science.evidence",return_value=second):
            self.lake.attach(child["id"],child_proof["run"]["run_id"],revision=3)
        rules=[dict(metric="box.map50",direction="maximize",minimum=0.,required=True)]
        self.lake.set_policy(rules,revision=4)
        before=self.lake.snapshot()
        result=self.lake.imported_assessment(self.row["id"],a_id,child["id"],v_id,revision=5)
        self.assertEqual(result["comparability"],{"classification":"strict","differences":[]})
        self.assertEqual(result["baseline"]["version_id"],self.row["id"])
        self.assertEqual(result["candidate"]["version_id"],child["id"])
        self.assertEqual(result["outcomes"][0]["outcome"],"passed")
        self.assertEqual(result["retention"],"unknown")
        self.assertEqual(result["independence"],"unknown")
        self.assertEqual(result["local_exclusions"],"verified_direct_parent")
        from core.trainer.storage_resources import _references
        from core.trainer.training_history_deletion import _blockers
        references,_ = _references([],[],before)
        for kind, identifier in (("snapshot",held.manifest.snapshot_id),("snapshot",plan.to_dict()["snapshot_id"]),
                ("provider_publication",publication.publication_id),("provider_publication",execution["publication_id"])):
            self.assertTrue(any(ref["id"]==a_id and ref["live"] for ref in references[(kind,identifier)]))
        entries=[dict(kind="run",id=proof["run"]["run_id"],revision=8,run_id=None,run_revision=None)]
        self.assertIn({"code":"registered_intake_evidence","id":a_id},
            _blockers([],[],before,entries,{"revision":0,"entries":[]}))
        self.assertFalse(result["eligible"])
        self.assertFalse(result["adopted"] or result["activated"])
        self.assertIn("programme_history",result["missing"])
        self.assertEqual(self.lake.snapshot(),before)
        with self.assertRaisesRegex(ModelLakeError,"stale_revision"):
            self.lake.imported_assessment(self.row["id"],a_id,child["id"],v_id,revision=4)
        with self.assertRaises(ModelLakeError):
            self.lake.imported_assessment(self.row["id"],"f"*64,child["id"],v_id,revision=5)
        with self.assertRaises(ModelLakeError):
            self.lake.promote(child["id"],result["id"],revision=5,reason="Not permitted")
        # Custody is rechecked even when both result proofs are portable.
        artifact=self.lake.root/(self.digest+".safetensors")
        artifact.write_bytes(bytes(len(self.data)))
        with self.assertRaisesRegex(ModelLakeError,"artifact_invalid"):
            self.lake.imported_assessment(self.row["id"],a_id,child["id"],v_id,revision=5)

    def _operational_preparation(self):
        import uuid
        from PIL import Image
        from core.trainer import partition_planning as planning, partition_store as partitions
        from core.trainer import training_submission_store as receipts
        from core.trainer.training_run_store import TrainingRunStore
        relative = "images/operational-target.png"
        Image.new("RGB",(32,32),(143,52,93)).save(self.dataset/relative)
        self.session.images.append(relative)
        self.write_annotation(relative,"0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        whole=self.materialize(self.make_spec(self.images+[relative]))
        plan=self.plan_for("adapt").to_dict()
        split=plan["split_plan"]
        roles={key:role for role,field in (("train","train_member_ids"),("validation","validation_member_ids")) for key in split[field]}
        roles.update({m.stable_image_id:"test" for m in whole.manifest.members if m.stable_image_id not in roles})
        settings={**planning.DEFAULT_SETTINGS,"capture_metadata":False,"visual_similarity":False,"morphology":False}
        records=partitions.extract_records(whole,settings)
        review={"merges":[],"manual_roles":roles,"manual_groups":{},"dismissed":[]}
        proposal=planning.assign(records,settings,manual_roles=roles)
        partition=partitions.freeze(self.project_storage,whole.manifest.snapshot_id,records,proposal,settings,
                                    review_confirmed=True,review=review)
        self.assertEqual(partition["training_snapshot_id"],plan["snapshot_id"])
        publication=dataset_preparation.prepare_detection_dataset(self.plan_for("adapt"),destination=self.destination)
        intent={"project_scope":self.project_storage.scope_id,"submission_id":uuid.uuid4().hex,
                "snapshot_id":plan["snapshot_id"],"split":{"kind":"explicit","policy_version":1,
                    "train_member_ids":split["train_member_ids"],"validation_member_ids":split["validation_member_ids"]},
                "model":"yolov8n.pt","profile":"trusted-local-v1","workload":"smoke","device":"cpu",
                "tensor_parent":{"version_id":self.row["id"],"sha256":self.digest,"trust_acknowledged":True},
                "epochs":1,"batch_size":plan["training_config"]["batch_size"],"training_seed":plan["training_config"]["training_seed"],
                "prepare_only":True}
        store=TrainingRunStore.initialize(project=self.project_storage)
        receipts.accept(store,kind="training",intent=intent)
        receipts.transition(store,intent["submission_id"],1,"preparing")
        receipts.record_preparation(store,intent["submission_id"],publication.publication_id,1,1,ready=True)
        self.lake.set_policy([dict(metric="box.map50_95",direction="maximize",minimum=0.0,required=True)],revision=1)
        criteria={"min_images":1,"min_groups":1,"min_instances_per_class":1,"min_ap_ppm":100000}
        evaluation=dict(DEFAULT_SETTINGS,max_detections=32,inference_profile='square_letterbox_v1')
        return partition,intent,store,criteria,evaluation

    def test_operational_reservation_is_issued_before_exposure_and_replays(self):
        partition,intent,store,criteria,evaluation=self._operational_preparation()
        args=dict(intake_id=self.row["id"],partition_id=partition["partition_id"],
                  preparation_id=intent["submission_id"],criteria=criteria,settings=evaluation,
                  reviewed=True,independence_attested=True,reason="Independent target acquisition and full class review",revision=2)
        for changes in ({"reviewed":False},{"independence_attested":False},
                        {"criteria":{**criteria,"min_ap_ppm":0}},
                        {"settings":{k:v for k,v in evaluation.items() if k!="inference_profile"}},
                        {"partition_id":"f"*64},{"revision":1}):
            with self.subTest(changes=changes),self.assertRaises(ModelLakeError):
                self.lake.begin_operational_campaign(**{**args,**changes})
        preflight=self.lake.operational_preconditions()
        self.assertTrue(preflight["can_declare"],preflight)
        self.assertEqual(preflight["ready_preparation_id"],intent["submission_id"])
        record=self.lake.begin_operational_campaign(**args)
        self.assertEqual(self.lake.operational_preconditions()["phase"],"evaluate_original")
        self.assertEqual(record["anchor"]["id"],self.row["id"])
        self.assertEqual(record["preparation"]["intent"],intent)
        self.assertEqual(record["partition"]["test_snapshot_id"],partition["test_snapshot_id"])
        self.assertEqual(record["criteria"],criteria)
        self.assertEqual(record["settings"],evaluation)
        from core.trainer.operational_campaign import inference_parameters
        self.assertEqual(inference_parameters(record["settings"]),{"imgsz":evaluation["image_size"],
            "conf":evaluation["confidence_ppm"]/1e6,"iou":evaluation["iou_ppm"]/1e6,
            "max_det":evaluation["max_detections"],"half":False,"augment":False,"agnostic_nms":False,"rect":False})
        self.assertEqual(record["role"],"target_operational")
        state=ModelLake(self.project_storage).snapshot()
        self.assertEqual(state["schema_version"],4)
        self.assertEqual(state["events"][-1]["campaign"],record)
        self.assertIsNone(state["active"])
        self.assertIsNone(state["baseline"])
        with self.assertRaises(ModelLakeError):
            self.lake.begin_operational_campaign(**{**args,"revision":3})
        # Another staged checkpoint cannot downgrade the event schema.
        self.lake.stage_weights(self.data,self.digest,name="Another import",revision=3)
        self.assertEqual(self.lake.snapshot()["schema_version"],4)
        # Replacing a retained declaration without changing its commitment
        # must fail on reopen, even with a recomputed registry envelope.
        state=self.lake.snapshot()
        state.pop("capacity")
        state["events"][2]["campaign"]["criteria"]["min_ap_ppm"]=1
        with self.lake._locked() as directory:
            self.lake._write_registry(directory,state)
        with self.assertRaises(ModelLakeError):
            self.lake.snapshot()

    def test_operational_reservation_cannot_be_issued_after_target_evaluation_submission(self):
        import uuid
        from core.trainer import training_submission_store as receipts
        partition,intent,store,criteria,evaluation=self._operational_preparation()
        request={"project_scope":self.project_storage.scope_id,"submission_id":uuid.uuid4().hex,
                 "preparation":intent,"dataset":"independent_test","snapshot_id":partition["test_snapshot_id"],
                 "profile":"trusted-local-v1","device":"cpu","settings":evaluation}
        receipts.accept(store,kind="evaluation",intent=request)
        receipts.transition(store,request["submission_id"],1,"preparing")
        receipts.transition(store,request["submission_id"],2,"failed",error="provider_preflight_failed")
        preflight=self.lake.operational_preconditions()
        self.assertFalse(preflight["can_declare"])
        self.assertTrue(preflight["reasons"])
        with self.assertRaisesRegex(ModelLakeError,"campaign_history_unverified"):
            self.lake.begin_operational_campaign(intake_id=self.row["id"],partition_id=partition["partition_id"],
                preparation_id=intent["submission_id"],criteria=criteria,settings=evaluation,
                reviewed=True,independence_attested=True,reason="Too late",revision=2)
        self.assertEqual(self.lake.snapshot()["revision"],2)


    def test_operational_adoption_and_rollback_replay_from_portable_evidence(self):
        """Synthetic positive decisions; no model objects or native inference."""
        from copy import deepcopy
        from contextlib import contextmanager
        from datetime import datetime, timedelta
        from unittest.mock import patch
        import uuid
        from core.trainer import operational_campaign as campaign, training_submission_store as submissions
        from core.trainer.model_lake_evidence import replay, replay_intake
        from core.trainer.model_lake_science import _projection
        from core.trainer.storage_resources import _run_state, _references
        from core.trainer.training_history_deletion import _blockers

        partition,intent,store,criteria,settings=self._operational_preparation()
        record=self.lake.begin_operational_campaign(intake_id=self.row["id"],
            partition_id=partition["partition_id"],preparation_id=intent["submission_id"],
            criteria=criteria,settings=settings,reviewed=True,independence_attested=True,
            reason="Reviewed independent target population",revision=2)
        scope=self.project_storage.scope_id
        before=self.lake.snapshot()
        declaration=before["events"][-1]
        _,ready=_run_state(self.project_storage,store)
        references,_=_references([],[],before)
        self.assertTrue(any(r["id"]==record["id"] and r["live"] for r in
            references[("provider_publication",record["preparation"]["publication_id"])]))
        entries=[dict(kind="submission",id=intent["submission_id"],revision=ready[0]["revision"],
                      run_id=None,run_revision=None)]
        self.assertIn({"code":"reserved_operational_preparation","id":record["id"]},
            _blockers([],ready,before,entries,{"revision":0,"entries":[]}))
        def when(seconds):
            return (datetime.fromisoformat(declaration["at"])+timedelta(seconds=seconds)).isoformat(
                timespec="microseconds").replace("+00:00","Z")
        eval_plan=self.plan_for("evaluate")
        publication=dataset_preparation.prepare_detection_dataset(eval_plan,destination=self.destination)
        request=adapter.create_tensor_evaluation_request(eval_plan,project=self.project_storage,
            publication_id=publication.publication_id,settings=settings,snapshot_id=partition["test_snapshot_id"])
        execution=request.to_dict()
        assets=dict(request.inputs)
        proof=self._portable_evaluation(execution,assets,store_id=record["store_id"],when=when(1))
        a_id=proof["run"]["output_sha256"]
        first=_projection(proof,replay_intake(proof,self.row,scope,a_id))
        with patch("core.trainer.model_lake_evidence.capture_intake",return_value=first):
            self.lake.attach_intake(self.row["id"],proof["run"]["run_id"],revision=3)
        adapt_plan=self.plan_for("adapt")
        adapt_pub=dataset_preparation.prepare_detection_dataset(adapt_plan,destination=self.destination,reuse=True)
        self.assertEqual(adapt_pub.publication_id,record["preparation"]["publication_id"])
        plan=adapt_plan.to_dict()
        data=b"operational synthetic checkpoint"
        digest=hashlib.sha256(data).hexdigest()
        source_assets=dict(adapt_pub.assets)
        source={
            "run_id":uuid.uuid4().hex,"store_id":record["store_id"],"role":"last",
            "sha256":digest,"bytes":len(data),"output_sha256":"a"*64,"request_sha256":"b"*64,
            "publication_id":adapt_pub.publication_id,"manifest_sha256":hashlib.sha256(adapt_pub.manifest).hexdigest(),
            "plan":plan,"software":execution["software"],"classes":["crack"],"platform":"windows",
            "execution_profile":"trusted-local-v1","device":"cpu","recipe_profile":SMOKE_RECIPE,
            "train_images":{m:hashlib.sha256(source_assets[m+".png"]).hexdigest()
                            for m in plan["split_plan"]["train_member_ids"]},
            "epoch":None,"metrics":None,"effective_settings":None}
        @contextmanager
        def training(project,run_id,role):
            from core.trainer.training_workspace import _write
            yield source,lambda directory,pending:_write(directory,pending,data)
        with patch("core.trainer.model_lake.capture_training",training):
            child=self.lake.register(source["run_id"],"last")
        child_exec=deepcopy(execution)
        child_exec["plan"]=plan
        child_exec["evaluation"]={k:v for k,v in execution["evaluation"].items()
            if k not in ("intake_id","source_publication_id","source_manifest_sha256")}
        child_exec["evaluation"].update(schema_version=3,source_run_id=source["run_id"],
            source_output_sha256=source["output_sha256"],checkpoint_role="last",
            checkpoint_sha256=digest,checkpoint_bytes=len(data),model_version_id=child["id"])
        child_exec["artifact_policy"]["binding"].update(plan_digest=plan["plan_digest"],checkpoint_sha256=digest)
        child_assets={**assets,"yolov8n.pt":data}
        child_exec["files"]=[[name,len(value),hashlib.sha256(value).hexdigest()]
                             for name,value in sorted(child_assets.items())]
        child_proof=self._portable_evaluation(child_exec,child_assets,store_id=record["store_id"],
                                                positive=True,when=when(3))
        v_id=child_proof["run"]["output_sha256"]
        second=_projection(child_proof,replay(child_proof,source,child["id"],scope,v_id))
        with patch("core.trainer.model_lake_science.evidence",return_value=second):
            self.lake.attach(child["id"],child_proof["run"]["run_id"],revision=5)

        # This is a synthetic positive-authority test. It substitutes training
        # capture, intake evaluation capture, registered evaluation capture and
        # live run-store enumeration; it exercises real portable proof replay,
        # population seals, chronology, decision transitions and reopening.
        def evaluation_receipt(entry,extra,seconds):
            item={"project_scope":scope,"submission_id":uuid.uuid4().hex,
                  "dataset":"independent_test","snapshot_id":partition["test_snapshot_id"],
                  "profile":"trusted-local-v1","device":"cpu","settings":settings,**extra}
            return {"scope_id":scope,"store_id":record["store_id"],"kind":"evaluation","intent":item,
                    "phase":"associated","run_id":entry["result"]["run_id"],"submission_id":item["submission_id"],
                    "intent_sha256":submissions._digest({"kind":"evaluation","intent":item}),
                    "publication_id":entry["proof"]["execution"]["publication_id"],"retry_of":None,
                    "created_at":when(seconds)}
        ar=evaluation_receipt(first,{"preparation":intent},1)
        tr={**ready[0],"run_id":source["run_id"],"phase":"associated",
            "publication_id":adapt_pub.publication_id}
        vr=evaluation_receipt(second,{"source_run_id":source["run_id"],"checkpoint_role":"last",
                                       "model_version_id":child["id"]},3)
        def run_for(entry,receipt):
            p=entry["proof"]
            return {**p["run"],"evaluation":p["execution"]["evaluation"],"plan":p["execution"]["plan"],
                    "submission":submissions.binding(receipt),"result":{key:p["run"][key]
                        for key in ("output_sha256","request_sha256")}}
        runs=[run_for(first,ar),{"run_id":source["run_id"],"scope_id":scope,"store_id":record["store_id"],
            "state":"SUCCEEDED","plan":plan,"created_at":when(2),"finished_at":when(2),
            "submission":submissions.binding(tr),"result":{key:source[key] for key in ("output_sha256","request_sha256")}},
            run_for(second,vr)]
        args=(record["id"],a_id,child["id"],v_id)
        before=self.lake.snapshot()
        with patch("core.trainer.storage_resources._run_state",return_value=(runs,[ar,tr,vr,vr])):
            with self.assertRaisesRegex(ModelLakeError,"campaign_history_unverified"):
                self.lake.operational_assessment(*args,revision=6)
        with patch("core.trainer.storage_resources._run_state",return_value=(runs,[ar,tr,{**vr,"created_at":when(-1)}])):
            with self.assertRaisesRegex(ModelLakeError,"campaign_history_unverified"):
                self.lake.operational_assessment(*args,revision=6)
        with patch("core.trainer.storage_resources._run_state",return_value=(runs,[ar,tr,vr])):
            result=self.lake.operational_assessment(*args,revision=6)
            self.assertTrue(result["eligible"],result)
            self.assertEqual(result["retention"],"unknown")
            self.assertEqual(result["independence"],"operator_attested_target")
            self.assertEqual(result["statistical_adequacy"],"missing")
            # Exercise the decision calculation with a synthetic retained upstream
            # source whose training hashes contain this target. The separate
            # IntakeTests case verifies actual transfer/conversion custody.
            contaminated=deepcopy(self.row)
            upstream=deepcopy(source)
            target_hash=next(iter(first["contract"]["images"].values()))
            upstream["train_images"]={next(iter(source["train_images"])):target_hash}
            contaminated["origin"]={"kind":"transfer","chain":[{"id":"d"*64,"source":upstream}]}
            conflict=campaign._report(record,declaration["at"],6,first,child,second,
                [{"run":run,"receipt":receipt} for run,receipt in zip(runs,[ar,tr,vr])],contaminated)
            self.assertFalse(conflict["eligible"],conflict)
            self.assertIn("upstream_training_overlap",conflict["conflicts"])
            self.assertEqual(conflict["independence"],"conflict")
            self.assertEqual(self.lake.snapshot(),before)
            for report,ack,code in (("f"*64,True,"stale_assessment"),
                (result["id"],False,"campaign_declaration_required")):
                with self.assertRaisesRegex(ModelLakeError,code):
                    self.lake.adopt_operational(*args,report,revision=6,
                        reason="Explicit decision",limitations_acknowledged=ack)
            adopted=self.lake.adopt_operational(*args,result["id"],revision=6,
                reason="Explicit operational decision",limitations_acknowledged=True)
        self.assertEqual(adopted["selection"]["id"],child["id"])
        self.assertEqual(adopted["selection"]["evaluation_settings"],settings)
        self.assertEqual(adopted["selection"]["device"],"cpu")
        self.assertEqual(ModelLake(self.project_storage).snapshot()["active"],child["id"])
        self.assertIsNone(self.lake.snapshot()["baseline"])
        rollback=self.lake.rollback_operational(revision=7,reason="Restore original")
        self.assertEqual(rollback["selection"]["kind"],"intake")
        self.assertEqual(rollback["selection"]["id"],self.row["id"])
        self.assertEqual(rollback["selection"]["evaluation_settings"],settings)
        state=ModelLake(self.project_storage).snapshot()
        self.assertIsNone(state["active"])
        self.assertIsNone(state["baseline"])
        self.assertEqual(state["versions"][child["id"]]["status"],"superseded")
        with self.lake._locked() as directory:
            anchor=campaign.anchor_entry(self.lake,directory,self.lake._read(directory))
            self.assertEqual(anchor["source"]["sha256"],self.digest)
        self.assertEqual((self.lake.root/(self.digest+".safetensors")).read_bytes(),self.data)
        with self.assertRaisesRegex(ModelLakeError,"operational_adoption_required"):
            self.lake.select(child["id"],revision=8,reason="Bypass")
        state.pop("capacity")
        state["events"][6]["report"]["eligible"]=False
        with self.lake._locked() as directory:
            self.lake._write_registry(directory,state)
        with self.assertRaises(ModelLakeError):
            self.lake.snapshot()

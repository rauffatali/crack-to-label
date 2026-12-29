"""Immutable preparation request data; deliberately no executable runner or worker."""

from dataclasses import dataclass, field
import json

from core.trainer import provider_dataset_publication as publication
from core.trainer import training_plan as plans
from .dataset_preparation import _target, matches_preparation


@dataclass(frozen=True, slots=True)
class InertDetectionRequest:
    description: bytes
    execution_enabled: bool = field(default=False, init=False)
    can_start_training: bool = field(default=False, init=False)

    def __post_init__(self):
        if type(self.description) is not bytes or len(self.description) > publication.MAX_METADATA_BYTES:
            publication._fail("invalid_inert_request")
        try:
            value = json.loads(self.description)
            if (set(value) != {"schema_version", "kind", "publication_id", "manifest_sha256",
                               "plan", "execution_enabled", "can_start_training"}
                    or value["schema_version"] != 1
                    or value["kind"] != "inert_ultralytics_detection_request"
                    or value["execution_enabled"] is not False
                    or value["can_start_training"] is not False
                    or publication.canonical(value) != self.description):
                publication._fail("invalid_inert_request")
            publication._id(value["publication_id"])
            publication._id(value["manifest_sha256"])
            owned = plans.training_plan_from_dict(value["plan"])
            _target(owned.to_dict())
        except (ValueError, TypeError, KeyError):
            publication._fail("invalid_inert_request")


@publication._errors
def create_inert_request(plan, *, destination, publication_id):
    """Verify committed preparation without resolving weights or invoking a model."""
    plans.validate_training_plan_value(plan)
    _target(plan.to_dict())
    dataset = publication.read_publication(destination, publication_id)
    if dataset is None:
        publication._fail("publication_not_committed")
    metadata = json.loads(dataset.manifest)
    if metadata["provenance"]["plan"] != plan.to_dict():
        publication._fail("plan_binding_mismatch")
    return InertDetectionRequest(publication.canonical({
        "schema_version": 1, "kind": "inert_ultralytics_detection_request",
        "publication_id": publication_id, "manifest_sha256": publication.digest(dataset.manifest),
        "plan": plan.to_dict(), "execution_enabled": False, "can_start_training": False}))


def validate_execution_request(request, *, project):
    """Bind sealed publication and opaque checkpoint bytes; never deserialize weights."""
    import hashlib
    from core.trainer import training_run as run
    from core.trainer import training_workspace as workspace
    from core.trainer.training_initialization import parent_of
    from core.trainer.training_continuation import continuation_of, validate_source
    from .model_support import resolve_model_target
    if type(request) is not workspace.ExecutionRequest:
        run._fail("provider_preflight_failed")
    try:
        value = request.to_dict()
        plan = plans.training_plan_from_dict(value["plan"])
        target = resolve_model_target(plan.model_identity)
        model = value["model"]
        run._fields(model, ("resource_name", "checkpoint_input"))
        if (model != {"resource_name": target.resource_name, "checkpoint_input": target.resource_name}
                or value["recipe"] != plan.to_dict()["training_config"]):
            run._fail("provider_preflight_failed")
        inputs = dict(request.inputs)
        checkpoint = inputs.pop(target.resource_name, None)
        dataset = publication.read_publication(project.provider_dataset_destination(), value["publication_id"],
                                               expected_assets=tuple(inputs.items()), include_assets=False)
        from core.trainer.training_capacity import local_research
        if (dataset is None or publication.digest(dataset.manifest) != value["manifest_sha256"]
                or not matches_preparation(json.loads(dataset.manifest)["provenance"], value["plan"],
                    local=local_research(value), selection=(value.get("evaluation") or {}).get("selection"))):
            run._fail("provider_preflight_failed")
        from core.trainer.evaluation import checkpoint_binding
        size, digest = checkpoint_binding(value)
        if (type(checkpoint) is not bytes or len(checkpoint) != size
                or hashlib.sha256(checkpoint).hexdigest() != digest):
            run._fail("provider_preflight_failed")
        from core.trainer.training_initialization import tensor_of
        source = tensor_of(value["plan"])
        if source and ("evaluation" not in value or value["evaluation"]["schema_version"] == 4):
            from core.trainer.model_lake import ModelLake
            descriptor, original = ModelLake(project).tensor_initialization(source["version_id"], digest,
                model=plan.model_identity, classes=plan.split_plan.class_map_digest, operation=source["operation"])
            if descriptor != source or original != checkpoint:
                run._fail("provider_preflight_failed")
        if "evaluation" in value:
            evaluation = value["evaluation"]
            if evaluation.get("ranking_version") == 1:
                from core.trainer.evaluation import evaluation_members
                from .rank_evidence import require_capacity
                from .pixel_evaluation import json_labels
                require_capacity(len(evaluation_members(value)), evaluation["settings"]["max_detections"],
                                 classes=len(json_labels(inputs["data.yaml"])), segmentation=target.task=="segment")
            if evaluation["schema_version"] >= 2:
                from .pixel_evaluation import preflight_pixels
                if (evaluation["pixel_mode"] == "per_class") != (target.task == "segment"):
                    run._fail("provider_preflight_failed")
                if preflight_pixels(value, inputs) != evaluation["max_image_pixels"]:
                    run._fail("provider_preflight_failed")
            if evaluation["schema_version"] != 4:
                _validate_evaluation_source(project, value)
            elif evaluation["dataset"] == "independent_test":
                _validate_tensor_evaluation_population(project, plan, value)
        elif continuation_of(value["plan"]) is not None:
            validate_source(project, value)
        elif parent := parent_of(value["plan"]):
            from core.trainer.model_lake import ModelLake

            descriptor, _ = ModelLake(project).registered_initialization(parent["version_id"], parent["role"])
            if (descriptor != parent or value.get("artifact_policy", {}).get("schema_version") not in workspace.SCIENTIFIC_POLICY_VERSIONS
                    or any(value.get("software", {}).get(key) != parent[key]
                           for key in ("ultralytics_version", "torch_version"))):
                run._fail("provider_preflight_failed")
        return target
    except (publication.PublicationError, ValueError, KeyError, TypeError, AttributeError):
        run._fail("provider_preflight_failed")


def _software_identity():
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path
    import sys
    import tomllib

    manifest = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if manifest.is_file():
        with manifest.open("rb") as stream:
            application_version = tomllib.load(stream)["project"]["version"]
    else:
        try:
            application_version = version("crack-to-label")
        except PackageNotFoundError:
            application_version = None
    return {"application_version": application_version,
            "python_version": ".".join(str(item) for item in sys.version_info[:3]),
            "ultralytics_version": "8.4.2", "torch_version": "2.8.0+cu126"}


def create_trusted_local_request(plan, *, project, publication_id, checkpoint, recipe_profile,
                                 device_uuid=None, scientific_results=False):
    """Build explicit, bounded execution intent from committed application data.

    The caller supplies immutable checkpoint bytes, not a path or a command.
    This factory neither creates a run nor launches a process; native admission
    and device sampling remain the supervisor's responsibility.
    """
    return _create_pinned_request(plan, project=project, publication_id=publication_id,
                                  checkpoint=checkpoint, recipe_profile=recipe_profile,
                                  trusted_local=True, device_uuid=device_uuid, scientific_results=scientific_results)


def create_strict_cpu_request(plan, *, project, publication_id, checkpoint, recipe_profile, scientific_results=False,
                              cpu_policy=None):
    """Construct a strict CPU request with the application's trusted checkpoint pins."""
    return _create_pinned_request(plan, project=project, publication_id=publication_id,
                                  checkpoint=checkpoint, recipe_profile=recipe_profile,
                                  trusted_local=False, scientific_results=scientific_results, cpu_policy=cpu_policy)


def _create_pinned_request(plan, *, project, publication_id, checkpoint, recipe_profile,
                           trusted_local, device_uuid=None, scientific_results=False, evaluation=None, cpu_policy=None):
    import hashlib
    from core.trainer import training_run as run, training_workspace as workspace
    from core.trainer import training_capacity as capacity, training_trusted_local as trusted
    from core.trainer.training_gpu import TRUSTED_PROFILE
    from .model_support import resolve_model_target
    from core.trainer.training_initialization import validate_pinned_origin

    try:
        plans.validate_training_plan_value(plan)
        if recipe_profile == capacity.EXTENDED_RESEARCH_RECIPE:
            capacity.validate_extended_plan(plan, profile=trusted.PROFILE if trusted_local else None,
                                            accelerated=device_uuid is not None)
        target = resolve_model_target(plan.model_identity)
        retain_resume = (trusted_local and scientific_results and evaluation is None
                         and recipe_profile == capacity.LOCAL_RESEARCH_RECIPE)
        wire = plan.to_dict()
        identity = wire["checkpoint_identity"]
        validate_pinned_origin(wire, target.resource_name, allow_tensor=trusted_local)
        size = identity["byte_count"] if evaluation is None else evaluation["checkpoint_bytes"]
        digest = identity["sha256"] if evaluation is None else evaluation["checkpoint_sha256"]
        if type(checkpoint) is not bytes or len(checkpoint) != size or hashlib.sha256(checkpoint).hexdigest() != digest:
            run._fail("provider_preflight_failed")
        destination = project.provider_dataset_destination()
        if recipe_profile == capacity.LOCAL_RESEARCH_RECIPE:
            metadata_only = publication.read_publication(destination, publication_id, include_assets=False)
            if metadata_only is None:
                run._fail("provider_preflight_failed")
            from core.trainer.training_research_settings import effective_image_size
            settings = wire.get("research_settings")
            image_size = effective_image_size(settings)
            capacity.local_resource_preflight(project.trainer_root,
                data_bytes=sum(row["size"] for row in json.loads(metadata_only.manifest)["files"]),
                model=target.resource_name, batch=wire["training_config"]["batch_size"],
                image_size=image_size, accelerated=device_uuid is not None, retain_resume=retain_resume)
        dataset = publication.read_publication(destination, publication_id)
        if dataset is None or not matches_preparation(json.loads(dataset.manifest)["provenance"], wire,
                local=recipe_profile == capacity.LOCAL_RESEARCH_RECIPE,
                selection=(evaluation or {}).get("selection")):
            run._fail("provider_preflight_failed")
        manifest_sha256 = publication.digest(dataset.manifest)
        inputs = tuple(sorted((*dataset.assets, (target.resource_name, checkpoint))))
        envelope = capacity.production_envelope(target.resource_name)
        roles = capacity.PRODUCTION_ROLE_CEILINGS | {"checkpoint": envelope.checkpoint}
        if scientific_results:
            roles = capacity.scientific_roles(envelope.checkpoint)
        if retain_resume:
            roles["resume"] = envelope.file
        if evaluation is not None:
            roles = {role: roles[role] for role in ("metrics", "summary")}
        value = {
            "schema_version": 3 if trusted_local else 1, "kind": run.PROVIDER_KIND,
            "plan": wire, "publication_id": publication_id, "manifest_sha256": manifest_sha256,
            "model": {"resource_name": target.resource_name, "checkpoint_input": target.resource_name},
            "recipe": wire["training_config"], "recipe_profile": recipe_profile,
            "files": [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in inputs],
            "artifact_policy": {
                "schema_version": 5 if retain_resume else 4 if scientific_results else 3,
                "roles": roles, "aggregate_bytes": sum(roles.values()),
                "max_artifacts": len(roles), "required_roles": (["last", "metrics", "resume", "summary"] if retain_resume
                    else ["metrics", "summary"] if scientific_results else sorted(roles)),
                "checkpoint_selection": "none" if evaluation is not None else
                "framework_roles" if scientific_results else "opaque_bytes",
                "binding": {"plan_digest": wire["plan_digest"], "publication_id": publication_id,
                            "manifest_sha256": manifest_sha256, "checkpoint_sha256": digest},
            },
            "producer_staging": {"schema_version": 1, "capacity_bytes": capacity.retained_staging_bytes(envelope, resume=retain_resume),
                                 "inode_limit": capacity.PRODUCTION_STAGING_INODES},
        }
        if scientific_results:
            value["software"] = _software_identity()
        if evaluation is not None:
            from .pixel_evaluation import preflight_pixels
            value["evaluation"] = evaluation
            evaluation["max_image_pixels"] = preflight_pixels(value, dict(dataset.assets))
        if trusted_local:
            value["execution_profile"] = trusted.PROFILE
        if cpu_policy is not None:
            value["cpu_policy"] = cpu_policy
        if device_uuid is not None:
            value["accelerator"] = {"kind": "cuda", "device_uuid": device_uuid, "profile": TRUSTED_PROFILE}
        request = workspace.ExecutionRequest(run._canonical(value), inputs)
        capacity.production_budget(request)
        validate_execution_request(request, project=project)
        return request
    except (publication.PublicationError, ValueError, KeyError, TypeError, AttributeError) as error:
        if isinstance(error, run.TrainingRunError):
            raise
        run._fail("provider_preflight_failed")

def _tensor_evaluation_source(project, plan, publication_id, recipe):
    """Resolve the original sealed training publication, not the held-out copy."""
    from core.trainer import training_run as run

    source = publication.read_publication(project.provider_dataset_destination(), publication_id, include_assets=False)
    if source is None or not matches_preparation(json.loads(source.manifest)["provenance"],
                                                  plan.to_dict(), local=False, selection=None):
        run._fail("provider_preflight_failed")
    return {"publication_id": publication_id, "manifest_sha256": publication.digest(source.manifest),
            "recipe_profile": recipe}


def _validate_tensor_evaluation_population(project, plan, value):
    from core.trainer import training_run as run

    intent = value["evaluation"]
    source = _tensor_evaluation_source(project, plan, intent["source_publication_id"], value["recipe_profile"])
    if (source["manifest_sha256"] != intent["source_manifest_sha256"]
            or source["publication_id"] == value["publication_id"]):
        run._fail("provider_preflight_failed")
    _validate_evaluation_population(project, value, source)


def create_tensor_evaluation_request(plan, *, project, publication_id, settings, snapshot_id=None):
    from core.trainer import training_run as run
    from core.trainer.training_initialization import tensor_of
    from .tensor_weights import tensor_recipe
    from core.trainer.model_lake import ModelLake

    source = tensor_of(plan.to_dict())
    if not source or source["operation"] != "evaluate":
        run._fail("provider_preflight_failed")
    descriptor, data = ModelLake(project).tensor_initialization(source["version_id"], source["checkpoint_sha256"],
        model=plan.model_identity, classes=plan.split_plan.class_map_digest, operation="evaluate")
    if descriptor != source:
        run._fail("provider_preflight_failed")
    from .rank_evidence import require_capacity
    from core.trainer.evaluation import validate_settings

    validate_settings(settings)
    from .model_support import resolve_model_target
    recipe = tensor_recipe(plan.to_dict())
    target = resolve_model_target(plan.model_identity)
    intent = {"schema_version": 4, "ranking_version": 1, "intake_id": source["version_id"], "dataset": "training_validation",
              "selection": None, "settings": settings, "pixel_mode": "per_class" if target.task=="segment" else "off", "max_image_pixels": 0,
              "checkpoint_bytes": len(data), "checkpoint_sha256": source["checkpoint_sha256"]}
    if snapshot_id is not None:
        run._sha(snapshot_id)
        original = _tensor_evaluation_source(project, plan, publication_id, recipe)
        held, selection = _independent_dataset(project, plan, original, snapshot_id)
        intent.update(dataset="independent_test", selection=selection,
                      source_publication_id=publication_id, source_manifest_sha256=original["manifest_sha256"])
        publication_id = held.publication_id
        require_capacity(len(selection["member_ids"]), settings["max_detections"], segmentation=target.task=="segment")
    else:
        require_capacity(len(plan.to_dict()["split_plan"]["validation_member_ids"]), settings["max_detections"], segmentation=target.task=="segment")
    return _create_pinned_request(plan, project=project, publication_id=publication_id, checkpoint=data,
        recipe_profile=recipe, trusted_local=True, device_uuid=None, scientific_results=True, evaluation=intent)


def _validate_evaluation_source(project, value):
    from core.trainer import training_run as run
    from core.trainer.training_run_store import TrainingRunStore
    from core.trainer.training_output_broker import PUBLISHED_NAMES
    from core.trainer.training_verified_output import open_verified_output

    intent = value["evaluation"]
    if "model_version_id" in intent:
        from core.trainer.model_lake import ModelLake
        entry = ModelLake(project).get(intent["model_version_id"])
        source = entry["source"]
        if (entry["status"] == "rejected" or source["plan"] != value["plan"]
                or (source["run_id"], source["role"], source["output_sha256"], source["bytes"], source["sha256"])
                != (intent["source_run_id"], intent["checkpoint_role"], intent["source_output_sha256"],
                    intent["checkpoint_bytes"], intent["checkpoint_sha256"])):
            run._fail("provider_preflight_failed")
        _validate_evaluation_population(project, value, source)
        return
    store = TrainingRunStore.open(project=project)
    source = store.get(intent["source_run_id"]).to_dict()
    if ("evaluation" in source or source["plan"] != value["plan"] or source["state"] != "SUCCEEDED"
            or source["result"]["output_sha256"] != intent["source_output_sha256"]):
        run._fail("provider_preflight_failed")
    with open_verified_output(store, source) as verified:
        execution = verified.execution(source)
        name = PUBLISHED_NAMES[intent["checkpoint_role"]]
        if (execution is None or execution["artifact_policy"]["schema_version"] not in (4, 5)
                or verified.rows.get(f"artifacts/{name}") != (intent["checkpoint_bytes"], intent["checkpoint_sha256"])):
            run._fail("provider_preflight_failed")
    _validate_evaluation_population(project, value, execution)


def _validate_evaluation_population(project, value, execution):
    from core.trainer import training_run as run

    intent = value["evaluation"]
    if intent["dataset"] == "training_validation":
        if (execution["publication_id"], execution["manifest_sha256"]) != (value["publication_id"], value["manifest_sha256"]):
            run._fail("provider_preflight_failed")
    else:
        plan = plans.training_plan_from_dict(value["plan"])
        dataset, selection = _independent_dataset(project, plan, execution, intent["selection"]["snapshot_id"],
                                                  expected_id=value["publication_id"],
                                                  registered="model_version_id" in intent)
        if (selection != intent["selection"] or dataset.publication_id != value["publication_id"]
                or publication.digest(dataset.manifest) != value["manifest_sha256"]):
            run._fail("provider_preflight_failed")


def _independent_dataset(project, plan, source, snapshot_id, *, expected_id=None, registered=False):
    from .dataset_preparation import prepare_independent_dataset
    from core.trainer.training_capacity import RESEARCH_RECIPES, LOCAL_RESEARCH_RECIPE
    from core.trainer import training_run as run
    from core.trainer.training_trusted_local import PROFILE as TRUSTED

    source_dataset = publication.read_publication(project.provider_dataset_destination(), source["publication_id"], include_assets=False)
    if source_dataset is None or publication.digest(source_dataset.manifest) != source["manifest_sha256"]:
        run._fail("provider_preflight_failed")
    return prepare_independent_dataset(plan, project=project, snapshot_id=snapshot_id, source_dataset=source_dataset,
        research="local" if source["recipe_profile"]==LOCAL_RESEARCH_RECIPE else source["recipe_profile"] in RESEARCH_RECIPES,
        expected_id=expected_id,
        # Keep the source recipe's input limits while accounting for the new
        # evaluation publication in the local project's storage budget.
        local_accounting=registered and source["execution_profile"] == TRUSTED)


def create_evaluation_request(*, project, source_run_id, role, dataset, settings, profile, device,
                              snapshot_id=None, model_version_id=None, cpu_policy=None):
    from core.trainer import evaluation, training_run as run
    from core.trainer.training_run_store import TrainingRunStore
    from core.trainer.training_output_broker import PUBLISHED_NAMES
    from core.trainer.training_verified_output import open_verified_output
    from core.trainer.training_trusted_local import PROFILE as TRUSTED, is_trusted_local
    from core.trainer import training_capacity as capacity
    from .model_support import resolve_model_target

    evaluation.validate_settings(settings)
    if (role not in ("best", "last") or dataset not in ("training_validation", "independent_test")
            or (snapshot_id is None) != (dataset == "training_validation")):
        run._fail("provider_preflight_failed")
    trusted = profile == TRUSTED
    if model_version_id is None:
        store = TrainingRunStore.open(project=project)
        source = store.get(source_run_id).to_dict()
        if "evaluation" in source:
            run._fail("provider_preflight_failed")
        plan = plans.training_plan_from_dict(source["plan"])
        target = resolve_model_target(plan.model_identity)
        with open_verified_output(store, source) as output:
            execution = output.execution(source)
            if (execution is None or execution.get("artifact_policy", {}).get("schema_version") not in (4, 5)
                    or trusted != is_trusted_local(execution) or (not trusted and device != "cpu")):
                run._fail("provider_preflight_failed")
            filename = PUBLISHED_NAMES[role]
            checkpoint = output.read("artifacts", filename, limit=capacity.production_envelope(target.resource_name).checkpoint)
            size, digest = output.rows[f"artifacts/{filename}"]
        output_digest = source["result"]["output_sha256"]
    else:
        from core.trainer.model_lake import ModelLake
        lake = ModelLake(project)
        entry = lake.get(model_version_id)
        execution = entry["source"]
        if ((source_run_id, role) != (execution["run_id"], execution["role"])
                or trusted != (execution["execution_profile"] == TRUSTED)
                or (not trusted and device != "cpu")):
            run._fail("provider_preflight_failed")
        plan = plans.training_plan_from_dict(execution["plan"])
        target = resolve_model_target(plan.model_identity)
        size, digest = execution["bytes"], execution["sha256"]
        with lake.checkpoint(model_version_id) as stream:
            checkpoint = stream.read(capacity.production_envelope(target.resource_name).checkpoint + 1)
        output_digest = execution["output_sha256"]
    selection = None
    publication_id = execution["publication_id"]
    if dataset == "independent_test":
        if execution["recipe_profile"] == capacity.EXTENDED_RESEARCH_RECIPE:
            capacity.validate_extended_plan(plan, profile=profile, accelerated=device != "cpu")
        run._sha(snapshot_id)
        prepared, selection = _independent_dataset(
            project, plan, execution, snapshot_id, registered=model_version_id is not None,
        )
        publication_id = prepared.publication_id
    intent = {"schema_version": 3 if model_version_id is not None else 2, "source_run_id": source_run_id, "selection": selection,
              "pixel_mode": "per_class" if target.task == "segment" else "off",
              "source_output_sha256": output_digest, "checkpoint_role": role,
              "checkpoint_sha256": digest, "checkpoint_bytes": size, "dataset": dataset, "settings": settings}
    if model_version_id is not None:
        intent["model_version_id"] = model_version_id
    from core.trainer.training_initialization import tensor_of
    # Match the imported evaluator's retained ranking witness for the qualified
    # detection child. Leave historical and other provider evaluations unchanged.
    if dataset == "independent_test" and trusted and device == "cpu" and tensor_of(plan.to_dict()):
        from .rank_evidence import require_capacity
        require_capacity(len(selection["member_ids"]), settings["max_detections"], segmentation=target.task=="segment")
        intent["ranking_version"] = 1
    return plan, _create_pinned_request(plan, project=project, publication_id=publication_id,
                                        checkpoint=checkpoint, recipe_profile=execution["recipe_profile"],
                                        trusted_local=trusted, device_uuid=None if device == "cpu" else device,
                                        scientific_results=True, evaluation=intent, cpu_policy=cpu_policy)

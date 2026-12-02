"""Immutable preparation request data; deliberately no executable runner or worker."""

from dataclasses import dataclass, field
import json

from core.trainer import provider_dataset_publication as publication
from core.trainer import training_plan as plans
from .dataset_preparation import _target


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
                                               expected_assets=tuple(inputs.items()))
        if (dataset is None or publication.digest(dataset.manifest) != value["manifest_sha256"]
                or json.loads(dataset.manifest)["provenance"]["plan"] != value["plan"]):
            run._fail("provider_preflight_failed")
        identity = plan.to_dict()["checkpoint_identity"]
        if (type(checkpoint) is not bytes or len(checkpoint) != identity["byte_count"]
                or hashlib.sha256(checkpoint).hexdigest() != identity["sha256"]
                or tuple(sorted(inputs.items())) != tuple(sorted(dataset.assets))):
            run._fail("provider_preflight_failed")
        return target
    except (publication.PublicationError, ValueError, KeyError, TypeError, AttributeError):
        run._fail("provider_preflight_failed")


def create_trusted_local_request(plan, *, project, publication_id, checkpoint, recipe_profile,
                                 device_uuid=None):
    """Build explicit, bounded execution intent from committed application data.

    The caller supplies immutable checkpoint bytes, not a path or a command.
    This factory neither creates a run nor launches a process; native admission
    and device sampling remain the supervisor's responsibility.
    """
    return _create_pinned_request(plan, project=project, publication_id=publication_id,
                                  checkpoint=checkpoint, recipe_profile=recipe_profile,
                                  trusted_local=True, device_uuid=device_uuid)


def create_strict_cpu_request(plan, *, project, publication_id, checkpoint, recipe_profile):
    """Construct a strict CPU request with the application's trusted checkpoint pins."""
    return _create_pinned_request(plan, project=project, publication_id=publication_id,
                                  checkpoint=checkpoint, recipe_profile=recipe_profile,
                                  trusted_local=False)


def _create_pinned_request(plan, *, project, publication_id, checkpoint, recipe_profile,
                           trusted_local, device_uuid=None):
    import hashlib
    from core.trainer import training_run as run, training_workspace as workspace
    from core.trainer import training_capacity as capacity, training_trusted_local as trusted
    from core.trainer.training_gpu import TRUSTED_PROFILE
    from .model_support import resolve_model_target
    from .checkpoint_catalog import matches

    try:
        plans.validate_training_plan_value(plan)
        target = resolve_model_target(plan.model_identity)
        wire = plan.to_dict()
        identity = wire["checkpoint_identity"]
        if (type(checkpoint) is not bytes
                or len(checkpoint) != identity["byte_count"]
                or hashlib.sha256(checkpoint).hexdigest() != identity["sha256"]
                or not matches(target.resource_name, identity["byte_count"], identity["sha256"])):
            run._fail("provider_preflight_failed")
        dataset = publication.read_publication(project.provider_dataset_destination(), publication_id)
        if dataset is None or json.loads(dataset.manifest)["provenance"]["plan"] != wire:
            run._fail("provider_preflight_failed")
        manifest_sha256 = publication.digest(dataset.manifest)
        inputs = tuple(sorted((*dataset.assets, (target.resource_name, checkpoint))))
        envelope = capacity.production_envelope(target.resource_name)
        roles = capacity.PRODUCTION_ROLE_CEILINGS | {"checkpoint": envelope.checkpoint}
        value = {
            "schema_version": 3 if trusted_local else 1, "kind": run.PROVIDER_KIND,
            "plan": wire, "publication_id": publication_id, "manifest_sha256": manifest_sha256,
            "model": {"resource_name": target.resource_name, "checkpoint_input": target.resource_name},
            "recipe": wire["training_config"], "recipe_profile": recipe_profile,
            "files": [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in inputs],
            "artifact_policy": {
                "schema_version": 3, "roles": roles, "aggregate_bytes": sum(roles.values()),
                "max_artifacts": len(roles), "required_roles": sorted(roles),
                "checkpoint_selection": "opaque_bytes",
                "binding": {"plan_digest": wire["plan_digest"], "publication_id": publication_id,
                            "manifest_sha256": manifest_sha256, "checkpoint_sha256": identity["sha256"]},
            },
            "producer_staging": {"schema_version": 1, "capacity_bytes": envelope.staging,
                                 "inode_limit": capacity.PRODUCTION_STAGING_INODES},
        }
        if trusted_local:
            value["execution_profile"] = trusted.PROFILE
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

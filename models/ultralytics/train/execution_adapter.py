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

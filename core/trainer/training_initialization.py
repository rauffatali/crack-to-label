"""Immutable initialization and registered parent lineage for Trainer plans."""

import hashlib

from .checkpoint_identity import canonical_json


OFFICIAL = "official_catalog"
REGISTERED = "registered_parent"
_PARENT_FIELDS = (
    "project_scope", "version_id", "role", "checkpoint_sha256", "checkpoint_bytes",
    "source_run_id", "source_store_id", "source_output_sha256", "source_plan_digest",
    "model_digest", "class_map_digest", "ultralytics_version", "torch_version",
)


def version_identity(scope, run_id, role, output_sha256, size, digest):
    return hashlib.sha256(canonical_json(
        ["model-lake-version-v1", scope, run_id, role, output_sha256, size, digest]
    )).hexdigest()


def describe_parent(scope, item):
    source = item["source"]
    plan = source["plan"]
    return {
        "schema_version": 1, "kind": REGISTERED, "project_scope": scope,
        "version_id": item["id"], "role": source["role"], "checkpoint_sha256": source["sha256"],
        "checkpoint_bytes": source["bytes"], "source_run_id": source["run_id"],
        "source_store_id": source["store_id"], "source_output_sha256": source["output_sha256"],
        "source_plan_digest": plan["plan_digest"], "model_digest": plan["model_identity"]["model_digest"],
        "class_map_digest": plan["split_plan"]["class_map_digest"],
        "ultralytics_version": source["software"]["ultralytics_version"],
        "torch_version": source["software"]["torch_version"],
    }


def parent_of(plan):
    value = plan.get("initialization")
    return value if value is not None and value["kind"] == REGISTERED else None


def validate(value, plan):
    from . import training_run as domain

    domain._integer(value.get("schema_version") if type(value) is dict else None, 1, 1)
    if value.get("kind") == OFFICIAL:
        domain._fields(value, ("kind", "schema_version"))
        return
    from .training_continuation import KIND, validate as validate_continuation
    if value.get("kind") == KIND:
        validate_continuation(value, plan)
        return
    domain._fields(value, ("kind", "schema_version", *_PARENT_FIELDS))
    for key in ("project_scope", "version_id", "checkpoint_sha256", "source_output_sha256",
                "source_plan_digest", "model_digest", "class_map_digest"):
        domain._sha(value[key])
    for key in ("source_run_id", "source_store_id"):
        domain._uuid(value[key])
    domain._integer(value["checkpoint_bytes"], 1, 160 << 20)
    checkpoint = plan["checkpoint_identity"]
    if (value["kind"] != REGISTERED or value["role"] not in ("best", "last")
            or value["ultralytics_version"] != "8.4.2" or value["torch_version"] != "2.8.0+cu126"
            or (value["checkpoint_bytes"], value["checkpoint_sha256"]) != (checkpoint["byte_count"], checkpoint["sha256"])
            or value["model_digest"] != plan["model_identity"]["model_digest"]
            or value["class_map_digest"] != plan["split_plan"]["class_map_digest"]
            or value["version_id"] != version_identity(value["project_scope"], value["source_run_id"], value["role"],
                                                        value["source_output_sha256"], value["checkpoint_bytes"],
                                                        value["checkpoint_sha256"])):
        domain._fail("provider_preflight_failed")


def validate_pinned_origin(plan, resource):
    from . import training_run as domain
    from models.ultralytics.train.checkpoint_catalog import matches

    identity = plan["checkpoint_identity"]
    from .training_continuation import continuation_of
    if parent_of(plan) is None and continuation_of(plan) is None and not matches(resource, identity["byte_count"], identity["sha256"]):
        domain._fail("provider_preflight_failed")


def validate_parent_output(parent, evidence):
    from . import training_run as domain

    if parent is None and evidence is None:
        return
    domain._fields(evidence, ("version_id", "sha256", "parameters_verified", "parameters_changed"))
    if parent is None or (evidence["version_id"], evidence["sha256"]) != (parent["version_id"], parent["checkpoint_sha256"]):
        domain._fail("provider_output_invalid")
    domain._integer(evidence["parameters_verified"], 1, 100000)
    domain._integer(evidence["parameters_changed"], 1, evidence["parameters_verified"])

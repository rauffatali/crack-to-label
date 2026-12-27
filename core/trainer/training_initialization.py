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


TENSOR = "imported_safetensors"


def tensor_of(plan):
    value = plan.get("initialization")
    return value if value is not None and value["kind"] == TENSOR else None


def weight_parent(plan):
    return parent_of(plan) or tensor_of(plan)


def describe_tensor(scope, row, model_digest, classes, operation):
    from models.ultralytics.train.tensor_weights import graph_spec
    from .model_intake import TENSOR_ORIGINS, graph_binding
    spec = graph_spec(model_digest)
    if row["origin"]["kind"] not in TENSOR_ORIGINS or operation not in ("adapt", "evaluate"):
        raise ValueError("invalid_tensor_operation")
    graph = graph_binding(row)
    if graph is not None and graph != {"model_digest":model_digest,"class_map_digest":classes,"blueprint":spec.blueprint}:
        raise ValueError("incompatible_tensor_source")
    version = 2 if graph is not None else 1
    binding = {"schema_version": version, "kind": TENSOR, "project_scope": scope,
               "version_id": row["id"], "checkpoint_sha256": row["sha256"], "checkpoint_bytes": row["bytes"],
               "model_digest": model_digest, "class_map_digest": classes, "operation": operation,
               "layout": row["origin"]["layout"], "blueprint": spec.blueprint, "profile": "trusted-local-v1",
               "device": "cpu", "ultralytics_version": "8.4.2", "torch_version": "2.8.0+cu126"}
    return {**binding, "binding": hashlib.sha256(canonical_json([f"tensor-source-v{version}", binding])).hexdigest()}


def validate_tensor(value, plan):
    from . import training_run as domain
    from models.ultralytics.train.tensor_weights import graph_spec
    for key in ("project_scope", "version_id", "layout"):
        domain._sha(value[key])
    checkpoint = plan["checkpoint_identity"]
    spec = graph_spec(plan["model_identity"]["model_digest"])
    row = {"id": value["version_id"], "sha256": checkpoint["sha256"], "bytes": checkpoint["byte_count"],
           "origin": {"kind": "imported", "layout": value["layout"]}}
    if value["schema_version"] == 2:
        row["origin"].update(kind="graph_imported",graph={"model_digest":spec.model_digest,
            "class_map_digest":plan["split_plan"]["class_map_digest"],"blueprint":spec.blueprint})
    expected = describe_tensor(value["project_scope"], row, spec.model_digest,
                               plan["split_plan"]["class_map_digest"], value["operation"])
    # The descriptor grammar is generalized, but historical v1 admission
    # continues to recognize only the previously supported target.
    from models.ultralytics.train.tensor_weights import RESOURCE
    from .training_capacity import production_envelope
    if ((value["schema_version"] == 1 and (spec.resource != RESOURCE or checkpoint["byte_count"] > 64 << 20))
            or (value["schema_version"] == 2 and checkpoint["byte_count"] > production_envelope(spec.resource).checkpoint)
            or canonical_json(expected) != canonical_json(value)):
        domain._fail("provider_preflight_failed")


def validate_tensor_execution(value):
    from . import training_run as domain
    from models.ultralytics.train.tensor_weights import tensor_recipe

    source = tensor_of(value["plan"])
    evaluation = value.get("evaluation")
    external = evaluation is not None and evaluation["schema_version"] == 4
    ranking = evaluation is not None and evaluation.get("ranking_version") == 1
    if source is None:
        if external or ranking:
            domain._fail("provider_preflight_failed")
        return
    if ranking:
        from models.ultralytics.train.tensor_weights import graph_spec
        if (evaluation["pixel_mode"]=="per_class") != (graph_spec(source["model_digest"]).task=="segment"):
            domain._fail("provider_preflight_failed")
    if evaluation is not None and not external:
        if (source["operation"] != "adapt" or evaluation["checkpoint_sha256"] == source["checkpoint_sha256"]
                or ranking and (evaluation["dataset"] != "independent_test"
                    or value.get("execution_profile") != source["profile"] or "accelerator" in value)):
            domain._fail("provider_preflight_failed")
        return
    if (source["operation"] != ("evaluate" if external else "adapt")
            or value.get("execution_profile") != source["profile"] or "accelerator" in value
            or value.get("recipe_profile") != tensor_recipe(value["plan"])
            or value.get("artifact_policy", {}).get("schema_version") != 4
            or any(value.get("software", {}).get(key) != source[key] for key in ("ultralytics_version", "torch_version"))
            or external and (evaluation["intake_id"] != source["version_id"]
                or any(evaluation[key] != source[key] for key in ("checkpoint_bytes", "checkpoint_sha256")))):
        domain._fail("provider_preflight_failed")


def validate(value, plan):
    from . import training_run as domain

    domain._integer(value.get("schema_version") if type(value) is dict else None, 1,
                    2 if type(value) is dict and value.get("kind") == TENSOR else 1)
    if value.get("kind") == TENSOR:
        try:
            validate_tensor(value, plan)
        except (KeyError, TypeError):
            domain._fail("provider_preflight_failed")
        return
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


def validate_pinned_origin(plan, resource, *, allow_tensor=False):
    from . import training_run as domain
    from models.ultralytics.train.checkpoint_catalog import matches

    if allow_tensor and (source := tensor_of(plan)):
        from models.ultralytics.train.tensor_weights import graph_spec
        validate_tensor(source, plan)
        if resource != graph_spec(source["model_digest"]).resource:
            domain._fail("provider_preflight_failed")
        return
    identity = plan["checkpoint_identity"]
    from .training_continuation import continuation_of
    if parent_of(plan) is None and continuation_of(plan) is None and not matches(resource, identity["byte_count"], identity["sha256"]):
        domain._fail("provider_preflight_failed")


def validate_parent_output(parent, evidence, *, settings=None):
    from . import training_run as domain

    if parent is None and evidence is None:
        return
    fields = ("version_id", "sha256", "parameters_verified", "parameters_changed")
    if parent and parent.get("kind") == TENSOR:
        fields += ("first_step",)
        domain._fields(evidence, fields)
        proof = evidence["first_step"]
        domain._fields(proof, ("optimizer", "groups", "warmup_epochs", "frozen", "mosaic", "fliplr"))
        domain._integer(proof["frozen"], 0, 100000)
        def probability(value):
            if type(value) is not str or len(value) > 32:
                return False
            try:
                number = float(value)
                return repr(number) == value and 0 <= number <= 1
            except ValueError:
                return False

        groups = proof["groups"]
        if (proof["optimizer"] != (settings["optimizer"] if settings else "SGD")
                or settings and (proof["mosaic"] != "0.0" or proof["fliplr"] != "0.0")
                or type(groups) is not list or not 1 <= len(groups) <= 16
                or proof["warmup_epochs"] != "0.0"
                or any(not probability(proof[k]) for k in ("mosaic", "fliplr"))):
            domain._fail("provider_output_invalid")
        for group in groups:
            domain._fields(group, ("parameters", "lr", "weight_decay"))
            domain._integer(group["parameters"], 1, 100000)
            if any(not probability(group[k]) for k in ("lr", "weight_decay")):
                domain._fail("provider_output_invalid")
    domain._fields(evidence, fields)
    if parent is None or (evidence["version_id"], evidence["sha256"]) != (parent["version_id"], parent["checkpoint_sha256"]):
        domain._fail("provider_output_invalid")
    domain._integer(evidence["parameters_verified"], 1, 100000)
    domain._integer(evidence["parameters_changed"], 1, evidence["parameters_verified"])

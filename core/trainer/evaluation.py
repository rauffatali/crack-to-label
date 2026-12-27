"""Immutable evaluation intent bound to a verified training checkpoint and validation split."""

from . import training_run as domain


DEFAULT_SETTINGS = {"image_size": 160, "batch_size": 2, "confidence_ppm": 1000, "iou_ppm": 700000,
                    "max_detections": 300, "seed": 0, "precision": "fp32"}


# A distinct prospective contract. Absence preserves every legacy setting,
# commitment and rectangular validator interpretation.
OPERATIONAL_INFERENCE_PROFILE = "square_letterbox_v1"


def validate_settings(value):
    fields = tuple(DEFAULT_SETTINGS)
    if type(value) is dict and "inference_profile" in value:
        fields += ("inference_profile",)
        if value["inference_profile"] != OPERATIONAL_INFERENCE_PROFILE:
            domain._fail("provider_preflight_failed")
    if type(value) is dict and "shape_metrics" in value:
        fields += ("shape_metrics",)
        validate_shape_profile(value["shape_metrics"])
    if type(value) is dict and "pixel_confidence_ppm" in value:
        fields += ("pixel_confidence_ppm",)
        domain._integer(value["pixel_confidence_ppm"], 1, 1000000)
    domain._fields(value, fields)
    for key, low, high in (("image_size", 96, 320), ("batch_size", 1, 2),
                           ("confidence_ppm", 1, 1000000), ("iou_ppm", 1, 1000000),
                           ("max_detections", 1, 300), ("seed", 0, 4294967295)):
        domain._integer(value[key], low, high)
    if value["image_size"] % 32 or value["precision"] != "fp32":
        domain._fail("provider_preflight_failed")


def validate_shape_profile(value):
    domain._fields(value, ("schema_version", "boundary_tolerance_pixels", "cldice_labels"))
    domain._integer(value["schema_version"], 1, 1)
    domain._integer(value["boundary_tolerance_pixels"], 1, 10)
    labels = value["cldice_labels"]
    if (type(labels) is not list or len(labels) > 16
            or any(type(label) is not str or not 1 <= len(label) <= 256 or label.strip() != label for label in labels)
            or labels != sorted(set(labels))):
        domain._fail("provider_preflight_failed")


def validate_intent(value):
    fields = ("schema_version", "source_run_id", "source_output_sha256", "checkpoint_role",
              "checkpoint_sha256", "checkpoint_bytes", "dataset", "settings")
    if type(value) is not dict:
        domain._fail("provider_preflight_failed")
    domain._integer(value.get("schema_version"), 1, 4)
    if value["schema_version"] == 4:
        fields = ("schema_version", "intake_id", "checkpoint_sha256", "checkpoint_bytes", "dataset", "settings")
        if value.get("dataset") == "independent_test":
            fields += ("source_publication_id", "source_manifest_sha256")
            if value.get("ranking_version") != 1:
                domain._fail("provider_preflight_failed")
    if value["schema_version"] >= 2:
        fields += ("selection", "pixel_mode", "max_image_pixels")
        if "ranking_version" in value:
            domain._integer(value["ranking_version"], 1, 1)
            fields += ("ranking_version",)
    if value["schema_version"] == 3:
        fields += ("model_version_id",)
    domain._fields(value, fields)
    if value["schema_version"] == 3:
        domain._sha(value["model_version_id"])
    if value["schema_version"] == 4:
        domain._sha(value["intake_id"])
        if value["dataset"] == "independent_test":
            domain._sha(value["source_publication_id"])
            domain._sha(value["source_manifest_sha256"])
    else:
        domain._uuid(value["source_run_id"])
        domain._sha(value["source_output_sha256"])
    domain._sha(value["checkpoint_sha256"])
    domain._integer(value["checkpoint_bytes"], 1, 160 << 20)
    if value["schema_version"] != 4 and value["checkpoint_role"] not in ("best", "last"):
        domain._fail("provider_preflight_failed")
    if value["schema_version"] == 1:
        if value["dataset"] != "training_validation":
            domain._fail("provider_preflight_failed")
    else:
        if value["pixel_mode"] not in ("off", "per_class"):
            domain._fail("provider_preflight_failed")
        domain._integer(value["max_image_pixels"], 1 if value["pixel_mode"] == "per_class" else 0,
                        4 << 20 if value["pixel_mode"] == "per_class" else 0)
        if value["dataset"] == "independent_test":
            selection = value["selection"]
            domain._fields(selection, ("snapshot_id", "member_ids"))
            domain._sha(selection["snapshot_id"])
            members = selection["member_ids"]
            if type(members) is not list or not 1 <= len(members) <= 95:
                domain._fail("provider_preflight_failed")
            for member in members:
                domain._sha(member)
            if members != sorted(set(members)):
                domain._fail("provider_preflight_failed")
        elif value["dataset"] != "training_validation" or value["selection"] is not None:
            domain._fail("provider_preflight_failed")
    validate_settings(value["settings"])
    if ({"shape_metrics", "pixel_confidence_ppm"}.intersection(value["settings"])
            and (value["schema_version"] < 2 or value.get("pixel_mode") != "per_class")):
        domain._fail("provider_preflight_failed")


def evaluation_members(execution):
    evaluation = execution["evaluation"]
    if evaluation["dataset"] == "independent_test":
        return tuple(evaluation["selection"]["member_ids"])
    return tuple(execution["plan"]["split_plan"]["validation_member_ids"])


def checkpoint_binding(execution):
    evaluation = execution.get("evaluation")
    if evaluation is not None:
        return evaluation["checkpoint_bytes"], evaluation["checkpoint_sha256"]
    checkpoint = execution["plan"]["checkpoint_identity"]
    return checkpoint["byte_count"], checkpoint["sha256"]


def _adaptation_comparison(left, right):
    """Compare an intake with its immediate adapted child; never authorize adoption."""
    from .training_initialization import TENSOR

    a, b = (left, right) if "intake_id" in left["evaluation"] else (right, left)
    first, second = a["evaluation"], b["evaluation"]
    original = a["provenance"].get("initialization") or {}
    parent = b["provenance"].get("initialization") or {}
    result = {"comparison_kind": "adaptation", "independence": "unknown",
              "retention": "unknown", "eligible": False}
    differences = []
    if (a.get("verification"), b.get("verification")) != ("verified", "verified"):
        differences.append("verification")
    if not a.get("project_scope") or a.get("project_scope") != b.get("project_scope"):
        differences.append("project_scope")
    keys = ("project_scope", "version_id", "checkpoint_sha256", "checkpoint_bytes",
            "model_digest", "class_map_digest", "layout", "blueprint")
    if (original.get("kind") != TENSOR or parent.get("kind") != TENSOR
            or original.get("operation") != "evaluate" or parent.get("operation") != "adapt"
            or any(key not in original or original[key] != parent.get(key) for key in keys)
            or original.get("project_scope") != a.get("project_scope")
            or original.get("version_id") != first.get("intake_id")
            or original.get("checkpoint_sha256") != first.get("checkpoint_sha256")
            or original.get("checkpoint_bytes") != first.get("checkpoint_bytes")
            or not second.get("source_run_id") or not second.get("source_output_sha256")
            or second.get("checkpoint_role") not in ("best", "last")):
        differences.append("checkpoint_lineage")
    if first.get("checkpoint_sha256") == second.get("checkpoint_sha256"):
        differences.append("identical_checkpoint")
    if first.get("dataset") != "independent_test" or second.get("dataset") != "independent_test":
        differences.append("dataset_role")
    if any(v["evaluation"].get("ranking_version") != 1 or v["metrics"].get("schema_version") != 4
           for v in (a, b)):
        differences.append("ranking_evidence")

    def scientific(value):
        intent, evidence, provenance = value["evaluation"], value["population"], value["provenance"]
        return {"dataset_members_and_annotations": evidence["digest"],
                "class_mapping": evidence["labels"], "target_contract": evidence["target_contract"],
                "task": provenance["task_identity"], "geometry": provenance["geometry_policy"],
                "settings": intent["settings"], "algorithm": value["algorithm"],
                "pixel_mode": intent.get("pixel_mode", "off"),
                "framework": provenance["framework_version"]}

    first, second = scientific(a), scientific(b)
    differences.extend(key for key in first if first[key] != second[key])
    if differences:
        return {**result, "classification": "incompatible", "differences": differences}
    environment = ("device", "execution_profile", "platform", "torch_version", "software")
    differences = [key for key in environment if a["provenance"].get(key) != b["provenance"].get(key)]
    return {**result, "classification": "environment_differences" if differences else "strict",
            "differences": differences}


def comparison(left, right):
    """Classify two verified result projections on their scientific and runtime provenance."""
    if left.get("kind") != "evaluation" or right.get("kind") != "evaluation":
        return {"classification": "incompatible", "differences": ["evaluation_result"]}
    imports = sum("intake_id" in row["evaluation"] for row in (left, right))
    if imports == 1:
        return _adaptation_comparison(left, right)
    if imports:
        return {"classification": "incompatible", "differences": ["checkpoint_lineage"]}
    def scientific(value):
        intent, evidence = value["evaluation"], value["population"]
        return {"checkpoint_lineage": (intent["source_run_id"], intent["source_output_sha256"]),
                "dataset_role": intent["dataset"], "dataset_members_and_annotations": evidence["digest"],
                "class_mapping": evidence["labels"], "target_contract": evidence["target_contract"],
                "settings": intent["settings"], "algorithm": value["algorithm"],
                "pixel_mode": intent.get("pixel_mode", "off"),
                "metric_schema": value["metrics"]["schema_version"],
                "framework": value["provenance"]["framework_version"]}
    def environment(value):
        provenance = value["provenance"]
        return {key: provenance.get(key) for key in ("device", "execution_profile", "platform", "torch_version", "software")}
    first, second = scientific(left), scientific(right)
    different = [key for key, value in first.items() if value != second[key]]
    if left["evaluation"]["checkpoint_role"] == right["evaluation"]["checkpoint_role"]:
        different.append("checkpoint_roles")
    if different:
        return {"classification": "incompatible", "differences": different}
    first, second = environment(left), environment(right)
    different = [key for key, value in first.items() if value != second[key]]
    return {"classification": "environment_differences" if different else "strict", "differences": different}

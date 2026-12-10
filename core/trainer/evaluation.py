"""Immutable evaluation intent bound to a verified training checkpoint and validation split."""

from . import training_run as domain


DEFAULT_SETTINGS = {"image_size": 160, "batch_size": 2, "confidence_ppm": 1000, "iou_ppm": 700000,
                    "max_detections": 300, "seed": 0, "precision": "fp32"}


def validate_settings(value):
    fields = tuple(DEFAULT_SETTINGS)
    if type(value) is dict and "shape_metrics" in value:
        fields += ("shape_metrics",)
        validate_shape_profile(value["shape_metrics"])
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
    domain._integer(value.get("schema_version"), 1, 3)
    if value["schema_version"] >= 2:
        fields += ("selection", "pixel_mode", "max_image_pixels")
    if value["schema_version"] == 3:
        fields += ("model_version_id",)
    domain._fields(value, fields)
    if value["schema_version"] == 3:
        domain._sha(value["model_version_id"])
    domain._uuid(value["source_run_id"])
    domain._sha(value["source_output_sha256"])
    domain._sha(value["checkpoint_sha256"])
    domain._integer(value["checkpoint_bytes"], 1, 160 << 20)
    if value["checkpoint_role"] not in ("best", "last"):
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
    if "shape_metrics" in value["settings"] and (value["schema_version"] < 2 or value.get("pixel_mode") != "per_class"):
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


def comparison(left, right):
    """Classify two verified result projections on their scientific and runtime provenance."""
    if left.get("kind") != "evaluation" or right.get("kind") != "evaluation":
        return {"classification": "incompatible", "differences": ["evaluation_result"]}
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

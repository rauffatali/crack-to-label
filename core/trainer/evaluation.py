"""Immutable evaluation intent bound to a verified training checkpoint and validation split."""

from . import training_run as domain


DEFAULT_SETTINGS = {"image_size": 160, "batch_size": 2, "confidence_ppm": 1000, "iou_ppm": 700000,
                    "max_detections": 300, "seed": 0, "precision": "fp32"}


def validate_settings(value):
    domain._fields(value, tuple(DEFAULT_SETTINGS))
    for key, low, high in (("image_size", 96, 320), ("batch_size", 1, 2),
                           ("confidence_ppm", 1, 1000000), ("iou_ppm", 1, 1000000),
                           ("max_detections", 1, 300), ("seed", 0, 4294967295)):
        domain._integer(value[key], low, high)
    if value["image_size"] % 32 or value["precision"] != "fp32":
        domain._fail("provider_preflight_failed")


def validate_intent(value):
    domain._fields(value, ("schema_version", "source_run_id", "source_output_sha256", "checkpoint_role",
                           "checkpoint_sha256", "checkpoint_bytes", "dataset", "settings"))
    domain._integer(value["schema_version"], 1, 1)
    domain._uuid(value["source_run_id"])
    domain._sha(value["source_output_sha256"])
    domain._sha(value["checkpoint_sha256"])
    domain._integer(value["checkpoint_bytes"], 1, 160 << 20)
    if value["checkpoint_role"] not in ("best", "last") or value["dataset"] != "training_validation":
        domain._fail("provider_preflight_failed")
    validate_settings(value["settings"])


def checkpoint_binding(execution):
    evaluation = execution.get("evaluation")
    if evaluation is not None:
        return evaluation["checkpoint_bytes"], evaluation["checkpoint_sha256"]
    checkpoint = execution["plan"]["checkpoint_identity"]
    return checkpoint["byte_count"], checkpoint["sha256"]

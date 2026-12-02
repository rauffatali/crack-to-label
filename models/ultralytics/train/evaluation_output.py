"""Validation of path-free evaluation evidence before retained publication."""

import json
import math

from core.trainer import training_run as domain
from core.trainer import training_workspace as workspace
from .staged_output import StagedOutput


def _scores(value):
    if value is not None:
        domain._fields(value, ("precision", "recall", "map50", "map50_95"))
        for number in value.values():
            if number is not None and (type(number) not in (int, float) or not math.isfinite(number)
                                       or not 0 <= number <= 1):
                domain._fail("provider_output_invalid")


def read_metrics(data, *, images, segmentation):
    try:
        value = json.loads(data)
        if domain._canonical(value) + b"\n" != data:
            domain._fail("provider_output_invalid")
    except (ValueError, RecursionError, UnicodeError):
        domain._fail("provider_output_invalid")
    domain._fields(value, ("schema_version", "images", "instances", "duration_ms", "box", "mask", "classes"))
    domain._integer(value["schema_version"], 1, 1)
    domain._integer(value["images"], images, images)
    domain._integer(value["instances"], 0, 10000000)
    domain._integer(value["duration_ms"], 0, 86400000)
    classes = value["classes"]
    if type(classes) is not list or not 1 <= len(classes) <= 1000:
        domain._fail("provider_output_invalid")

    def verify_scores(row, instances):
        _scores(row["box"])
        _scores(row["mask"])
        if ((row["box"] is not None) != bool(instances)
                or (row["mask"] is not None) != (segmentation and bool(instances))):
            domain._fail("provider_output_invalid")

    verify_scores(value, value["instances"])
    total = 0
    for class_id, row in enumerate(classes):
        domain._fields(row, ("class_id", "instances", "box", "mask"))
        domain._integer(row["class_id"], class_id, class_id)
        domain._integer(row["instances"], 0, 10000000)
        verify_scores(row, row["instances"])
        total += row["instances"]
    if total != value["instances"]:
        domain._fail("provider_output_invalid")
    return value


def staged_evaluation(directory, *, execution, limits, task):
    if workspace._names(directory) != {"evaluation.json"}:
        domain._fail("provider_output_invalid")
    metrics = workspace._read(directory, "evaluation.json", limits["metrics"])
    images = len(execution["plan"]["split_plan"]["validation_member_ids"])
    read_metrics(metrics, images=images, segmentation=task == "segment")
    summary = domain._canonical({"schema_version": 1, "kind": "ultralytics_validation",
                                 "framework_version": "8.4.2", "torch_version": "2.8.0+cu126",
                                 "evaluation": execution["evaluation"]}) + b"\n"
    if len(summary) > limits["summary"]:
        domain._fail("provider_quota_exceeded")
    return StagedOutput((), metrics, summary)

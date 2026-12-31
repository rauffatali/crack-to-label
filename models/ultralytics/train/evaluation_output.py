"""Validation of path-free evaluation evidence before retained publication."""

import json
import math

from core.trainer import training_run as domain
from core.trainer import training_workspace as workspace
from .staged_output import StagedOutput
from .evaluation_population import read_population
from .metric_consistency import verify_ap_mean


# The pinned Metric aggregates float64 arrays. Allow for different summation orders.
SCORE_TOLERANCE = 1e-12


def _scores(value):
    if value is not None:
        domain._fields(value, ("precision", "recall", "map50", "map50_95"))
        for number in value.values():
            if number is not None and (type(number) not in (int, float) or not 0 <= number <= 1
                                       or not math.isfinite(number)):
                domain._fail("provider_output_invalid")
        verify_ap_mean(value["map50"], value["map50_95"], tolerance=SCORE_TOLERANCE)


def _verify_means(overall, classes):
    for name, actual in overall.items():
        observations = [scores[name] for scores in classes]
        if None in observations:
            if actual is not None:
                domain._fail("provider_output_invalid")
        elif actual is None or abs(actual - math.fsum(observations) / len(observations)) > SCORE_TOLERANCE:
            domain._fail("provider_output_invalid")


def read_metrics(data, *, images, segmentation, expected_counts):
    try:
        value = json.loads(data)
        if domain._canonical(value) + b"\n" != data:
            domain._fail("provider_output_invalid")
    except (ValueError, RecursionError, UnicodeError):
        domain._fail("provider_output_invalid")
    if type(value) is not dict:
        domain._fail("provider_output_invalid")
    domain._integer(value.get("schema_version"), 1, 4)
    extra = ("pixel_rows", "charts") if value["schema_version"] >= 2 else ()
    if value["schema_version"] == 4:
        extra += ("ranking",)
    domain._fields(value, ("schema_version", "images", "instances", "duration_ms", "box", "mask", "classes", *extra))
    domain._integer(value["images"], images, images)
    domain._integer(value["instances"], 0, 10000000)
    domain._integer(value["duration_ms"], 0, 86400000)
    classes = value["classes"]
    if type(classes) is not list or len(classes) != len(expected_counts):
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
        if row["instances"] != expected_counts[class_id]:
            domain._fail("provider_output_invalid")
        verify_scores(row, row["instances"])
        total += row["instances"]
    if total != value["instances"]:
        domain._fail("provider_output_invalid")
    for group in ("box", "mask"):
        if value[group] is not None:
            _verify_means(value[group], [row[group] for row in classes if row["instances"]])
    return value


def verify_extensions(metrics, evaluation, population, read_asset):
    modern = evaluation["schema_version"] >= 2
    shape_profile = evaluation["settings"].get("shape_metrics")
    expected_schema = 3 if shape_profile is not None else 2 if modern else 1
    if evaluation.get("ranking_version") == 1:
        expected_schema = 4
    if metrics["schema_version"] != expected_schema:
        domain._fail("provider_output_invalid")
    if modern:
        from .evaluation_charts import validate_charts
        validate_charts(metrics["charts"], segmentation=evaluation["pixel_mode"] == "per_class",
                        population=population, max_detections=evaluation["settings"]["max_detections"])
    if expected_schema == 4:
        from .rank_evidence import verify_capture
        verify_capture(metrics, evaluation, population, read_asset)
    pixels = metrics.get("pixel_rows")
    if (pixels is not None) != (evaluation.get("pixel_mode") == "per_class"):
        domain._fail("provider_output_invalid")
    if pixels is None:
        return None
    from .pixel_evaluation import verify_pixels
    return verify_pixels(pixels, population, read_asset, shape_profile=shape_profile)


def staged_evaluation(directory, *, execution, limits, task, assets):
    if workspace._names(directory) != {"evaluation.json"}:
        domain._fail("provider_output_invalid")
    metrics = workspace._read(directory, "evaluation.json", limits["metrics"])
    population = read_population(execution, assets.__getitem__, segmentation=task == "segment")
    value = read_metrics(metrics, images=len(population.members), segmentation=task == "segment",
                         expected_counts=population.evaluated_counts)
    verify_extensions(value, execution["evaluation"], population, assets.__getitem__)
    summary = domain._canonical({"schema_version": 2, "kind": "ultralytics_validation",
                                 "population": population.to_dict(),
                                 "framework_version": "8.4.2", "torch_version": "2.8.0+cu126",
                                 "evaluation": execution["evaluation"]}) + b"\n"
    if len(summary) > limits["summary"]:
        domain._fail("provider_quota_exceeded")
    return StagedOutput((), metrics, summary)

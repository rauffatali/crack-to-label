"""Bounded, path-free per-class evidence from checkpoint-selection validation.

Only the two retained checkpoint epochs are captured; the existing summary
commitment protects the evidence even after redundant inputs are cleared.
Values are integer millionths of a fraction to keep the fixed summary quota.
"""
import math

from core.trainer import training_run as d
from core.trainer.class_map_identity import class_map_digest, RawOutputValidationError
from .metric_consistency import verify_ap_mean


SCORE_KEYS = ("precision", "recall", "map50", "map50_95")
_SCALE = 1000000
# Validator reports aggregates rounded to 5 decimals, then CSV writes six
# significant digits; per-class millionth rounding adds at most 0.5e-6.
_MEAN_TOLERANCE = 6.5e-6


def _fail():
    d._fail("provider_output_invalid")


def _vector(values):
    scores = [float(number) for number in values]
    if len(scores) != len(SCORE_KEYS) or any(math.isfinite(n) and not 0 <= n <= 1 for n in scores):
        _fail()
    return [round(n * _SCALE) if math.isfinite(n) else None for n in scores]


def supported_labels(labels):
    """Match the bounded evaluation class-map domain without narrowing training."""
    return (type(labels) is list and 1 <= len(labels) <= 1000
            and all(type(label) is str and 1 <= len(label) <= 256 for label in labels))


def capture_validation(validator, labels, *, epoch, segmentation):
    """Read the validator after its training pass and before final best revalidation."""
    if validator.training is not True or validator.names != dict(enumerate(labels)):
        _fail()
    metrics = validator.metrics
    counts = [int(number) for number in metrics.nt_per_class]
    if len(counts) != len(labels) or any(not 0 <= n <= 10000000 for n in counts):
        _fail()
    order = [int(class_id) for class_id in metrics.ap_class_index]
    if len(set(order)) != len(order) or set(order) != {i for i, count in enumerate(counts) if count}:
        _fail()
    def vectors(metric):
        values = [None] * len(labels)
        for index, class_id in enumerate(order):
            values[class_id] = _vector(metric.class_result(index))
        return values
    return {"epoch": epoch, "images": int(validator.seen), "instances": counts,
            "box": vectors(metrics.box), "mask": vectors(metrics.seg) if segmentation else None}


def fit_validation(base, evidence, limit, *, newline=False):
    """Retain evidence only if the entire canonical summary fits its existing role."""
    candidate = {**base, "class_validation": evidence}
    if len(d._canonical(candidate)) + int(newline) <= limit:
        return candidate
    return {**base, "class_validation": {"schema_version": 1, "status": "capacity_exceeded"}}


def _validate_labels(labels, plan):
    if (not supported_labels(labels) or any(label != label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        _fail()
    try:
        if class_map_digest(labels) != plan["split_plan"]["class_map_digest"]:
            _fail()
    except RawOutputValidationError:
        _fail()


def _scores(vector):
    if type(vector) is not list or len(vector) != len(SCORE_KEYS):
        _fail()
    for number in vector:
        if number is not None:
            d._integer(number, 0, _SCALE)
    scores = [number / _SCALE if number is not None else None for number in vector]
    verify_ap_mean(scores[2], scores[3], tolerance=1e-6)
    return dict(zip(SCORE_KEYS, scores, strict=True))


def _group(values, counts, observation, suffix):
    if type(values) is not list or len(values) != len(counts):
        _fail()
    rows = []
    for count, vector in zip(counts, values, strict=True):
        if (vector is None) != (count == 0):
            _fail()
        rows.append(None if vector is None else _scores(vector))
    present = [row for row in rows if row is not None]
    for name, field in zip(SCORE_KEYS, ("precision", "recall", "mAP50", "mAP50-95"), strict=True):
        actual = observation.get(f"metrics/{field}({suffix})")
        numbers = [row[name] for row in present]
        # With no targets the framework's epoch aggregate is zero or unavailable;
        # no class-level numerical score is inferred from it.
        if not numbers:
            if actual not in (0, None):
                _fail()
        elif None in numbers:
            if actual is not None:
                _fail()
        elif actual is None or abs(actual - math.fsum(numbers) / len(numbers)) > _MEAN_TOLERANCE:
            _fail()
    return rows


def project_validation(value, *, plan, observations, checkpoint_epochs, segmentation, population=None):
    """Validate at publication and on retained reads; expose labeled fractional scores."""
    if type(value) is not dict or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        _fail()
    if "status" in value:
        d._fields(value, ("schema_version", "status"))
        if value["status"] != "capacity_exceeded":
            _fail()
        return value
    d._fields(value, ("schema_version", "labels", "checkpoints"))
    labels = value["labels"]
    _validate_labels(labels, plan)
    images = len(plan["split_plan"]["validation_member_ids"])
    if population is not None and (tuple(labels) != population.labels
                                   or tuple(plan["split_plan"]["validation_member_ids"]) != population.members):
        _fail()
    checkpoints = value["checkpoints"]
    d._fields(checkpoints, ("best", "last"))
    projected = {}
    support = None
    for role in ("best", "last"):
        row = checkpoints[role]
        epoch = checkpoint_epochs[role]
        if row is None:
            if epoch is not None:
                _fail()
            projected[role] = None
            continue
        if epoch is None:
            _fail()
        d._fields(row, ("epoch", "images", "instances", "box", "mask"))
        d._integer(row["epoch"], epoch, epoch)
        d._integer(row["images"], images, images)
        counts = row["instances"]
        if type(counts) is not list or len(counts) != len(labels):
            _fail()
        for count in counts:
            d._integer(count, 0, 10000000)
        if (sum(counts) > 10000000 or support is not None and counts != support
                or population is not None and tuple(counts) != population.evaluated_counts):
            _fail()
        support = counts
        if not 1 <= epoch <= len(observations) or observations[epoch - 1]["epoch"] != epoch:
            _fail()
        observation = observations[epoch - 1]
        boxes = _group(row["box"], counts, observation, "B")
        if segmentation:
            masks = _group(row["mask"], counts, observation, "M")
        else:
            if row["mask"] is not None:
                _fail()
            masks = [None] * len(labels)
        projected[role] = {"epoch": epoch, "images": images, "classes": [
            {"class_id": i, "label": label, "instances": counts[i], "box": boxes[i], "mask": masks[i]}
            for i, label in enumerate(labels)]}
    if support is None:
        _fail()
    return {"schema_version": 1, "checkpoints": projected}

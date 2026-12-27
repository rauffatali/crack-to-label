"""Lossless AP inputs in validator order. A ranking witness alone does not establish independence."""

from collections import Counter
import math

import numpy as np

from core.trainer import training_run as domain
from core.trainer.training_capacity import PRODUCTION_ROLE_CEILINGS


def require_capacity(images, max_det, *, classes=1, segmentation=False):
    # Keep the existing single-class detection allowance. Charge extra
    # class scores/counts, mask ranking, mask curves and bounded previews.
    domain._integer(classes,1,16 if segmentation else 1000)
    domain._integer(max_det,1,300)
    base = 65536 + (classes-1)*512
    if segmentation:
        base += 65536
    row = 192 + (classes-1)*10 + max_det*(56 if segmentation else 48)
    if segmentation:
        row += classes*160
    if not 1 <= images <= 95 or base + images * row > PRODUCTION_ROLE_CEILINGS["metrics"]:
        domain._fail("provider_quota_exceeded")


def replay_ap(rows, classes, dtype, group=2):
    """Replay the pinned validator's global sort, precision envelope and 101-point integral."""
    _check(dtype in ("float32", "float64"))
    predictions = [prediction for row in rows for prediction in row["predictions"]]
    confidence = np.array([float.fromhex(item[1]) for item in predictions], dtype=dtype)
    order = np.argsort(-confidence)
    results = []
    x = np.linspace(0, 1, 101)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for label in range(classes):
        count = sum(row["ground_truth"][label] for row in rows)
        if not count:
            continue
        flags = [predictions[i][group] for i in order if predictions[i][0] == label]
        scores = np.zeros(10)
        if flags:
            tp = np.array([[bool(flag & (1 << bit)) for bit in range(10)] for flag in flags])
            hits = tp.cumsum(0)
            for bit in range(10):
                recall = hits[:, bit] / (count + 1e-16)
                precision = hits[:, bit] / np.arange(1, len(flags)+1)
                envelope = np.maximum.accumulate(np.r_[1., precision, 0.][::-1])[::-1]
                scores[bit] = integrate(np.interp(x, np.r_[0., recall, 1.], envelope), x)
        results.append(scores)
    return np.array(results).reshape(-1, 10)


def commitment(intent):
    import hashlib
    return hashlib.sha256(domain._canonical(["ultralytics-8.4.2-ranking-v1", intent])).hexdigest()


def verify_capture(metrics, evaluation, population, read_asset):
    from .evaluation_population import parse_labels

    classes = len(population.labels)
    _check(1 <= classes <= 1000 and evaluation["pixel_mode"] in ("off", "per_class"))
    segmentation = evaluation["pixel_mode"] == "per_class"
    counts = {}
    for member in population.members:
        labels = parse_labels(read_asset(member+".txt"), classes=classes, segmentation=segmentation)
        unique = {(label, box) for label, box, _ in labels}
        by_class = Counter(label for label, _ in unique)
        counts[member] = tuple(by_class[index] for index in range(classes))
    totals = tuple(sum(row[index] for row in counts.values()) for index in range(classes))
    _check(totals == population.evaluated_counts)
    witness = metrics["ranking"]
    validate_ranking(witness, population=population.digest, contract=commitment(evaluation), counts=counts,
                     max_det=evaluation["settings"]["max_detections"], segmentation=segmentation,
                     other_metric_bytes=len(domain._canonical({k:v for k,v in metrics.items() if k != "ranking"}))+12)
    rows = witness["rows"]
    # Pinned validator uses FP32 confidence arrays, except its float64 empty
    # arrays. Concatenation promotes the entire ranking if any image is empty.
    dtype = "float64" if any(not row["predictions"] for row in rows) else "float32"
    for row in rows:
        for _, score, *_ in row["predictions"]:
            _check(float(np.float32(float.fromhex(score))).hex() == score)
    present = [index for index, count in enumerate(totals) if count]
    _check(len(metrics["classes"]) == classes)
    for name, group in (("box", 2), ("mask", 3)) if segmentation else (("box", 2),):
        replayed = replay_ap(rows, classes, dtype, group=group)
        _check(len(replayed) == len(present))
        if not present:
            _check(metrics[name] is None)
        else:
            scores = metrics[name]
            _check(scores is not None and scores["map50"] == replayed[:, 0].mean()
                   and scores["map50_95"] == replayed.mean())
        for index, row in enumerate(metrics["classes"]):
            _check(row["class_id"] == index and row["instances"] == totals[index])
            if not totals[index]:
                _check(row[name] is None)
        for index, ap in zip(present, replayed, strict=True):
            scores = metrics["classes"][index][name]
            _check(scores is not None and type(scores["map50"]) in (int, float)
                   and type(scores["map50_95"]) in (int, float)
                   and math.isclose(scores["map50"], ap[0], abs_tol=1e-12, rel_tol=0)
                   and math.isclose(scores["map50_95"], ap.mean(), abs_tol=1e-12, rel_tol=0))


def _check(condition):
    if not condition:
        domain._fail("provider_output_invalid")


def _class(value, classes):
    _check(math.isfinite(value) and 0 <= value < classes and int(value) == value)
    return int(value)


def _bits(flags, count):
    _check(flags.dtype == np.bool_ and flags.shape == (count, 10))
    return [sum(int(match) << index for index, match in enumerate(row)) for row in flags]


def encode_image(member, confidence, predicted, boxes, masks, targets, *, classes, max_det):
    domain._integer(classes, 1, 1000)
    domain._integer(max_det, 1, 300)
    size = len(confidence)
    _check(size <= max_det and confidence.shape == predicted.shape == (size,) and targets.ndim == 1)
    _check(confidence.dtype in (np.float32, np.float64))
    counts = [0] * classes
    for target in targets:
        counts[_class(target, classes)] += 1
    matches = [_bits(boxes, size)]
    if masks is not None:
        matches.append(_bits(masks, size))
    predictions = [[_class(label, classes), float(score).hex(), *(group[index] for group in matches)]
                   for index, (label, score) in enumerate(zip(predicted, confidence, strict=True))]
    row = {"member": member, "ground_truth": counts, "predictions": predictions}
    validate_image(row, member, tuple(counts), max_det=max_det, segmentation=masks is not None)
    return row


def validate_image(row, member, counts, *, max_det, segmentation):
    domain._sha(member)
    domain._integer(max_det, 1, 300)
    domain._fields(row, ("member", "ground_truth", "predictions"))
    _check(row["member"] == member and type(row["ground_truth"]) is list and 1 <= len(counts) <= 1000)
    _check(len(row["ground_truth"]) == len(counts))
    for actual, expected in zip(row["ground_truth"], counts, strict=True):
        domain._integer(actual, 0, 10000000)
        _check(actual == expected)
    predictions = row["predictions"]
    _check(type(predictions) is list and len(predictions) <= max_det)
    matched = Counter()
    for detection in predictions:
        _check(type(detection) is list and len(detection) == (4 if segmentation else 3))
        label, encoded, *groups = detection
        domain._integer(label, 0, len(counts) - 1)
        _check(type(encoded) is str and len(encoded) <= 32)
        try:
            score = float.fromhex(encoded)
        except (ValueError, OverflowError):
            domain._fail("provider_output_invalid")
        _check(0 <= score <= 1 and score.hex() == encoded)
        for group, flags in enumerate(groups):
            domain._integer(flags, 0, 1023)
            for bit in range(10):
                if flags & (1 << bit):
                    key = (label, group, bit)
                    matched[key] += 1
                    _check(matched[key] <= counts[label])


def validate_ranking(witness, *, population, contract, counts, max_det, segmentation, other_metric_bytes):
    """Check independent per-image counts and the space left by charts and pixel evidence."""
    limit = PRODUCTION_ROLE_CEILINGS["metrics"]
    domain._integer(other_metric_bytes, 0, limit)
    domain._sha(population)
    domain._sha(contract)
    domain._fields(witness, ("schema_version", "population", "contract", "rows"))
    domain._integer(witness["schema_version"], 1, 1)
    _check(witness["population"] == population and witness["contract"] == contract)
    rows = witness["rows"]
    _check(type(rows) is list and 1 <= len(rows) == len(counts) <= 95)
    # Equal scores can depend on the validator's image order.
    for expected, row in zip(counts, rows, strict=True):
        _check(type(row) is dict)
        member = row.get("member")
        domain._sha(member)
        _check(member == expected)
        validate_image(row, member, counts[member], max_det=max_det, segmentation=segmentation)
    if len(domain._canonical(witness)) + other_metric_bytes > limit:
        domain._fail("provider_quota_exceeded")

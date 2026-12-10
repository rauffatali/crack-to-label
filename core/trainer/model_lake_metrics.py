"""Canonical metric identities for policy and presentation."""

import re

AP_FIELDS = ("map50", "map50_95", "precision", "recall")
PIXEL_FIELDS = ("iou", "dice", "precision", "recall")
CLASS_FIELDS = ("mean_iou", "mean_dice", "median_iou", "median_dice", "mean_precision", "mean_recall",
                "global_iou", "global_dice", "global_precision", "global_recall")
FOREGROUND_FIELDS = ("mean_iou", "mean_dice", "median_iou", "median_dice", "mean_precision", "mean_recall")
_CLASS = re.compile(r"(?:0|[1-9][0-9]{0,2})\Z")
_LABELS = {"map50": "AP50", "map50_95": "AP", "iou": "IoU", "dice": "Dice",
           "precision": "precision", "recall": "recall"}


def epoch_validation_scores(row):
    """Project validation AP from the exact retained checkpoint epoch."""
    if row is None:
        return None
    keys = {"precision": "precision", "recall": "recall", "map50": "mAP50", "map50_95": "mAP50-95"}

    def scores(suffix):
        values = {name: row.get(f"metrics/{key}({suffix})") for name, key in keys.items()}
        return values if any(value is not None for value in values.values()) else None

    return {"box": scores("B"), "mask": scores("M")}


def _metric_paths(classes, segmentation):
    for group in ("box", "mask") if segmentation else ("box",):
        for metric in AP_FIELDS:
            yield f"{group}.{metric}", group, None, "class_macro", metric
            for class_id in classes:
                yield f"class.{class_id}.{group}.{metric}", group, class_id, "class", metric
    if segmentation:
        for metric in PIXEL_FIELDS:
            yield f"pixel.micro.{metric}", "pixel", None, "pixel_micro", metric
            yield f"pixel.macro.image_mean_{metric}", "pixel", None, "image_mean_class_macro", metric
            yield f"pixel.macro.class_global_{metric}", "pixel", None, "pooled_class_macro", metric
        for class_id in classes:
            for field in CLASS_FIELDS:
                reduction, metric = field.split("_", 1)
                yield f"pixel.class.{class_id}.{field}", "pixel", class_id, reduction, metric
            for field in FOREGROUND_FIELDS:
                reduction, metric = field.split("_", 1)
                yield f"pixel.class.{class_id}.foreground_positive.{field}", "pixel", class_id, "foreground_" + reduction, metric


_GENERAL = frozenset(row[0] for row in _metric_paths((), True))
_CLASS_METRICS = frozenset(row[0] for row in _metric_paths(("0",), True) if row[2] is not None)


def rule_metric(value):
    if type(value) is not str:
        return False
    if value in _GENERAL:
        return True
    parts = value.split(".")
    index = 1 if parts[0] == "class" else 2 if parts[:2] == ["pixel", "class"] else None
    if index is None or len(parts) <= index or not _CLASS.fullmatch(parts[index]):
        return False
    parts[index] = "0"
    return ".".join(parts) in _CLASS_METRICS


PIXEL_COUNTS = ("image_count", "precision_image_count", "recall_image_count", "zero_prediction_count")
SUBSET_COUNTS = ("image_count", "precision_image_count", "recall_image_count")


def pixel_counts(pixels):
    values = {}
    if pixels is not None:
        for row in pixels["classes"]:
            prefix = f"pixel.class.{row['class_id']}."
            values.update({prefix + name: row[name] for name in PIXEL_COUNTS})
            for subset in ("foreground_positive", "background_only"):
                values.update({prefix + subset + "." + name: row[subset][name] for name in SUBSET_COUNTS})
    return values


def catalog(task, labels, observations, counts=None):
    entries = []
    for key, group, index, reduction, field in _metric_paths(range(len(labels)), task == "instance_segmentation"):
        name = {"box": "Box", "mask": "Instance mask", "pixel": "Pixel"}[group]
        label = f"{name} {_LABELS[field]} · {reduction.replace('_', ' ')}"
        if index is not None:
            label += f" · {labels[index]}"
        entries.append({"id": key, "label": label, "class_id": index, "unit": "fraction",
                        "domain": [0, 1], "reduction": reduction, "policy_eligible": True,
                        "tasks": ["instance_segmentation"] if group != "box" else ["object_detection", "instance_segmentation"],
                        "direction": "maximize", "availability": "available" if observations.get(key) is not None else "unavailable"})
    if task == "instance_segmentation":
        for index, label in enumerate(labels):
            prefix = f"pixel.class.{index}."
            for subset, fields in ((None, PIXEL_COUNTS), ("foreground_positive", SUBSET_COUNTS),
                                   ("background_only", SUBSET_COUNTS)):
                for field in fields:
                    key = prefix + (subset + "." if subset else "") + field
                    reduction = subset or "all_images"
                    entries.append({"id": key, "label": f"Pixel {field.replace('_', ' ')} · {reduction.replace('_', ' ')} · {label}",
                                    "class_id": index, "unit": "count", "domain": [0, None],
                                    "reduction": reduction, "policy_eligible": False, "tasks": [task],
                                    "direction": None, "availability": "available" if key in (counts or {}) else "unavailable"})
    return {"schema_version": 1, "metrics": entries}

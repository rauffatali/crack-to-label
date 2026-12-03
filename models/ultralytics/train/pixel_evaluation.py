"""Class-wise foreground evidence in the original PNG coordinate frame."""

from collections import defaultdict
from statistics import median, mean
import struct

import numpy as np
from PIL import Image, ImageDraw

from core.trainer import training_run as domain
from core.trainer.evaluation import evaluation_members
from .evaluation_population import parse_labels

MAX_IMAGE_PIXELS = 4 * 1024 * 1024
MAX_MASK_PIXELS = 128 * 1024 * 1024


def image_shape(header):
    if len(header) < 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        domain._fail("provider_output_invalid")
    width, height = struct.unpack(">II", header[16:24])
    if not 10 <= width or not 10 <= height or width * height > MAX_IMAGE_PIXELS:
        domain._fail("provider_quota_exceeded")
    return height, width


def truth_mask(shape, polygons):
    height, width = shape
    image = Image.new("1", (width, height))
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        coords = np.floor(polygon.reshape(-1, 2) * [width, height]).astype(np.int32)
        draw.polygon([tuple(map(int, point)) for point in coords], fill=1)
    return np.asarray(image, dtype=bool)


def counts(truth, predicted):
    if truth.shape != predicted.shape or truth.ndim != 2:
        domain._fail("provider_output_invalid")
    return int(np.count_nonzero(truth)), int(np.count_nonzero(predicted)), int(np.count_nonzero(truth & predicted))


def scores(row):
    truth, predicted, intersection = row
    union = truth + predicted - intersection
    return {"truth": truth, "predicted": predicted, "intersection": intersection, "union": union,
            "iou": intersection / union if union else 1.0,
            "dice": 2 * intersection / (truth + predicted) if truth + predicted else 1.0,
            "precision": intersection / predicted if predicted else None,
            "recall": intersection / truth if truth else None}


def _averages(items):
    precision = [item["precision"] for item in items if item["precision"] is not None]
    recall = [item["recall"] for item in items if item["recall"] is not None]
    return {"image_count": len(items),
            "mean_precision": mean(precision) if precision else None,
            "mean_recall": mean(recall) if recall else None,
            "precision_image_count": len(precision), "recall_image_count": len(recall),
            "mean_iou": mean(item["iou"] for item in items) if items else None,
            "median_iou": median(item["iou"] for item in items) if items else None,
            "mean_dice": mean(item["dice"] for item in items) if items else None,
            "median_dice": median(item["dice"] for item in items) if items else None}


def summarize(rows):
    items = [scores(row) for row in rows]
    global_scores = scores(tuple(sum(values) for values in zip(*rows, strict=True)) if rows else (0, 0, 0))
    return {**_averages(items), **{f"global_{metric}": score for metric, score in global_scores.items()},
            "zero_prediction_count": sum(not item["predicted"] for item in items),
            "foreground_positive": _averages([item for item in items if item["truth"]]),
            "background_only": _averages([item for item in items if not item["truth"]])}


def _polygons(data, labels):
    polygons = defaultdict(list)
    for class_id, _, polygon in parse_labels(data, classes=len(labels), segmentation=True):
        polygons[class_id].append(polygon)
    return polygons


def _predictions(result, shape, labels, maximum):
    if tuple(result.orig_shape) != shape:
        domain._fail("provider_output_invalid")
    if result.masks is None:
        if result.boxes is not None and len(result.boxes):
            domain._fail("provider_output_invalid")
        return {}
    masks = result.masks.data
    classes = result.boxes.cls.tolist()
    if (masks.ndim != 3 or tuple(masks.shape[1:]) != shape or len(masks) != len(classes)
            or len(masks) > maximum):
        domain._fail("provider_output_invalid")
    merged = {}
    for mask, label in zip(masks, classes, strict=True):
        if not 0 <= label < len(labels) or int(label) != label:
            domain._fail("provider_output_invalid")
        pixels = mask.detach().cpu().numpy() > .5
        if label in merged:
            np.logical_or(merged[label], pixels, out=merged[label])
        else:
            merged[int(label)] = pixels
    return merged


def preflight_pixels(execution, assets):
    if execution["evaluation"].get("pixel_mode") != "per_class":
        return 0
    labels = json_labels(assets["data.yaml"])
    if len(labels) > 16:
        domain._fail("provider_quota_exceeded")
    shapes = [image_shape(assets[f"{member}.png"]) for member in evaluation_members(execution)]
    maximum = max(height * width for height, width in shapes)
    if maximum * execution["evaluation"]["settings"]["max_detections"] > MAX_MASK_PIXELS:
        domain._fail("provider_quota_exceeded")
    return maximum


def json_labels(encoded):
    import json
    return json.loads(encoded)["names"]


def evaluate_pixels(model, *, execution, inputs, stage_root, device, cancelled, observed):
    settings = execution["evaluation"]["settings"]
    labels = json_labels((inputs / "data.yaml").read_bytes())
    rows = []
    for member in evaluation_members(execution):
        cancelled()
        image = inputs / f"{member}.png"
        with image.open("rb") as stream:
            shape = image_shape(stream.read(24))
        result, = model.predict(source=str(image), imgsz=settings["image_size"], device=device,
                                conf=settings["confidence_ppm"] / 1e6, iou=settings["iou_ppm"] / 1e6,
                                max_det=settings["max_detections"], retina_masks=True, half=False,
                                verbose=False, save=False, save_txt=False, save_crop=False,
                                project=str(stage_root / "private"), name="pixel-inference", exist_ok=True)
        predicted = _predictions(result, shape, labels, settings["max_detections"])
        polygons = _polygons((inputs / f"{member}.txt").read_bytes(), labels)
        empty = np.zeros(shape, dtype=bool)
        pixels = []
        for class_id in sorted(predicted.keys() | polygons.keys()):
            cancelled()
            truth = truth_mask(shape, polygons[class_id]) if class_id in polygons else empty
            pixels.append([class_id, *counts(truth, predicted.get(class_id, empty))])
        rows.append({"member_id": member, "shape": list(shape), "counts": pixels})
        observed()
    return rows


def verify_pixels(rows, population, read_asset):
    if type(rows) is not list or len(rows) != len(population.members):
        domain._fail("provider_output_invalid")
    cases = []
    for row, member in zip(rows, population.members, strict=True):
        domain._fields(row, ("member_id", "shape", "counts"))
        shape = image_shape(read_asset(f"{member}.png"))
        if row["member_id"] != member or row["shape"] != list(shape) or type(row["counts"]) is not list:
            domain._fail("provider_output_invalid")
        max_pixels = shape[0] * shape[1]
        polygons = _polygons(read_asset(f"{member}.txt"), population.labels)
        observed = {}
        for cell in row["counts"]:
            if type(cell) is not list or len(cell) != 4:
                domain._fail("provider_output_invalid")
            class_id, truth, pred, intersection = cell
            domain._integer(class_id, 0, len(population.labels) - 1)
            domain._integer(truth, 0, max_pixels)
            domain._integer(pred, 0, max_pixels)
            domain._integer(intersection, max(0, truth + pred - max_pixels), min(truth, pred))
            if class_id in observed:
                domain._fail("provider_output_invalid")
            observed[class_id] = (truth, pred, intersection)
        for class_id in observed.keys() | polygons.keys():
            actual, _, _ = observed.get(class_id, (0, 0, 0))
            expected = int(np.count_nonzero(truth_mask(shape, polygons[class_id]))) if class_id in polygons else 0
            if actual != expected:
                domain._fail("provider_output_invalid")
        cases.append((member, shape, observed))
    classes = []
    for class_id, label in enumerate(population.labels):
        counts_by_member = [row.get(class_id, (0, 0, 0)) for _, _, row in cases]
        classes.append({"class_id": class_id, "label": label, **summarize(counts_by_member),
                        "per_image": [{"member_id": member, "shape": list(shape), **scores(row)}
                                      for (member, shape, _), row in zip(cases, counts_by_member, strict=True)]})
    return {"schema_version": 1, "mode": "per_class", "geometry": "native_png_integer_polygon_v1",
            "prediction": "ultralytics_retina_masks_binary_v1", "classes": classes}

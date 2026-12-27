"""Class-wise foreground evidence in the original PNG coordinate frame."""

from collections import defaultdict
from statistics import median, mean
import struct
import base64
import binascii

import numpy as np
from PIL import Image, ImageDraw

from core.trainer import training_run as domain
from core.trainer.evaluation import evaluation_members
from .evaluation_population import parse_labels

MAX_IMAGE_PIXELS = 4 * 1024 * 1024
MAX_MASK_PIXELS = 128 * 1024 * 1024
PREVIEW_LIMIT = 12
PREVIEW_SIDE = 96


def preview_dimensions(shape):
    height, width = shape
    longest = max(PREVIEW_SIDE, height, width)
    return max(1, height * PREVIEW_SIDE // longest), max(1, width * PREVIEW_SIDE // longest)


def _pool_mask(mask):
    height, width = mask.shape
    out_h, out_w = preview_dimensions(mask.shape)
    rows = np.arange(out_h, dtype=np.int64) * height // out_h
    cols = np.arange(out_w, dtype=np.int64) * width // out_w
    return np.logical_or.reduceat(np.logical_or.reduceat(mask, rows, axis=0), cols, axis=1)


def make_preview(truth, predicted):
    # Occupancy pooling, not interpolation: even a one-pixel crack survives.
    h, w = preview_dimensions(truth.shape)
    bits = b"".join(np.packbits(_pool_mask(mask).reshape(-1)).tobytes() for mask in (truth, predicted))
    return {"width": w, "height": h, "bits": base64.b64encode(bits).decode("ascii")}


def _verify_preview(preview, truth, predicted_count):
    h, w = preview_dimensions(truth.shape)
    domain._fields(preview, ("width", "height", "bits"))
    domain._integer(preview["width"], w, w)
    domain._integer(preview["height"], h, h)
    size = (h * w + 7) // 8
    encoded = preview["bits"]
    if type(encoded) is not str or len(encoded) != 4 * ((2 * size + 2) // 3):
        domain._fail("provider_output_invalid")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        domain._fail("provider_output_invalid")
    if len(raw) != 2 * size or base64.b64encode(raw).decode("ascii") != encoded:
        domain._fail("provider_output_invalid")
    if raw[:size] != np.packbits(_pool_mask(truth).reshape(-1)).tobytes():
        domain._fail("provider_output_invalid")
    pred = np.unpackbits(np.frombuffer(raw[size:], dtype=np.uint8))
    # Prediction evidence is worker-produced, just like native pixel counts.
    # Verify canonical padding and basic count consistency.
    occupied = int(pred[:h*w].sum())
    if pred[h*w:].any() or occupied > predicted_count or bool(occupied) != bool(predicted_count):
        domain._fail("provider_output_invalid")
    return preview


def _preview_rank(member, class_id, counts):
    return scores(counts)["dice"], member, class_id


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
    profile = execution["evaluation"]["settings"].get("shape_metrics")
    if profile is not None and not set(profile["cldice_labels"]) <= set(labels):
        domain._fail("provider_preflight_failed")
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


def operating_confidence(settings):
    return settings.get("pixel_confidence_ppm", settings["confidence_ppm"]) / 1e6


def evaluate_pixels(model, *, execution, inputs, stage_root, device, cancelled, observed):
    settings = execution["evaluation"]["settings"]
    labels = json_labels((inputs / "data.yaml").read_bytes())
    profile = settings.get("shape_metrics")
    if profile is not None:
        from .shape_metrics import compute_cell
    rows = []
    previews = []
    operational_kwargs={"rect":False,"augment":False,"agnostic_nms":False} if settings.get("inference_profile") else {}
    for member in evaluation_members(execution):
        cancelled()
        image = inputs / f"{member}.png"
        with image.open("rb") as stream:
            shape = image_shape(stream.read(24))
        result, = model.predict(source=str(image), imgsz=settings["image_size"], device=device,
                                conf=operating_confidence(settings), iou=settings["iou_ppm"] / 1e6,
                                max_det=settings["max_detections"], retina_masks=True, half=False,
                                verbose=False, save=False, save_txt=False, save_crop=False,
                                project=str(stage_root / "private"), name="pixel-inference", exist_ok=True,
                                **operational_kwargs)
        predicted = _predictions(result, shape, labels, settings["max_detections"])
        polygons = _polygons((inputs / f"{member}.txt").read_bytes(), labels)
        empty = np.zeros(shape, dtype=bool)
        pixels, cells = [], []
        for class_id in sorted(predicted.keys() | polygons.keys()):
            cancelled()
            truth = truth_mask(shape, polygons[class_id]) if class_id in polygons else empty
            prediction = predicted.get(class_id, empty)
            pixel_counts = counts(truth, prediction)
            pixels.append([class_id, *pixel_counts])
            if profile is not None and (pixel_counts[0] or pixel_counts[1]):
                rank = _preview_rank(member, class_id, pixel_counts)
                if len(previews) < PREVIEW_LIMIT or rank < previews[-1][0]:
                    previews.append((rank, make_preview(truth, prediction)))
                    previews.sort(key=lambda item: item[0])
                    del previews[PREVIEW_LIMIT:]
            if profile is not None and pixel_counts[0] and pixel_counts[1]:
                cells.append([class_id, *compute_cell(truth, prediction,
                    applicable=labels[class_id] in profile["cldice_labels"],
                    tolerance=profile["boundary_tolerance_pixels"], cancelled=cancelled)])
        row = {"member_id": member, "shape": list(shape), "counts": pixels}
        if profile is not None:
            row["shape_cells"] = cells
        rows.append(row)
        observed()
    if profile is not None:
        by_member = defaultdict(list)
        for (_, member, class_id), preview in previews:
            by_member[member].append({"class_id": class_id, **preview})
        for row in rows:
            row["preview_cells"] = sorted(by_member[row["member_id"]], key=lambda item: item["class_id"])
    return rows


def verify_pixels(rows, population, read_asset, *, shape_profile=None):
    if type(rows) is not list or len(rows) != len(population.members):
        domain._fail("provider_output_invalid")
    if shape_profile is not None:
        from core.trainer.evaluation import validate_shape_profile
        from .shape_metrics import decode_cell, summarize_shape
        validate_shape_profile(shape_profile)
        if not set(shape_profile["cldice_labels"]) <= set(population.labels):
            domain._fail("provider_output_invalid")
    cases = []
    preview_ranks, retained_ranks = [], []
    for row, member in zip(rows, population.members, strict=True):
        fields = ("member_id", "shape", "counts")
        domain._fields(row, fields + (("shape_cells", "preview_cells") if shape_profile is not None else ()))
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
        cells = {}
        if shape_profile is not None:
            required = {key for key, counts in observed.items() if counts[0] and counts[1]}
            if type(row["shape_cells"]) is not list:
                domain._fail("provider_output_invalid")
            for cell in row["shape_cells"]:
                if type(cell) is not list or len(cell) != 9 or type(cell[0]) is not int or cell[0] not in required or cell[0] in cells:
                    domain._fail("provider_output_invalid")
                cells[cell[0]] = cell[1:]
            if set(cells) != required:
                domain._fail("provider_output_invalid")
        previews = {}
        if shape_profile is not None:
            for class_id, row_counts in observed.items():
                if row_counts[0] or row_counts[1]:
                    preview_ranks.append(_preview_rank(member, class_id, row_counts))
            if type(row["preview_cells"]) is not list or len(row["preview_cells"]) > PREVIEW_LIMIT:
                domain._fail("provider_output_invalid")
            for preview in row["preview_cells"]:
                domain._fields(preview, ("class_id", "width", "height", "bits"))
                class_id = preview["class_id"]
                domain._integer(class_id, 0, len(population.labels)-1)
                row_counts = observed.get(class_id, (0, 0, 0))
                if not (row_counts[0] or row_counts[1]) or class_id in previews:
                    domain._fail("provider_output_invalid")
                truth = truth_mask(shape, polygons.get(class_id, []))
                previews[class_id] = _verify_preview(
                    {key: preview[key] for key in ("width", "height", "bits")}, truth, row_counts[1])
                retained_ranks.append(_preview_rank(member, class_id, row_counts))
        cases.append((member, shape, observed, cells, previews))
    if shape_profile is not None and sorted(retained_ranks) != sorted(preview_ranks)[:PREVIEW_LIMIT]:
        domain._fail("provider_output_invalid")
    classes = []
    for class_id, label in enumerate(population.labels):
        counts_by_member = [row.get(class_id, (0, 0, 0)) for _, _, row, _, _ in cases]
        images = []
        for (member, shape, _, cells, previews), row in zip(cases, counts_by_member, strict=True):
            image = {"member_id": member, "shape": list(shape), **scores(row)}
            if shape_profile is not None:
                image["shape_metrics"] = decode_cell(cells.get(class_id), row[0], row[1], shape,
                    applicable=label in shape_profile["cldice_labels"])
                if class_id in previews:
                    image["shape_preview"] = previews[class_id]
            images.append(image)
        cls = {"class_id": class_id, "label": label, **summarize(counts_by_member), "per_image": images}
        if shape_profile is not None:
            cls["shape_metrics"] = summarize_shape(images)
        classes.append(cls)
    result = {"schema_version": 1 if shape_profile is None else 2, "mode": "per_class",
              "geometry": "native_png_integer_polygon_v1", "prediction": "ultralytics_retina_masks_binary_v1",
              "classes": classes}
    if shape_profile is not None:
        result["shape_profile"] = shape_profile
    return result

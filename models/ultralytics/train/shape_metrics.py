"""Crack-shape evaluation profile v1.

Adapted from the user's Benchmarking evaluator/segmentation/shape_metrics.py.
Native canonical binary masks, no ignored regions in the current Trainer
target contract. Zhang-Suen skeletons, 8-neighbor foreground boundaries,
Euclidean pixel-center distances, pooled symmetric mean and linear p95.
The compact worker evidence stores primitive observations, not aggregates.
"""
from __future__ import annotations

import math
from statistics import mean, median
from collections import Counter
from typing import Any
import numpy as np
from core.trainer import training_run as domain

METRICS = ("cldice", "boundary_fscore", "boundary_fscore_sensitivity", "assd_pixels", "hd95_pixels")


class ShapeMetricError(RuntimeError):
    pass


def directed_distances(source, target):
    """Exact Euclidean nearest neighbors without quadratic allocation."""
    from scipy.spatial import cKDTree
    return cKDTree(target).query(source, k=1, eps=0, p=2, workers=1)[0]


def boundary(mask):
    from scipy.ndimage import binary_erosion
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def _skeletonize(mask: Any, *, valid: Any, np: Any) -> Any:
    image = (mask & valid).astype(bool, copy=True)
    if not bool(np.any(image)):
        return image
    height, width = image.shape
    max_subiterations = 2 * max(height, width)
    ys, xs = np.nonzero(image)
    bounds = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    image = image[bounds].copy()
    subiterations = 0
    while True:
        changed = False
        for phase in (1, 2):
            padded = np.pad(image, 1, mode="constant", constant_values=False)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(neighbor.astype(np.uint8) for neighbor in neighbors)
            transitions = sum(
                ((neighbors[index] == 0) & (neighbors[(index + 1) % 8] == 1)).astype(
                    np.uint8
                )
                for index in range(8)
            )
            if phase == 1:
                condition_a = (p2 & p4 & p6) == 0
                condition_b = (p4 & p6 & p8) == 0
            else:
                condition_a = (p2 & p4 & p8) == 0
                condition_b = (p2 & p6 & p8) == 0
            remove = (
                image
                & (count >= 2)
                & (count <= 6)
                & (transitions == 1)
                & condition_a
                & condition_b
            )
            if bool(np.any(remove)):
                image[remove] = False
                changed = True
            subiterations += 1
            if subiterations > max_subiterations:
                raise ShapeMetricError(
                    "Zhang-Suen thinning did not converge within the frozen guard"
                )
        if not changed:
            result = np.zeros((height, width), dtype=bool)
            result[bounds] = image
            return result & valid



def compute_cell(truth, predicted, *, applicable, tolerance, cancelled=lambda: None):
    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    if truth.ndim != 2 or truth.shape != predicted.shape:
        domain._fail("provider_output_invalid")
    if not truth.any() or not predicted.any():
        return None
    valid = np.ones(truth.shape, dtype=bool)
    sp = ss = None
    if applicable:
        cancelled()
        gt_skeleton = _skeletonize(truth, valid=valid, np=np)
        cancelled()
        pred_skeleton = _skeletonize(predicted, valid=valid, np=np)
        gt_n, pred_n = int(gt_skeleton.sum()), int(pred_skeleton.sum())
        if not gt_n or not pred_n:
            domain._fail("provider_output_invalid")
        sp = int((pred_skeleton & truth).sum()) / pred_n
        ss = int((gt_skeleton & predicted).sum()) / gt_n
    cancelled()
    gt_points = np.argwhere(boundary(truth))
    pred_points = np.argwhere(boundary(predicted))
    gt_dist = directed_distances(gt_points, pred_points)
    cancelled()
    pred_dist = directed_distances(pred_points, gt_points)
    cancelled()
    distances = np.concatenate((gt_dist, pred_dist))
    # Boundary F-score uses the same Euclidean integer-pixel tolerance as
    # the reference dilation. Reuse the two distance queries at both radii.
    def matched(values, radius):
        return int(np.count_nonzero(values <= radius)) / len(values)
    return [sp, ss, matched(pred_dist, tolerance), matched(gt_dist, tolerance),
            matched(pred_dist, 2 * tolerance), matched(gt_dist, 2 * tolerance),
            float(np.mean(distances)), float(np.percentile(distances, 95, method="linear"))]


def _finite(value, maximum):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        domain._fail("provider_output_invalid")


def _harmonic(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def _observation(value, status, **extra):
    return {"value": value, "status": status, **extra}


def decode_cell(cell, truth, predicted, shape, *, applicable):
    """Validate compact evidence and derive explicit null/empty semantics."""
    diagonal = math.hypot(*shape)
    if not truth or not predicted:
        if cell is not None:
            domain._fail("provider_output_invalid")
        both = not truth and not predicted
        status = "defined_empty_both" if both else "defined_empty_mismatch"
        distance_status = "not_evaluable_empty_both" if both else "undefined_one_sided_empty"
        return {
            "cldice": _observation(float(both) if applicable else None, status if applicable else "not_applicable"),
            "boundary_fscore": _observation(float(both), status),
            "boundary_fscore_sensitivity": _observation(float(both), status),
            "assd_pixels": _observation(None, distance_status, normalized_value=None),
            "hd95_pixels": _observation(None, distance_status, normalized_value=None),
        }
    if type(cell) is not list or len(cell) != 8:
        domain._fail("provider_output_invalid")
    sp, ss, bp, br, bp2, br2, assd, hd95 = cell
    if applicable:
        _finite(sp, 1)
        _finite(ss, 1)
        topology = _observation(_harmonic(sp, ss), "defined", skeleton_precision=sp, skeleton_sensitivity=ss)
    else:
        if sp is not None or ss is not None:
            domain._fail("provider_output_invalid")
        topology = _observation(None, "not_applicable")
    for score in (bp, br, bp2, br2):
        _finite(score, 1)
    if bp2 < bp or br2 < br:
        domain._fail("provider_output_invalid")
    for score in (assd, hd95):
        _finite(score, diagonal)
    return {
        "cldice": topology,
        "boundary_fscore": _observation(_harmonic(bp, br), "defined", precision=bp, recall=br),
        "boundary_fscore_sensitivity": _observation(_harmonic(bp2, br2), "defined", precision=bp2, recall=br2),
        "assd_pixels": _observation(assd, "defined", normalized_value=assd / diagonal),
        "hd95_pixels": _observation(hd95, "defined", normalized_value=hd95 / diagonal),
    }


def summarize_shape(images):
    def reduce(cases):
        report = {}
        for name in METRICS:
            observations = [case["shape_metrics"][name] for case in cases]
            values = [row["value"] for row in observations if row["value"] is not None]
            normalized = [row["normalized_value"] for row in observations if row.get("normalized_value") is not None]
            report[name] = {"mean": mean(values) if values else None,
                            "median": median(values) if values else None,
                            "image_count": len(cases), "defined_count": len(values),
                            "status_counts": dict(sorted(Counter(row["status"] for row in observations).items()))}
            if name in ("assd_pixels", "hd95_pixels"):
                report[name]["mean_normalized"] = mean(normalized) if normalized else None
        return report
    return {"all_images": reduce(images), "foreground_positive": reduce([row for row in images if row["truth"]]),
            "background_only": reduce([row for row in images if not row["truth"]])}

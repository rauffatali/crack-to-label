"""Serialize bounded statistics calculated by the pinned validator."""

from contextlib import contextmanager
import math

import numpy as np

from core.trainer import training_run as domain

CURVE_NAMES = ("precision_recall", "f1_confidence", "precision_confidence", "recall_confidence")
MAX_MATRIX_CLASSES = 64
MAX_CURVE_POINTS = 101


@contextmanager
def structured_validation(model):
    """Enable statistics computed only in the plot branch without rendering files."""
    from ultralytics.utils import metrics

    class StructuredValidator(model._smart_load("validator")):
        def plot_val_samples(self, *args, **kwargs):
            pass

        def plot_predictions(self, *args, **kwargs):
            pass

    original_pr, original_mc = metrics.plot_pr_curve, metrics.plot_mc_curve
    original_matrix = metrics.ConfusionMatrix.plot

    def omit_image(*args, **kwargs):
        return None

    metrics.plot_pr_curve = metrics.plot_mc_curve = metrics.ConfusionMatrix.plot = omit_image
    try:
        yield StructuredValidator
    finally:
        metrics.plot_pr_curve, metrics.plot_mc_curve = original_pr, original_mc
        metrics.ConfusionMatrix.plot = original_matrix


def collect_charts(metrics, *, segmentation):
    curves = {}
    groups = {"box": metrics.box}
    if segmentation:
        groups["mask"] = metrics.seg
    for name, group in groups.items():
        if not len(group.ap_class_index):
            continue
        for kind, (axis, values, _, _) in zip(CURVE_NAMES, group.curves_results, strict=True):
            if values.ndim != 2 or not values.size or values.shape[1] != len(axis):
                domain._fail("provider_output_invalid")
            sampled = np.linspace(0, len(axis) - 1, num=min(len(axis), MAX_CURVE_POINTS), dtype=int)
            average = values.mean(axis=0)
            curves[f"{name}_{kind}"] = [[float(round(axis[index], 8)), float(round(average[index], 8))]
                                       for index in sampled]
    matrix = metrics.confusion_matrix.matrix
    confusion = matrix.astype(np.int64).tolist() if matrix.shape[0] <= MAX_MATRIX_CLASSES + 1 else None
    return {"schema_version": 1, "curves": curves, "confusion_counts": confusion}


def validate_charts(charts, *, segmentation, population, max_detections):
    domain._fields(charts, ("schema_version", "curves", "confusion_counts"))
    domain._integer(charts["schema_version"], 1, 1)
    target_groups = ("box", "mask") if segmentation else ("box",)
    expected = {f"{group}_{kind}" for group in target_groups for kind in CURVE_NAMES}
    if not sum(population.evaluated_counts):
        expected.clear()
    curves = charts["curves"]
    domain._fields(curves, tuple(expected))
    for points in curves.values():
        if type(points) is not list or not 2 <= len(points) <= MAX_CURVE_POINTS:
            domain._fail("provider_output_invalid")
        previous = -1
        for point in points:
            if (type(point) is not list or len(point) != 2 or any(
                    type(item) not in (int, float) or not 0 <= item <= 1 or not math.isfinite(item)
                    for item in point) or point[0] <= previous):
                domain._fail("provider_output_invalid")
            previous = point[0]
        if points[0][0] != 0 or points[-1][0] != 1:
            domain._fail("provider_output_invalid")
    matrix = charts["confusion_counts"]
    dimensions = len(population.labels) + 1
    if dimensions > MAX_MATRIX_CLASSES + 1:
        if matrix is not None:
            domain._fail("provider_output_invalid")
        return
    if type(matrix) is not list or len(matrix) != dimensions:
        domain._fail("provider_output_invalid")
    for row in matrix:
        if type(row) is not list or len(row) != dimensions:
            domain._fail("provider_output_invalid")
        for count in row:
            domain._integer(count, 0, 10000000)
    for class_id, expected_count in enumerate(population.evaluated_counts):
        if sum(row[class_id] for row in matrix) != expected_count:
            domain._fail("provider_output_invalid")
    if matrix[-1][-1] != 0 or sum(sum(row) for row in matrix[:-1]) > len(population.members) * max_detections:
        domain._fail("provider_output_invalid")

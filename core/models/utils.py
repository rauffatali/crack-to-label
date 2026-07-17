from __future__ import annotations

from typing import Sequence

import torch
import numpy as np
from core.models.weights import ensure_download
from core.services.mask import normalize_mask_values, filter_mask_by_indices


def ensure_checkpoint(url: str) -> str:
    destination = ensure_download(url)
    return str(destination)


def scores_to_list(scores) -> list:
    if scores is None:
        return []
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu()
        if scores.ndim > 1:
            scores = scores.squeeze()
        return scores.tolist()
    return list(scores)


def low_res_to_list(low_res):
    if low_res is None:
        return []
    if isinstance(low_res, np.ndarray):
        arr = low_res
    else:
        try:
            arr = low_res.detach().cpu().numpy()
        except Exception:
            arr = np.asarray(low_res)
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3:
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 4 and arr.shape[1] == 1:
        return [arr[i, 0] for i in range(arr.shape[0])]
    if arr.ndim == 4:
        return [arr[i] for i in range(arr.shape[0])]
    return []


def min_area_px2(ai_config: dict) -> int:
    raw = ai_config.get("min_area", 100)
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def ai_score_threshold(ai_config: dict, model_params: dict | None = None) -> list[tuple[str, float]]:
    model_name = str(ai_config.get("model", "")).lower()
    params = model_params or {}
    thresholds: list[tuple[str, float]] = []

    def _add(key: str, label: str | None = None) -> None:
        value = params.get(key)
        if value is None or value == "":
            return
        try:
            thresholds.append((label or key, float(value)))
        except (TypeError, ValueError):
            return

    if "yolo" in model_name:
        _add("conf", "confidence")
    if "detr" in model_name:
        _add("threshold", "confidence")
    if "sam3" in model_name or "sam 3" in model_name:
        _add("confidence_threshold", "confidence")
    if "sam" in model_name and "sam3" not in model_name:
        _add("pred_iou_thresh", "pred_iou")
        _add("stability_score_thresh", "stability_score")
    if "rcnn" in model_name or "r-cnn" in model_name:
        _add("box_score_thresh", "box_score")
        _add("rpn_score_thresh", "rpn_score")

    return thresholds


def has_box_meeting_min_area(boxes: Sequence[Sequence[int]], min_area: int) -> bool:
    for box in boxes or []:
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area >= min_area:
            return True
    return False


def filter_prediction_by_label(prediction, label: str):
    """Keep only predictions that match the requested label."""
    if not prediction.labels:
        return None

    target = label.strip().lower()
    if not target:
        return None

    matched = [
        idx for idx, lbl in enumerate(prediction.labels)
        if target in str(lbl).strip().lower()
    ]
    if not matched:
        return None

    prediction.boxes = [prediction.boxes[i] for i in matched]
    prediction.labels = [prediction.labels[i] for i in matched]
    if prediction.scores:
        prediction.scores = [prediction.scores[i] for i in matched]

    if prediction.mask is not None:
        prediction.mask = filter_mask_by_indices(prediction.mask, matched)

    return prediction


def filter_prediction_by_polygon_area(ai_config, prediction) -> bool:
    min_area = min_area_px2(ai_config)
    if min_area <= 0 or prediction is None or prediction.mask is None:
        return True

    mask_array = normalize_mask_values(prediction.mask, preserve_instances=True)
    if mask_array is None or mask_array.ndim != 2:
        return True

    ids, counts = np.unique(mask_array, return_counts=True)
    keep_ids = [int(v) for v, c in zip(ids, counts) if v != 0 and c >= min_area]
    if not keep_ids:
        prediction.mask = None
        prediction.boxes = []
        prediction.labels = []
        prediction.scores = []
        return False

    keep_indices = [v - 1 for v in keep_ids]
    max_id = max(keep_ids)

    if prediction.boxes and max_id <= len(prediction.boxes):
        prediction.boxes = [prediction.boxes[i] for i in keep_indices if i < len(prediction.boxes)]
        if prediction.labels:
            prediction.labels = [prediction.labels[i] for i in keep_indices if i < len(prediction.labels)]
        if prediction.scores:
            prediction.scores = [prediction.scores[i] for i in keep_indices if i < len(prediction.scores)]

    prediction.mask = filter_mask_by_indices(mask_array, keep_indices)
    return True

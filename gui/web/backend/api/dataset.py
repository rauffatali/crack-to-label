"""
Dataset endpoints: load, validate, info, labels.
"""

from __future__ import annotations

import logging
import os
import asyncio
import threading
import uuid
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi import WebSocket, WebSocketDisconnect

from ..schemas import (
    DatasetLoadRequest,
    DatasetLoadResponse,
    DatasetStats,
    DatasetValidateResponse,
    DatasetValidateJobStatus,
    ImageInfo,
    JobResponse,
    SuccessResponse,
)
from ..session import get_session

try:
    from PIL import Image

    _PIL_OK = True
except ImportError:
    _PIL_OK = False

try:
    import numpy as np

    _NUMPY_OK = True
except ImportError:
    _NUMPY_OK = False

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/dataset", tags=["dataset"])
ws_router = APIRouter()

# ---------------------------------------------------------------------------
# Core imports (wrapped so missing optional deps don't break the whole server)
# ---------------------------------------------------------------------------

try:
    from core.io.data_loader import (
        find_annotation_files,
        extract_dataset_labels,
        get_dataset_info,
        load_coco_annotations,
        load_images,
        load_voc_annotations,
        load_yolo_annotations,
        validate_dataset_structure,
    )

    _DATA_LOADER_OK = True
except ImportError as _e:
    logger.error("core.io.data_loader import failed: %s", _e)
    _DATA_LOADER_OK = False

try:
    from core.state.app import AppState, ImageAnnotation

    _APP_STATE_OK = True
except ImportError as _e:
    logger.error("core.state.app import failed: %s", _e)
    _APP_STATE_OK = False

try:
    from core.controllers.annotation import AnnotationController

    _CONTROLLER_OK = True
except ImportError as _e:
    logger.error("core.controllers.annotation import failed: %s", _e)
    _CONTROLLER_OK = False

# ---------------------------------------------------------------------------
# Default crack/pavement label set
# ---------------------------------------------------------------------------

DEFAULT_LABELS: List[str] = [
    "alligator",
    "longitudinal",
    "transverse",
    "diagonal",
    "block",
    "reflective",
    "edge",
    "pothole",
]

# Heatmap behavior tuned for external analytics parity:
# small/medium regions contribute by coverage; very large regions use center fallback
# to avoid inflating the global floor across the full grid.
HEATMAP_LARGE_REGION_AREA_RATIO = 0.50

# Polygon-only datasets often under-index when using binary cell hits only.
# Apply a gentle density post-process for polygon-only heatmaps.
HEATMAP_POLYGON_BLUR_SIGMA_RATIO = 0.115
HEATMAP_POLYGON_GAMMA = 2.3
HEATMAP_POLYGON_LOW_CUTOFF = 0.04
HEATMAP_POLYGON_DENSITY_SCALE = 0.2555

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_dataset_stats(info: dict) -> Optional[DatasetStats]:
    """Convert the raw info dict from get_dataset_info() into a DatasetStats."""
    if not info or not info.get("valid"):
        return None

    formats_raw: dict = info.get("formats", {})
    detected_formats: List[str] = []
    for fmt_name, fmt_data in formats_raw.items():
        count = (
            fmt_data.get("count", 0)
            or fmt_data.get("boxes", 0)
            or fmt_data.get("polygons", 0)
        )
        if count and count > 0:
            detected_formats.append(fmt_name)

    annotation_types: List[str] = info.get("annotation_types", [])
    if annotation_types:
        detected_formats = annotation_types

    total = int(info.get("num_images", 0) or 0)
    bbox_files = int(info.get("bbox_files", 0) or 0)
    polygon_files = int(info.get("polygon_files", 0) or 0)
    mask_files = int(info.get("mask_files", 0) or 0)
    total_boxes = int(info.get("total_boxes", 0) or 0)
    total_polygons = int(info.get("total_polygons", 0) or 0)

    bbox_files, polygon_files, total_boxes, total_polygons = _resolve_non_stacked_totals(
        formats_raw=formats_raw,
        fallback_bbox_files=bbox_files,
        fallback_polygon_files=polygon_files,
        fallback_total_boxes=total_boxes,
        fallback_total_polygons=total_polygons,
    )

    # NOTE: annotated_images is best-effort (we don't map annotation files to image ids here).
    annotated = max(bbox_files, polygon_files, mask_files)

    return DatasetStats(
        total_images=total,
        annotated_images=min(annotated, total),
        formats=detected_formats,
        bbox_files=bbox_files,
        polygon_files=polygon_files,
        mask_files=mask_files,
        total_boxes=total_boxes,
        total_polygons=total_polygons,
        formats_breakdown=formats_raw or {},
    )


def _build_dataset_stats_from_index(index) -> Optional[DatasetStats]:
    """
    Build DatasetStats directly from the DatasetIndex returned by
    core.io.data_loader.validate_dataset_structure.
    This avoids a second scan via get_dataset_info() and is more robust for /validate.
    """
    if not index:
        return None
    try:
        total = len(getattr(index, "images", []) or [])
        ann = getattr(index, "annotation_stats", None)
        if not ann:
            return DatasetStats(total_images=total, annotated_images=0, formats=[])

        formats_raw = getattr(ann, "formats", None) or {}
        bbox_files = int(getattr(ann, "bbox_files", 0) or 0)
        polygon_files = int(getattr(ann, "polygon_files", 0) or 0)
        mask_files = int(getattr(ann, "mask_files", 0) or 0)
        total_boxes = int(getattr(ann, "total_boxes", 0) or 0)
        total_polygons = int(getattr(ann, "total_polygons", 0) or 0)

        bbox_files, polygon_files, total_boxes, total_polygons = _resolve_non_stacked_totals(
            formats_raw=formats_raw,
            fallback_bbox_files=bbox_files,
            fallback_polygon_files=polygon_files,
            fallback_total_boxes=total_boxes,
            fallback_total_polygons=total_polygons,
        )

        detected_formats: List[str] = []
        for fmt_name, fmt_data in (formats_raw or {}).items():
            if not isinstance(fmt_data, dict):
                continue
            count = (
                fmt_data.get("count", 0)
                or fmt_data.get("boxes", 0)
                or fmt_data.get("polygons", 0)
            )
            if count and count > 0:
                detected_formats.append(str(fmt_name))

        annotated = max(bbox_files, polygon_files, mask_files)

        return DatasetStats(
            total_images=total,
            annotated_images=min(annotated, total),
            formats=detected_formats,
            bbox_files=bbox_files,
            polygon_files=polygon_files,
            mask_files=mask_files,
            total_boxes=total_boxes,
            total_polygons=total_polygons,
            formats_breakdown=formats_raw or {},
        )
    except Exception:
        return None


def _build_image_list(images: List[str]) -> List[ImageInfo]:
    return [
        ImageInfo(
            id=idx,
            filename=os.path.basename(rel),
            rel_path=rel,
        )
        for idx, rel in enumerate(images)
    ]


def _fmt_metric(formats_raw: Dict[str, Any], fmt_name: str, metric: str) -> int:
    node = formats_raw.get(fmt_name, {}) if isinstance(formats_raw, dict) else {}
    if not isinstance(node, dict):
        return 0
    try:
        return int(node.get(metric, 0) or 0)
    except Exception:
        return 0


def _resolve_non_stacked_totals(
    *,
    formats_raw: Dict[str, Any],
    fallback_bbox_files: int,
    fallback_polygon_files: int,
    fallback_total_boxes: int,
    fallback_total_polygons: int,
) -> Tuple[int, int, int, int]:
    """
    Derive headline counts without stacking multiple annotation formats.

    Datasets can carry equivalent labels in YOLO/VOC/COCO simultaneously.
    Summed counters can therefore inflate totals. For headline fields we use
    the strongest single-source signal per annotation type while preserving
    full per-format breakdown in `formats_breakdown`.
    """
    yolo_bbox_files = _fmt_metric(formats_raw, "YOLO_BBOX", "count")
    yolo_bbox_total = _fmt_metric(formats_raw, "YOLO_BBOX", "boxes")
    yolo_seg_files = _fmt_metric(formats_raw, "YOLO_SEG", "count")
    yolo_seg_total = _fmt_metric(formats_raw, "YOLO_SEG", "polygons")

    voc_files = _fmt_metric(formats_raw, "VOC", "count")
    voc_boxes = _fmt_metric(formats_raw, "VOC", "boxes")
    voc_polygons = _fmt_metric(formats_raw, "VOC", "polygons")

    coco_files = _fmt_metric(formats_raw, "COCO", "count")
    coco_boxes = _fmt_metric(formats_raw, "COCO", "boxes")
    coco_polygons = _fmt_metric(formats_raw, "COCO", "polygons")

    bbox_file_candidates = [
        yolo_bbox_files,
        voc_files if voc_boxes > 0 else 0,
        min(coco_files, coco_boxes) if coco_boxes > 0 else 0,
    ]
    polygon_file_candidates = [
        yolo_seg_files,
        voc_files if voc_polygons > 0 else 0,
        min(coco_files, coco_polygons) if coco_polygons > 0 else 0,
    ]

    box_count_candidates = [yolo_bbox_total, voc_boxes, coco_boxes]
    polygon_count_candidates = [yolo_seg_total, voc_polygons, coco_polygons]

    bbox_files = (
        max(bbox_file_candidates)
        if any(v > 0 for v in bbox_file_candidates)
        else int(fallback_bbox_files or 0)
    )
    polygon_files = (
        max(polygon_file_candidates)
        if any(v > 0 for v in polygon_file_candidates)
        else int(fallback_polygon_files or 0)
    )
    total_boxes = (
        max(box_count_candidates)
        if any(v > 0 for v in box_count_candidates)
        else int(fallback_total_boxes or 0)
    )
    total_polygons = (
        max(polygon_count_candidates)
        if any(v > 0 for v in polygon_count_candidates)
        else int(fallback_total_polygons or 0)
    )

    return bbox_files, polygon_files, total_boxes, total_polygons


def _require_core():
    if not _DATA_LOADER_OK or not _APP_STATE_OK or not _CONTROLLER_OK:
        raise HTTPException(
            status_code=500,
            detail="core modules are not importable – check your Python environment.",
        )


def _infer_split(rel_path: str) -> str:
    """Infer split name from relative image path."""
    parts = rel_path.replace("\\", "/").split("/")
    if not parts:
        return "other"
    head = parts[0].strip().lower()
    if head == "train":
        return "train"
    if head in {"val", "valid", "validation"}:
        return "val"
    if head == "test":
        return "test"
    return "other"


def _safe_image_size(dataset_path: Path, rel_path: str) -> Tuple[int, int]:
    """Return image size as (width, height), or (0, 0) on failure."""
    if not _PIL_OK:
        return (0, 0)
    try:
        image_path = dataset_path / rel_path
        with Image.open(image_path) as img:
            return (int(img.width), int(img.height))
    except Exception:
        return (0, 0)


def _empty_split_counts() -> Dict[str, int]:
    return {"train": 0, "val": 0, "test": 0, "other": 0}


def _to_polygon_lists(polygons_raw: List[Any]) -> List[List[List[int]]]:
    """Convert mixed polygon point tuples/lists to [[x, y], ...] polygons."""
    polygons: List[List[List[int]]] = []
    for poly in polygons_raw or []:
        pts: List[List[int]] = []
        for pt in poly or []:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([int(pt[0]), int(pt[1])])
        if len(pts) >= 3:
            polygons.append(pts)
    return polygons


def _load_annotation_for_analytics(
    dataset_path: Path,
    rel_path: str,
    class_labels: List[str],
    image_width: int,
    image_height: int,
    app_state: Optional[AppState],
) -> Tuple[List[List[float]], List[str], List[List[List[int]]], List[str]]:
    """
    Load one image annotation with the same format-priority behavior used in web API.

    Priority:
    - Boxes: YOLO_BBOX > VOC > COCO
    - Polygons: YOLO_SEG > VOC_SEG > COCO_SEG
    """
    abs_path = str(dataset_path / rel_path)
    if app_state is not None:
        existing = (app_state.annotations or {}).get(abs_path)
        if existing is not None:
            boxes = [
                [float(v) for v in box[:4]]
                for box in (existing.boxes or [])
                if isinstance(box, (list, tuple)) and len(box) >= 4
            ]
            box_labels = [str(v or "") for v in list(existing.labels or [])[: len(boxes)]]
            while len(box_labels) < len(boxes):
                box_labels.append("")

            polygons = _to_polygon_lists(list(existing.polygons or []))
            polygon_labels = [
                str(v or "")
                for v in list(existing.polygon_labels or [])[: len(polygons)]
            ]
            while len(polygon_labels) < len(polygons):
                polygon_labels.append("")

            return boxes, box_labels, polygons, polygon_labels

    boxes: List[List[float]] = []
    box_labels: List[str] = []
    polygons: List[List[List[int]]] = []
    polygon_labels: List[str] = []

    ann_files = find_annotation_files(rel_path, str(dataset_path))

    if "YOLO_BBOX" in ann_files and image_width > 0 and image_height > 0:
        yolo_path = ann_files["YOLO_BBOX"][0]
        b, bl, _, _ = load_yolo_annotations(
            yolo_path,
            image_width,
            image_height,
            class_labels,
            labels_from_dataset=bool(class_labels),
        )
        boxes = [[float(v) for v in box] for box in (b or [])]
        box_labels = [str(v or "") for v in (bl or [])]

    if not boxes and "VOC" in ann_files:
        voc_path = ann_files["VOC"][0]
        b, bl, _, _ = load_voc_annotations(voc_path)
        boxes = [[float(v) for v in box] for box in (b or [])]
        box_labels = [str(v or "") for v in (bl or [])]

    if not boxes and "COCO" in ann_files:
        coco_path = ann_files["COCO"][0]
        b, bl, _, _ = load_coco_annotations(coco_path, rel_path)
        boxes = [[float(v) for v in box] for box in (b or [])]
        box_labels = [str(v or "") for v in (bl or [])]

    if "YOLO_SEG" in ann_files and image_width > 0 and image_height > 0:
        yolo_path = ann_files["YOLO_SEG"][0]
        _, _, p, pl = load_yolo_annotations(
            yolo_path,
            image_width,
            image_height,
            class_labels,
            labels_from_dataset=bool(class_labels),
        )
        polygons = _to_polygon_lists(p or [])
        polygon_labels = [str(v or "") for v in (pl or [])]

    if not polygons and "VOC_SEG" in ann_files and "VOC" in ann_files:
        voc_xml = ann_files["VOC"][0]
        mask_path = ann_files["VOC_SEG"][0]
        _, _, p, pl = load_voc_annotations(voc_xml, mask_path)
        polygons = _to_polygon_lists(p or [])
        polygon_labels = [str(v or "") for v in (pl or [])]

    if not polygons and "COCO_SEG" in ann_files:
        coco_path = ann_files["COCO_SEG"][0]
        _, _, p, pl = load_coco_annotations(coco_path, rel_path)
        polygons = _to_polygon_lists(p or [])
        polygon_labels = [str(v or "") for v in (pl or [])]

    box_labels = box_labels[: len(boxes)]
    while len(box_labels) < len(boxes):
        box_labels.append("")

    polygon_labels = polygon_labels[: len(polygons)]
    while len(polygon_labels) < len(polygons):
        polygon_labels.append("")

    return boxes, box_labels, polygons, polygon_labels


def _increment_heatmap(grid: List[List[int]], x: float, y: float) -> None:
    """Increment one heatmap cell from normalized [0, 1] coordinates."""
    if not grid or not grid[0]:
        return
    if x < 0 or y < 0:
        return

    h = len(grid)
    w = len(grid[0])
    gx = min(w - 1, max(0, int(x * w)))
    gy = min(h - 1, max(0, int(y * h)))
    grid[gy][gx] += 1


def _increment_heatmap_box(
    grid: List[List[int]],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> None:
    """Increment grid cells whose centers lie inside a normalized [0, 1] rectangle."""
    if not grid or not grid[0]:
        return

    h = len(grid)
    w = len(grid[0])

    nx1 = max(0.0, min(1.0, min(x1, x2)))
    ny1 = max(0.0, min(1.0, min(y1, y2)))
    nx2 = max(0.0, min(1.0, max(x1, x2)))
    ny2 = max(0.0, min(1.0, max(y1, y2)))

    if nx2 <= nx1 or ny2 <= ny1:
        return

    gx0 = min(w - 1, max(0, int(math.floor(nx1 * w))))
    gy0 = min(h - 1, max(0, int(math.floor(ny1 * h))))
    gx1 = min(w - 1, max(0, int(math.ceil(nx2 * w) - 1)))
    gy1 = min(h - 1, max(0, int(math.ceil(ny2 * h) - 1)))

    hit = False
    for gy in range(gy0, gy1 + 1):
        cy = (gy + 0.5) / float(h)
        if cy < ny1 or cy > ny2:
            continue
        row = grid[gy]
        for gx in range(gx0, gx1 + 1):
            cx = (gx + 0.5) / float(w)
            if nx1 <= cx <= nx2:
                row[gx] += 1
                hit = True

    # Keep tiny/very thin boxes visible at this grid resolution.
    if not hit:
        cx = (nx1 + nx2) * 0.5
        cy = (ny1 + ny2) * 0.5
        _increment_heatmap(grid, cx, cy)


def _point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in normalized coordinates."""
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if (yi > y) != (yj > y):
            denom = yj - yi
            if abs(denom) < 1e-12:
                denom = 1e-12
            x_cross = (xj - xi) * (y - yi) / denom + xi
            if x < x_cross:
                inside = not inside
        j = i

    return inside


def _increment_heatmap_polygon(
    grid: List[List[int]],
    polygon: List[Tuple[float, float]],
) -> None:
    """Increment grid cells whose centers fall inside a normalized polygon."""
    if not grid or not grid[0] or len(polygon) < 3:
        return

    h = len(grid)
    w = len(grid[0])

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]

    min_x = max(0.0, min(1.0, min(xs)))
    min_y = max(0.0, min(1.0, min(ys)))
    max_x = max(0.0, min(1.0, max(xs)))
    max_y = max(0.0, min(1.0, max(ys)))

    if max_x <= min_x or max_y <= min_y:
        return

    gx0 = min(w - 1, max(0, int(math.floor(min_x * w))))
    gy0 = min(h - 1, max(0, int(math.floor(min_y * h))))
    gx1 = min(w - 1, max(0, int(math.ceil(max_x * w) - 1)))
    gy1 = min(h - 1, max(0, int(math.ceil(max_y * h) - 1)))

    hit = False
    for gy in range(gy0, gy1 + 1):
        cy = (gy + 0.5) / float(h)
        row = grid[gy]
        for gx in range(gx0, gx1 + 1):
            cx = (gx + 0.5) / float(w)
            if _point_in_polygon(cx, cy, polygon):
                row[gx] += 1
                hit = True

    # Keep very small polygons visible at this grid resolution.
    if not hit:
        cx = sum(xs) / float(len(xs))
        cy = sum(ys) / float(len(ys))
        _increment_heatmap(grid, cx, cy)


def _gaussian_blur_grid(grid: "np.ndarray", sigma: float) -> "np.ndarray":
    """Apply separable Gaussian blur to a 2D grid using NumPy only."""
    if sigma <= 0.0:
        return grid

    radius = max(1, int(round(3.0 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 0.0:
        return grid
    kernel /= kernel_sum

    padded_x = np.pad(grid, ((0, 0), (radius, radius)), mode="reflect")
    temp = np.empty_like(grid, dtype=np.float64)
    for y in range(grid.shape[0]):
        temp[y, :] = np.convolve(padded_x[y, :], kernel, mode="valid")

    padded_y = np.pad(temp, ((radius, radius), (0, 0)), mode="reflect")
    out = np.empty_like(grid, dtype=np.float64)
    for x in range(grid.shape[1]):
        out[:, x] = np.convolve(padded_y[:, x], kernel, mode="valid")

    return out


def _postprocess_polygon_only_heatmap(
    grid: List[List[int]],
    grid_size: int,
    box_hits: int,
    polygon_hits: int,
) -> List[List[int]]:
    """
    Improve polygon-only heatmap comparability by smoothing and contrast remapping.
    Leaves mixed/box datasets untouched.
    """
    if not _NUMPY_OK:
        return grid
    if not grid or not grid[0]:
        return grid
    if polygon_hits <= 0 or box_hits > 0:
        return grid

    try:
        arr = np.array(grid, dtype=np.float64)
        if arr.size == 0:
            return grid

        max_before = float(arr.max())
        if max_before <= 0.0:
            return grid

        sigma = max(0.0, float(grid_size) * HEATMAP_POLYGON_BLUR_SIGMA_RATIO)
        if sigma > 0.0:
            arr = _gaussian_blur_grid(arr, sigma=sigma)

        max_after = float(arr.max())
        if max_after <= 0.0:
            return grid

        arr = arr / max_after
        arr = np.power(arr, HEATMAP_POLYGON_GAMMA)

        if HEATMAP_POLYGON_LOW_CUTOFF > 0.0:
            arr = (arr - HEATMAP_POLYGON_LOW_CUTOFF) / (1.0 - HEATMAP_POLYGON_LOW_CUTOFF)
            arr = np.clip(arr, 0.0, 1.0)

        target_max = max(
            1,
            int(round(float(polygon_hits) * HEATMAP_POLYGON_DENSITY_SCALE)),
        )

        arr = np.rint(arr * float(target_max))
        arr = np.clip(arr, 0.0, float(target_max))

        return arr.astype(int).tolist()
    except Exception as exc:
        logger.warning("polygon heatmap post-process failed: %s", exc)
        return grid


def _percentile(values: List[int], p: float) -> float:
    """Linear percentile interpolation for p in [0, 1]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _bucket_object_count(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if 2 <= count <= 4:
        return "2-4"
    if 5 <= count <= 7:
        return "5-7"
    if 8 <= count <= 10:
        return "8-10"
    if 11 <= count <= 13:
        return "11-13"
    return "14+"


def _median_int(values: List[int]) -> int:
    if not values:
        return 0
    return int(round(float(statistics.median(values))))


# ---------------------------------------------------------------------------
# POST /api/dataset/load
# ---------------------------------------------------------------------------


@router.post("/load", response_model=DatasetLoadResponse)
def load_dataset(body: DatasetLoadRequest) -> DatasetLoadResponse:
    """
    Load a dataset from the given path into the session.

    1. Validates the path structure.
    2. Discovers all images and labels.
    3. Initialises AppState + AnnotationController in the session.
    """
    _require_core()

    raw_path = body.path.strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="path must not be empty.")

    dataset_path = Path(raw_path)

    # ---- validate -----------------------------------------------------------
    try:
        is_valid, message, index = validate_dataset_structure(str(dataset_path))
    except Exception as exc:
        logger.exception("validate_dataset_structure raised")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not is_valid:
        return DatasetLoadResponse(
            success=False,
            message=message,
            images=[],
            labels=[],
            stats=None,
        )

    # ---- gather images ------------------------------------------------------
    try:
        images: List[str] = load_images(str(dataset_path))
    except Exception as exc:
        logger.exception("load_images raised")
        raise HTTPException(
            status_code=500, detail=f"Failed to load images: {exc}"
        ) from exc

    # ---- gather labels ------------------------------------------------------
    try:
        labels: List[str] = extract_dataset_labels(str(dataset_path))
    except Exception as exc:
        logger.warning("extract_dataset_labels raised: %s – using defaults", exc)
        labels = []

    if not labels:
        labels = list(DEFAULT_LABELS)

    # ---- dataset stats (best-effort) ----------------------------------------
    # Prefer index-derived stats (single scan, includes masks reliably).
    stats: Optional[DatasetStats] = _build_dataset_stats_from_index(index)
    if stats is None:
        try:
            info = get_dataset_info(str(dataset_path))
            stats = _build_dataset_stats(info)
        except Exception as exc:
            logger.warning("get_dataset_info raised: %s", exc)

    # ---- initialise session state -------------------------------------------
    session = get_session()
    session.reset()  # clear any previous dataset

    try:
        app_state = AppState()
        app_state.reset(
            dataset_path=dataset_path,
            images=images,
            class_labels=labels,
        )
        controller = AnnotationController(app_state)

        session.dataset_path = dataset_path
        session.images = images
        session.labels = labels
        session.app_state = app_state
        session.controller = controller
    except Exception as exc:
        logger.exception("Failed to initialise AppState / AnnotationController")
        raise HTTPException(
            status_code=500, detail=f"Session init failed: {exc}"
        ) from exc

    return DatasetLoadResponse(
        success=True,
        message=f"Loaded {len(images)} image(s) from '{dataset_path.name}'.",
        images=_build_image_list(images),
        labels=labels,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# POST /api/dataset/validate
# ---------------------------------------------------------------------------


@router.post("/validate", response_model=DatasetValidateResponse)
def validate_dataset(body: DatasetLoadRequest) -> DatasetValidateResponse:
    """
    Validate a dataset path without loading it into the session.
    """
    _require_core()

    raw_path = body.path.strip()
    if not raw_path:
        return DatasetValidateResponse(valid=False, message="path must not be empty.")

    dataset_path = Path(raw_path)

    try:
        is_valid, message, index = validate_dataset_structure(str(dataset_path))
    except Exception as exc:
        logger.exception("validate_dataset_structure raised")
        return DatasetValidateResponse(valid=False, message=str(exc))

    stats: Optional[DatasetStats] = None
    if is_valid:
        # Prefer index-derived stats (single scan, includes masks reliably)
        stats = _build_dataset_stats_from_index(index)
        if stats is None:
            try:
                info = get_dataset_info(str(dataset_path))
                stats = _build_dataset_stats(info)
            except Exception as exc:
                logger.warning("get_dataset_info raised: %s", exc)

    return DatasetValidateResponse(valid=is_valid, message=message, stats=stats)


# ---------------------------------------------------------------------------
# POST /api/dataset/validate-async  (progress + status)
# ---------------------------------------------------------------------------


def _run_validate_job(job_id: str, dataset_path: str) -> None:
    session = get_session()

    def _update(**kwargs):
        session.update_dataset_job(job_id, **kwargs)

    _update(progress=0.01, message="Starting validation…", done=False, error=None, stats=None)

    try:
        def _progress_cb(percent: int, message: str) -> None:
            # Map 0-100 → 0.02-0.90 range, leave headroom for final stats/format parsing.
            pct = 0.02 + 0.88 * (max(0, min(100, int(percent))) / 100.0)
            _update(progress=pct, message=message)

        is_valid, msg, index = validate_dataset_structure(dataset_path, progress_cb=_progress_cb)
        if not is_valid:
            _update(progress=1.0, message=msg, done=True, error=msg, stats=None)
            return

        stats = _build_dataset_stats_from_index(index)
        _update(progress=1.0, message=msg, done=True, error=None, stats=stats.model_dump() if stats else None)
    except Exception as exc:
        _update(progress=1.0, message=str(exc), done=True, error=str(exc), stats=None)


@router.post("/validate-async", response_model=JobResponse)
def validate_dataset_async(body: DatasetLoadRequest) -> JobResponse:
    """
    Validate dataset structure in a background thread and stream progress via:
      - GET /api/dataset/validate-status/{job_id}
      - WS  /ws/dataset/validate/{job_id}
    """
    _require_core()

    raw_path = body.path.strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="path must not be empty.")

    dataset_path = str(Path(raw_path))
    job_id = uuid.uuid4().hex
    session = get_session()
    session.update_dataset_job(job_id, progress=0.0, message="Queued…", done=False, error=None, stats=None)

    thread = threading.Thread(
        target=_run_validate_job,
        args=(job_id, dataset_path),
        daemon=True,
        name=f"dataset-validate-{job_id[:8]}",
    )
    thread.start()

    return JobResponse(job_id=job_id)


@router.get("/validate-status/{job_id}", response_model=DatasetValidateJobStatus)
def validate_dataset_status(job_id: str) -> DatasetValidateJobStatus:
    session = get_session()
    job = (session.dataset_jobs or {}).get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    return DatasetValidateJobStatus(
        progress=float(job.get("progress", 0.0)),
        message=str(job.get("message", "")),
        done=bool(job.get("done", False)),
        error=job.get("error"),
        stats=job.get("stats"),
    )


@ws_router.websocket("/ws/dataset/validate/{job_id}")
async def ws_dataset_validate(websocket: WebSocket, job_id: str) -> None:
    session = get_session()
    await websocket.accept()
    try:
        while True:
            job = (session.dataset_jobs or {}).get(job_id)
            if not job:
                await websocket.send_json({"progress": 1.0, "message": "Unknown job_id.", "done": True, "error": "not_found"})
                await websocket.close()
                return
            payload = {
                "progress": float(job.get("progress", 0.0)),
                "message": str(job.get("message", "")),
                "done": bool(job.get("done", False)),
                "error": job.get("error"),
                "stats": job.get("stats"),
            }
            await websocket.send_json(payload)
            if payload["done"]:
                await websocket.close()
                return
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# GET /api/dataset/info
# ---------------------------------------------------------------------------


@router.get("/info")
def dataset_info() -> dict:
    """Return metadata about the currently loaded dataset."""
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    dataset_path = session.dataset_path

    info: dict = {}
    try:
        if _DATA_LOADER_OK:
            info = get_dataset_info(str(dataset_path))
    except Exception as exc:
        logger.warning("get_dataset_info raised: %s", exc)

    stats = _build_dataset_stats(info)

    return {
        "path": str(dataset_path),
        "name": dataset_path.name,
        "total_images": len(session.images),
        "labels": session.labels,
        "stats": stats.model_dump() if stats else None,
    }


# ---------------------------------------------------------------------------
# GET /api/dataset/analytics
# ---------------------------------------------------------------------------


@router.get("/analytics")
def dataset_analytics(
    grid_size: int = 50,
    max_points: int = 1500,
    class_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build dataset-level analytics payload for the Analytics web page.

    Notes:
    - Source of truth is saved/persisted annotations on disk.
    - Endpoint is intentionally compute-heavy and designed for manual "Regenerate".
    - class_name filters the heat map to one class label (all other analytics stay dataset-level).
    """
    _require_core()

    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    grid_size = max(10, min(int(grid_size), 100))
    max_points = max(200, min(int(max_points), 5000))
    heatmap_class = str(class_name or "").strip()
    if not heatmap_class or heatmap_class == "__all__":
        heatmap_class = ""

    dataset_path = Path(str(session.dataset_path))
    configured_labels: List[str] = []
    configured_set = set()
    for raw in session.labels or []:
        label = str(raw or "").strip()
        if not label or label in configured_set:
            continue
        configured_set.add(label)
        configured_labels.append(label)

    class_totals: Dict[str, int] = {label: 0 for label in configured_labels}
    class_splits: Dict[str, Dict[str, int]] = {
        label: _empty_split_counts() for label in configured_labels
    }
    split_seen = set()

    total_annotations = 0
    total_boxes_seen = 0
    total_polygons_seen = 0
    missing_annotation_images = 0
    null_examples = 0
    unknown_label_annotations = 0
    empty_label_annotations = 0
    tiny_boxes = 0
    invalid_size_images = 0

    areas_mp: List[float] = []
    widths: List[int] = []
    heights: List[int] = []
    object_counts_by_image: List[int] = []
    scatter_points: List[Dict[str, Any]] = []
    heat_grid: List[List[int]] = [[0 for _ in range(grid_size)] for _ in range(grid_size)]
    heat_boxes: List[Dict[str, Any]] = []
    heatmap_box_hits = 0
    heatmap_polygon_hits = 0
    size_bin_counter: Counter[str] = Counter()
    aspect_bin_counter: Counter[str] = Counter()

    for image_id, rel_path in enumerate(session.images or []):
        split = _infer_split(rel_path)
        if split in {"train", "val", "test"}:
            split_seen.add(split)

        width, height = _safe_image_size(dataset_path, rel_path)
        if width <= 0 or height <= 0:
            invalid_size_images += 1
        else:
            widths.append(width)
            heights.append(height)
            area_mp = (width * height) / 1_000_000.0
            areas_mp.append(area_mp)

            if area_mp < 0.05:
                size_bin_counter["tiny"] += 1
            elif area_mp < 0.20:
                size_bin_counter["small"] += 1
            elif area_mp < 1.20:
                size_bin_counter["medium"] += 1
            else:
                size_bin_counter["large"] += 1

            ratio = width / max(1, height)
            if 0.9 <= ratio <= 1.1:
                aspect_bin_counter["square"] += 1
            elif ratio > 1.1:
                aspect_bin_counter["landscape"] += 1
            else:
                aspect_bin_counter["portrait"] += 1

        try:
            boxes, box_labels, polygons, polygon_labels = _load_annotation_for_analytics(
                dataset_path=dataset_path,
                rel_path=rel_path,
                class_labels=session.labels or [],
                image_width=width,
                image_height=height,
                # Keep analytics strictly based on persisted files for external parity.
                app_state=None,
            )
            annotation_load_failed = False
        except Exception as exc:
            logger.warning("analytics annotation load failed for '%s': %s", rel_path, exc)
            boxes, box_labels, polygons, polygon_labels = [], [], [], []
            annotation_load_failed = True

        obj_count = len(boxes) + len(polygons)
        total_annotations += obj_count
        total_boxes_seen += len(boxes)
        total_polygons_seen += len(polygons)
        object_counts_by_image.append(obj_count)
        if annotation_load_failed:
            missing_annotation_images += 1
        elif obj_count == 0:
            null_examples += 1

        label_counter: Counter[str] = Counter()
        for raw_label in list(box_labels or []) + list(polygon_labels or []):
            label = str(raw_label or "").strip()
            if not label:
                empty_label_annotations += 1
                continue
            class_totals[label] = class_totals.get(label, 0) + 1
            if label not in class_splits:
                class_splits[label] = _empty_split_counts()
            class_splits[label][split] = class_splits[label].get(split, 0) + 1
            if label not in configured_set:
                unknown_label_annotations += 1
            label_counter[label] += 1

        if width > 0 and height > 0:
            image_area = max(1.0, float(width * height))
            width_f = float(width)
            height_f = float(height)

            for idx, box in enumerate(boxes):
                if len(box) < 4:
                    continue
                x1_raw, y1_raw, x2_raw, y2_raw = [float(v) for v in box[:4]]
                bw_raw = max(0.0, x2_raw - x1_raw)
                bh_raw = max(0.0, y2_raw - y1_raw)
                if (bw_raw * bh_raw) / image_area < 0.0008:
                    tiny_boxes += 1

                if heatmap_class:
                    box_label = str(box_labels[idx] if idx < len(box_labels) else "").strip()
                    if box_label != heatmap_class:
                        continue

                x1 = max(0.0, min(width_f, x1_raw))
                y1 = max(0.0, min(height_f, y1_raw))
                x2 = max(0.0, min(width_f, x2_raw))
                y2 = max(0.0, min(height_f, y2_raw))

                bx1 = min(x1, x2)
                by1 = min(y1, y2)
                bx2 = max(x1, x2)
                by2 = max(y1, y2)

                bw = max(0.0, bx2 - bx1)
                bh = max(0.0, by2 - by1)

                box_area_ratio = (bw * bh) / image_area
                if box_area_ratio > HEATMAP_LARGE_REGION_AREA_RATIO:
                    cx = ((bx1 + bx2) * 0.5) / width_f
                    cy = ((by1 + by2) * 0.5) / height_f
                    _increment_heatmap(heat_grid, cx, cy)
                else:
                    _increment_heatmap_box(
                        heat_grid,
                        bx1 / width_f,
                        by1 / height_f,
                        bx2 / width_f,
                        by2 / height_f,
                    )
                heatmap_box_hits += 1

                heat_boxes.append(
                    {
                        "image_id": image_id,
                        "split": split,
                        "label": str(box_labels[idx] if idx < len(box_labels) else ""),
                        "x": bx1 / width_f,
                        "y": by1 / height_f,
                        "w": bw / width_f,
                        "h": bh / height_f,
                    }
                )

            for idx, poly in enumerate(polygons):
                if len(poly) < 3:
                    continue
                if heatmap_class:
                    poly_label = str(
                        polygon_labels[idx] if idx < len(polygon_labels) else ""
                    ).strip()
                    if poly_label != heatmap_class:
                        continue
                norm_poly: List[Tuple[float, float]] = []
                for pt in poly:
                    if len(pt) >= 2:
                        px = float(pt[0])
                        py = float(pt[1])
                        nx = max(0.0, min(1.0, px / width_f))
                        ny = max(0.0, min(1.0, py / height_f))
                        norm_poly.append((nx, ny))

                if len(norm_poly) >= 3:
                    xs = [p[0] for p in norm_poly]
                    ys = [p[1] for p in norm_poly]
                    poly_bbox_area_ratio = (max(xs) - min(xs)) * (max(ys) - min(ys))
                    if poly_bbox_area_ratio > HEATMAP_LARGE_REGION_AREA_RATIO:
                        cx = sum(xs) / float(len(xs))
                        cy = sum(ys) / float(len(ys))
                        _increment_heatmap(heat_grid, cx, cy)
                    else:
                        _increment_heatmap_polygon(heat_grid, norm_poly)
                    heatmap_polygon_hits += 1

        scatter_points.append(
            {
                "image_id": image_id,
                "width": width,
                "height": height,
                "split": split,
                "objects": obj_count,
                "class_counts": dict(label_counter),
            }
        )

    # Keep configured labels first, then discovered extras by descending count.
    extra_labels = [label for label in class_totals.keys() if label not in configured_set]
    extra_labels.sort(key=lambda lbl: (-class_totals.get(lbl, 0), lbl.lower()))
    ordered_labels = configured_labels + extra_labels

    class_items = [
        {
            "label": label,
            "total": int(class_totals.get(label, 0)),
            "splits": class_splits.get(label, _empty_split_counts()),
        }
        for label in ordered_labels
    ]
    class_items.sort(key=lambda item: (-int(item["total"]), str(item["label"]).lower()))

    # Sample scatter points for efficient rendering.
    sampled_points = scatter_points
    if len(scatter_points) > max_points:
        stride = len(scatter_points) / float(max_points)
        sampled_points = []
        pos = 0.0
        while int(pos) < len(scatter_points):
            sampled_points.append(scatter_points[int(pos)])
            pos += stride
        if len(sampled_points) > max_points:
            sampled_points = sampled_points[:max_points]

    sampled_heat_boxes = heat_boxes
    max_heatmap_boxes = max(500, min(max_points * 3, 6000))
    if len(heat_boxes) > max_heatmap_boxes:
        stride = len(heat_boxes) / float(max_heatmap_boxes)
        sampled_heat_boxes = []
        pos = 0.0
        while int(pos) < len(heat_boxes):
            sampled_heat_boxes.append(heat_boxes[int(pos)])
            pos += stride
        if len(sampled_heat_boxes) > max_heatmap_boxes:
            sampled_heat_boxes = sampled_heat_boxes[:max_heatmap_boxes]

    heat_grid = _postprocess_polygon_only_heatmap(
        grid=heat_grid,
        grid_size=grid_size,
        box_hits=heatmap_box_hits,
        polygon_hits=heatmap_polygon_hits,
    )

    flat_heat = [v for row in heat_grid for v in row]
    heat_stats = {
        "min": int(min(flat_heat) if flat_heat else 0),
        "q1": int(round(_percentile(flat_heat, 0.25))),
        "median": int(round(_percentile(flat_heat, 0.50))),
        "q3": int(round(_percentile(flat_heat, 0.75))),
        "max": int(max(flat_heat) if flat_heat else 0),
    }

    hist_order = ["0", "1", "2-4", "5-7", "8-10", "11-13", "14+"]
    hist_counter: Counter[str] = Counter(_bucket_object_count(v) for v in object_counts_by_image)
    histogram_bins = [
        {
            "label": label,
            "count": int(hist_counter.get(label, 0)),
            "ratio": (
                float(hist_counter.get(label, 0)) / float(len(object_counts_by_image))
                if object_counts_by_image
                else 0.0
            ),
        }
        for label in hist_order
    ]

    total_images = len(session.images or [])
    avg_mp = float(sum(areas_mp) / len(areas_mp)) if areas_mp else 0.0
    median_mp = float(statistics.median(areas_mp)) if areas_mp else 0.0
    median_w = _median_int(widths)
    median_h = _median_int(heights)
    median_ratio = float(median_w) / float(median_h) if median_h > 0 else 1.0
    if 0.9 <= median_ratio <= 1.1:
        median_ratio_label = "square"
    elif median_ratio > 1.1:
        median_ratio_label = "landscape"
    else:
        median_ratio_label = "portrait"

    stats_info: Dict[str, Any] = {}
    try:
        stats_info = get_dataset_info(str(dataset_path))
    except Exception as exc:
        logger.warning("dataset analytics: get_dataset_info failed: %s", exc)

    stats = _build_dataset_stats(stats_info) if stats_info else None
    detected_formats = list(stats.formats) if stats else []
    has_boxes = bool((stats.total_boxes if stats else total_boxes_seen) > 0)
    has_polygons = bool((stats.total_polygons if stats else total_polygons_seen) > 0)
    has_annotations = total_annotations > 0

    recommended_formats: List[str] = []
    if has_boxes:
        recommended_formats.extend(["yolo_bbox", "voc", "coco"])
    if has_polygons:
        recommended_formats.extend(["yolo_seg", "mask_binary", "mask_instance"])
    # Deduplicate while preserving order.
    recommended_formats = list(dict.fromkeys(recommended_formats))

    readiness_warnings: List[str] = []
    if not has_annotations:
        readiness_warnings.append("No saved annotations found in dataset files.")
    if missing_annotation_images > 0:
        readiness_warnings.append(
            f"{missing_annotation_images} image(s) have no saved annotations."
        )
    if null_examples > 0:
        readiness_warnings.append(
            f"{null_examples} image(s) are null examples (saved annotation files with zero objects)."
        )
    if unknown_label_annotations > 0:
        readiness_warnings.append(
            f"{unknown_label_annotations} annotation(s) use labels outside configured classes."
        )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_images": total_images,
            "total_annotations": int(total_annotations),
            "avg_annotations_per_image": (
                float(total_annotations) / float(total_images) if total_images > 0 else 0.0
            ),
            "avg_image_mp": avg_mp,
            "min_image_mp": float(min(areas_mp)) if areas_mp else 0.0,
            "max_image_mp": float(max(areas_mp)) if areas_mp else 0.0,
            "median_image_mp": median_mp,
            "median_width": median_w,
            "median_height": median_h,
            "median_ratio_label": median_ratio_label,
            "annotated_images": int(total_images - missing_annotation_images),
            "missing_annotations": int(missing_annotation_images),
            "null_examples": int(null_examples),
            "null_label_annotations": int(empty_label_annotations),
            "total_classes": int(len(class_items)),
        },
        "classes": {
            "has_splits": bool(split_seen),
            "items": class_items,
        },
        "dimensions": {
            "points": sampled_points,
            "total_points": len(scatter_points),
            "size_bins": [
                {
                    "name": name,
                    "count": int(size_bin_counter.get(name, 0)),
                    "ratio": (
                        float(size_bin_counter.get(name, 0)) / float(total_images)
                        if total_images > 0
                        else 0.0
                    ),
                }
                for name in ["tiny", "small", "medium", "large"]
            ],
            "aspect_bins": [
                {
                    "name": name,
                    "count": int(aspect_bin_counter.get(name, 0)),
                    "ratio": (
                        float(aspect_bin_counter.get(name, 0)) / float(total_images)
                        if total_images > 0
                        else 0.0
                    ),
                }
                for name in ["portrait", "square", "landscape"]
            ],
        },
        "heatmap": {
            "grid_size": grid_size,
            "cells": heat_grid,
            "boxes": sampled_heat_boxes,
            "total_boxes": len(heat_boxes),
            "stats": heat_stats,
        },
        "histogram": {
            "bins": histogram_bins,
        },
        "quality_checks": {
            "missing_annotation_images": int(missing_annotation_images),
            "null_examples": int(null_examples),
            "null_label_annotations": int(empty_label_annotations),
            "unknown_label_annotations": int(unknown_label_annotations),
            "tiny_boxes": int(tiny_boxes),
            "invalid_size_images": int(invalid_size_images),
        },
        "export_readiness": {
            "has_annotations": has_annotations,
            "has_boxes": has_boxes,
            "has_polygons": has_polygons,
            "detected_formats": detected_formats,
            "recommended_formats": recommended_formats,
            "warnings": readiness_warnings,
        },
    }
    return payload


# ---------------------------------------------------------------------------
# POST /api/dataset/rescan
# ---------------------------------------------------------------------------


@router.post("/rescan", response_model=DatasetLoadResponse)
def rescan_dataset() -> DatasetLoadResponse:
    """
    Refresh the in-session dataset image list + stats after external changes
    (e.g. desktop collector saved new tiles) without resetting labels.

    Notes:
    - Preserves `session.labels` and applies them to `session.app_state.class_labels`.
    - Clears in-memory annotations for images that no longer exist (by abs path).
    """
    _require_core()
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    dataset_path = Path(str(session.dataset_path))

    # Re-validate and build fresh stats from index (single scan).
    try:
        is_valid, message, index = validate_dataset_structure(str(dataset_path))
    except Exception as exc:
        logger.exception("validate_dataset_structure raised during rescan")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not is_valid:
        return DatasetLoadResponse(
            success=False,
            message=message,
            images=[],
            labels=list(session.labels or []),
            stats=None,
        )

    try:
        images: List[str] = load_images(str(dataset_path))
    except Exception as exc:
        logger.exception("load_images raised during rescan")
        raise HTTPException(status_code=500, detail=f"Failed to load images: {exc}") from exc

    stats = _build_dataset_stats_from_index(index)

    # Dataset composition changed; force class-count recompute.
    session.invalidate_class_counts()

    # Update session + app_state
    session.images = images
    if session.app_state is not None:
        session.app_state.images = images
        session.app_state.dataset_path = dataset_path
        session.app_state.class_labels = list(session.labels or [])

        # Drop in-memory annotation entries for removed images
        try:
            abs_set = {str(dataset_path / rel) for rel in images}
            session.app_state.annotations = {
                k: v for k, v in (session.app_state.annotations or {}).items() if k in abs_set
            }
        except Exception:
            pass

    return DatasetLoadResponse(
        success=True,
        message=f"Rescanned dataset. Found {len(images)} image(s).",
        images=_build_image_list(images),
        labels=list(session.labels or []),
        stats=stats,
    )


# ---------------------------------------------------------------------------
# GET /api/dataset/labels
# ---------------------------------------------------------------------------


@router.get("/labels")
def dataset_labels() -> dict:
    """Return the class labels inferred from (or configured for) the current dataset."""
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    return {"labels": session.labels}


# ---------------------------------------------------------------------------
# PUT /api/dataset/labels
# ---------------------------------------------------------------------------


@router.put("/labels", response_model=SuccessResponse)
def update_labels(body: dict) -> SuccessResponse:
    """
    Update the class-label list for the current session.

    Body: {"labels": ["class_a", "class_b", ...]}
    """
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    new_labels = body.get("labels")
    if not isinstance(new_labels, list):
        raise HTTPException(status_code=422, detail='Body must be {"labels": [...]}')

    new_labels = [str(lbl).strip() for lbl in new_labels if str(lbl).strip()]
    session.labels = new_labels
    if session.app_state is not None:
        session.app_state.class_labels = new_labels
    session.invalidate_class_counts()

    return SuccessResponse(success=True, message=f"Updated {len(new_labels)} label(s).")


# ---------------------------------------------------------------------------
# GET /api/dataset/defaults
# ---------------------------------------------------------------------------


@router.get("/defaults")
def dataset_defaults() -> dict:
    """Return the built-in default label list for crack/pavement datasets."""
    return {"labels": DEFAULT_LABELS}


# ---------------------------------------------------------------------------
# POST /api/dataset/extract-labels  (path in body — no session required)
# ---------------------------------------------------------------------------


@router.post("/extract-labels")
def extract_labels_from_disk(body: DatasetLoadRequest) -> dict:
    """
    Read class names from annotation files on disk (same as CTk setup extract).

    Does not load the dataset into the server session; used from the web setup
    page before POST /load.
    """
    _require_core()

    raw_path = body.path.strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="path must not be empty.")

    dataset_path = Path(raw_path)

    try:
        is_valid, message, _index = validate_dataset_structure(str(dataset_path))
    except Exception as exc:
        logger.exception("validate_dataset_structure raised")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not is_valid:
        return {"labels": [], "ok": False, "message": message}

    try:
        labels: List[str] = extract_dataset_labels(str(dataset_path))
    except Exception as exc:
        logger.warning("extract_dataset_labels raised: %s", exc)
        return {
            "labels": [],
            "ok": False,
            "message": f"Could not extract labels: {exc}",
        }

    return {
        "labels": labels,
        "ok": True,
        "message": f"Found {len(labels)} label(s) in dataset files.",
    }

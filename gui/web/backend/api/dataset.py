"""
Dataset endpoints: load, validate, info, labels.
"""

from __future__ import annotations

import logging
import os
import json
import asyncio
import threading
import uuid
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi import WebSocket, WebSocketDisconnect
from core.labels import CORE_TARGET_LABELS
from core.io.utils import (
    image_path_context,
    resolve_dataset_export_read_dirs,
)

from ..schemas import (
    DatasetLoadRequest,
    DatasetLoadResponse,
    DatasetStats,
    AppProgressStats,
    DatasetValidateResponse,
    DatasetValidateJobStatus,
    ImageInfo,
    JobResponse,
    SuccessResponse,
)
from ..session import get_session
from ..services.annotation_persistence.save_coordination import (
    advance_dataset_export_generation,
    current_dataset_export_generation,
    dataset_export_lock,
)

try:
    from PIL import Image, ImageDraw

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

# Optional core imports (keep server running without optional deps).
try:
    from core.io.data_loader import (
        find_source_annotation_files,
        find_output_annotation_files,
        count_yolo_annotations,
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

try:
    from core.io.export import sync_dataset_exports

    _EXPORT_OK = True
except ImportError as _e:
    logger.error("core.io.export import failed: %s", _e)
    _EXPORT_OK = False

# ---------------------------------------------------------------------------
# Default crack/pavement label set
# ---------------------------------------------------------------------------

DEFAULT_LABELS: List[str] = [
    *CORE_TARGET_LABELS,
]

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
    """Build DatasetStats from validate_dataset_structure() index (avoid rescans)."""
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


def _source_label_map(session) -> List[str]:
    source = _normalize_labels(getattr(session, "source_labels", []) or [])
    if source:
        return source
    configured = _normalize_labels(getattr(session, "labels", []) or [])
    if configured:
        return configured
    return []


def _assignment_label_map(session) -> List[str]:
    configured = _normalize_labels(getattr(session, "labels", []) or [])
    return configured


def _is_output_source(source_name: str) -> bool:
    src = str(source_name or "").replace("\\", "/").strip().lower()
    return src.startswith("output/") or "/output/" in src


def _labels_for_annotation_source(
    source_name: str,
    *,
    source_labels: List[str],
    assignment_labels: List[str],
    fallback_labels: List[str],
) -> List[str]:
    if _is_output_source(source_name):
        return assignment_labels or source_labels or fallback_labels
    return source_labels or assignment_labels or fallback_labels


def _normalize_labels(values: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in values or []:
        label = str(raw or "").strip()
        if not label or label in seen:
            continue
        seen.add(label)
        out.append(label)
    return out


def _normalize_rename_log(raw_log: Any) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in list(raw_log or []):
        if not isinstance(item, dict):
            continue
        src = str(item.get("from") or "").strip()
        dst = str(item.get("to") or "").strip()
        if not src or not dst or src == dst:
            continue
        out.append((src, dst))
    return out


def _resolve_label_alias(label: str, aliases: Dict[str, str]) -> str:
    cur = str(label or "")
    seen = set()
    # Follow chains safely, e.g. A->B and B->C means A resolves to C.
    while cur in aliases and cur not in seen:
        seen.add(cur)
        nxt = str(aliases.get(cur) or "").strip()
        if not nxt or nxt == cur:
            break
        cur = nxt
    return cur


def _compose_label_aliases(
    existing_aliases: Dict[str, str],
    rename_log: List[Tuple[str, str]],
) -> Dict[str, str]:
    aliases: Dict[str, str] = {
        str(k): str(v)
        for k, v in (existing_aliases or {}).items()
        if str(k or "").strip() and str(v or "").strip() and str(k) != str(v)
    }
    for src, dst_raw in rename_log:
        src = str(src or "").strip()
        dst = str(dst_raw or "").strip()
        if not src or not dst or src == dst:
            continue
        resolved_dst = _resolve_label_alias(dst, aliases)
        # Allow explicit reversal (e.g. A->B then B->A): if resolving `dst`
        # loops back to `src`, keep the raw destination as the intended target.
        if resolved_dst == src:
            resolved_dst = dst
        if not resolved_dst:
            continue
        for key, val in list(aliases.items()):
            if str(val) == src:
                aliases[key] = resolved_dst
        aliases[src] = resolved_dst
    # Canonicalize chained mappings and drop no-op/self aliases.
    canonical: Dict[str, str] = {}
    for key, val in list(aliases.items()):
        src = str(key or "").strip()
        if not src:
            continue
        dst = _resolve_label_alias(str(val or "").strip(), aliases)
        if not dst or dst == src:
            continue
        canonical[src] = dst
    aliases = canonical
    return aliases


def _sanitize_aliases_for_active_labels(
    aliases: Dict[str, str],
    active_labels: List[str],
) -> Dict[str, str]:
    """
    Keep only aliases that map legacy labels to currently active labels.

    This prevents stale aliases from overriding active class names on startup
    (e.g. after renaming A->B and later B->A).
    """
    active = set(_normalize_labels(list(active_labels or [])))
    out: Dict[str, str] = {}
    for raw_src, raw_dst in list((aliases or {}).items()):
        src = str(raw_src or "").strip()
        dst = str(raw_dst or "").strip()
        if not src or not dst or src == dst:
            continue
        if src in active:
            continue
        if dst not in active:
            continue
        out[src] = dst
    return out


def _detect_existing_output_export_flags(dataset_path: Path, images: List[str]) -> Dict[str, bool]:
    """Detect which output annotation formats already exist across dataset images."""
    flags = {
        "export_yolo_bbox": False,
        "export_yolo_seg": False,
        "export_coco": False,
        "export_voc_bbox": False,
        "export_voc_seg": False,
    }
    for rel_path in list(images or []):
        try:
            out_files = find_output_annotation_files(rel_path, str(dataset_path))
        except Exception:
            out_files = {}
        if "YOLO_BBOX" in out_files:
            flags["export_yolo_bbox"] = True
        if "YOLO_SEG" in out_files:
            flags["export_yolo_seg"] = True
        if "COCO" in out_files or "COCO_SEG" in out_files:
            flags["export_coco"] = True
        if "VOC" in out_files:
            flags["export_voc_bbox"] = True
        if "VOC_SEG" in out_files:
            flags["export_voc_seg"] = True
        if all(flags.values()):
            break
    return flags


def _build_relabel_annotation_map(
    *,
    dataset_path: Path,
    images: List[str],
    source_labels: List[str],
    assignment_labels: List[str],
    aliases: Dict[str, str],
) -> Dict[str, ImageAnnotation]:
    """
    Build relabeled annotations for all dataset images from persisted disk state.

    This avoids dropping objects whose legacy label names are not present in the
    current class list during bulk rewrite.
    """
    source_map = _normalize_labels(list(source_labels or []))
    assignment_map = _normalize_labels(list(assignment_labels or []))
    out: Dict[str, ImageAnnotation] = {}
    for rel_path in list(images or []):
        width, height = _safe_image_size(dataset_path, rel_path)
        try:
            boxes, box_labels, polygons, polygon_labels = _load_annotation_for_analytics(
                dataset_path=dataset_path,
                rel_path=rel_path,
                class_labels=source_map or assignment_map,
                source_labels=source_map,
                assignment_labels=assignment_map,
                label_aliases=aliases or {},
                image_width=width,
                image_height=height,
                app_state=None,
            )
        except Exception:
            boxes, box_labels, polygons, polygon_labels = [], [], [], []
        if not boxes and not polygons:
            continue
        abs_path = str(dataset_path / rel_path)
        out[abs_path] = ImageAnnotation(
            boxes=[[float(v) for v in box[:4]] for box in (boxes or [])],
            labels=[str(v or "") for v in (box_labels or [])],
            polygons=[
                [[int(pt[0]), int(pt[1])] for pt in poly if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                for poly in (polygons or [])
            ],
            polygon_labels=[str(v or "") for v in (polygon_labels or [])],
        )
    return out


def _autosave_label_rename_outputs(
    *,
    dataset_path: Path,
    images: List[str],
    class_labels: List[str],
    source_labels: List[str],
    assignment_labels: List[str],
    aliases: Dict[str, str],
    min_area: int,
    simplify_factor: float,
    on_progress: Optional[Callable[[int, int], None]] = None,
    generation: Optional[int] = None,
    on_superseded: Optional[Callable[[], None]] = None,
) -> Tuple[int, bool]:
    """
    Rewrite existing output annotation label files after class rename.

    Returns:
      (rewritten_image_count, success)
    """
    if not _EXPORT_OK:
        return (0, False)
    flags = _detect_existing_output_export_flags(dataset_path, list(images or []))
    if not any(flags.values()):
        return (0, True)

    ann_map = _build_relabel_annotation_map(
        dataset_path=dataset_path,
        images=list(images or []),
        source_labels=list(source_labels or []),
        assignment_labels=list(assignment_labels or []),
        aliases=dict(aliases or {}),
    )
    if not ann_map:
        return (0, True)

    with dataset_export_lock(str(dataset_path)):
        if generation is not None and current_dataset_export_generation(str(dataset_path)) != int(generation):
            logger.info(
                "Skipping superseded label-rename export generation=%s dataset=%s",
                generation,
                dataset_path.name,
            )
            if on_superseded is not None:
                on_superseded()
            return (0, True)
        results = sync_dataset_exports(
            dataset_path=str(dataset_path),
            image_files=list(images or []),
            class_labels=list(class_labels or []),
            labels_from_dataset=bool(class_labels),
            in_memory_annotations=ann_map,
            export_yolo=flags["export_yolo_bbox"] or flags["export_yolo_seg"],
            export_yolo_bbox=flags["export_yolo_bbox"],
            export_yolo_seg=flags["export_yolo_seg"],
            export_coco=flags["export_coco"],
            export_voc=flags["export_voc_bbox"] or flags["export_voc_seg"],
            export_voc_bbox=flags["export_voc_bbox"],
            export_voc_seg=flags["export_voc_seg"],
            export_mask_binary=False,
            export_mask_multiclass=False,
            export_mask_instance=False,
            export_mask_instance_rgb=False,
            export_severity_annotations=False,
            export_metadata_json=False,
            export_block_on_unresolved_review=False,
            min_area=min_area,
            simplify_factor=simplify_factor,
            on_image_progress=on_progress,
        )
    ok = bool(results) and all(bool(r[1]) for r in results)
    return (len(ann_map), ok)


def _apply_label_renames_to_session_annotations(session, aliases: Dict[str, str]) -> int:
    app_state = getattr(session, "app_state", None)
    if app_state is None or not getattr(app_state, "annotations", None):
        return 0
    changed = 0
    for ann in list((app_state.annotations or {}).values()):
        if ann is None:
            continue
        box_labels = list(getattr(ann, "labels", []) or [])
        poly_labels = list(getattr(ann, "polygon_labels", []) or [])
        next_box = [_resolve_label_alias(v, aliases) for v in box_labels]
        next_poly = [_resolve_label_alias(v, aliases) for v in poly_labels]
        if next_box != box_labels:
            ann.labels = next_box
            changed += 1
        if next_poly != poly_labels:
            ann.polygon_labels = next_poly
            changed += 1
    return changed


def _label_aliases_path(dataset_path: Path) -> Path:
    return dataset_path / ".crack_to_label_index.json"


def _load_persisted_label_aliases(dataset_path: Path) -> Dict[str, str]:
    path = _label_aliases_path(dataset_path)
    payload: Dict[str, Any] = {}
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                payload = loaded
        except Exception:
            payload = {}

    raw_aliases: Any = payload.get("label_aliases")
    if not isinstance(raw_aliases, dict):
        return {}

    aliases: Dict[str, str] = {}
    for raw_k, raw_v in raw_aliases.items():
        src = str(raw_k or "").strip()
        dst = str(raw_v or "").strip()
        if not src or not dst or src == dst:
            continue
        aliases[src] = dst
    return aliases


def _persist_label_aliases(dataset_path: Path, aliases: Dict[str, str]) -> None:
    path = _label_aliases_path(dataset_path)
    try:
        payload: Dict[str, Any] = {}
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    payload = loaded
            except Exception:
                payload = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        payload["label_aliases"] = dict(aliases or {})
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning("Could not persist label aliases to '%s': %s", path, exc)


def _apply_aliases_to_label_list(
    labels: List[str],
    aliases: Dict[str, str],
) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in list(labels or []):
        mapped = _resolve_label_alias(str(raw or "").strip(), aliases or {})
        if not mapped or mapped in seen:
            continue
        seen.add(mapped)
        out.append(mapped)
    # Keep alias targets discoverable even when not present in source label list.
    for raw in list((aliases or {}).values()):
        mapped = _resolve_label_alias(str(raw or "").strip(), aliases or {})
        if not mapped or mapped in seen:
            continue
        seen.add(mapped)
        out.append(mapped)
    return out


def _latest_cached_validation_stats(dataset_path: Path) -> Optional[DatasetStats]:
    """Return the latest successful async-validate stats for this path, if any."""
    session = get_session()
    target = str(dataset_path)
    with session._lock:
        jobs = list((session.dataset_jobs or {}).values())

    for job in reversed(jobs):
        if str(job.get("dataset_path") or "") != target:
            continue
        if not bool(job.get("done", False)):
            continue
        if job.get("error"):
            continue
        raw = job.get("stats")
        if not isinstance(raw, dict):
            continue
        try:
            return DatasetStats.model_validate(raw)
        except Exception:
            continue
    return None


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
    """Derive headline counts without double-counting across multiple formats."""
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


_ANNOTATION_KEYS = frozenset(
    ("YOLO_BBOX", "YOLO_SEG", "VOC", "VOC_SEG", "COCO", "COCO_SEG", "IMAGE_MASK")
)


def _has_canonical_app_annotations(dataset_path: str, rel_path: str) -> bool:
    """Return whether Trainer's canonical App Output record contains annotations.

    Trainer readiness is metadata-driven, so the dataset sidebar must recognize
    the same saved App Output even when format-file discovery is unavailable or
    a generated artifact lives in a layout the legacy inventory does not see.
    Actual format details continue to come from discovered files.
    """
    try:
        from core.trainer.readiness import load_content_record

        record = load_content_record(Path(dataset_path), rel_path)
        return bool(record and int(record.get("annotation_count", 0) or 0) > 0)
    except Exception:
        logger.debug(
            "Could not inspect canonical App Output metadata for '%s'.",
            rel_path,
            exc_info=True,
        )
        return False


def _count_annotation_domains(dataset_path: str, images: List[str]) -> Tuple[int, int]:
    """
    Count source coverage and app-output progress as separate domains.

    A request-local directory inventory prevents thousands of repeated scans
    without introducing cross-request stale filesystem state.
    """
    source_annotated, app_annotated, _output_files, _has_output = (
        _collect_annotation_domain_inventory(dataset_path, images)
    )
    return source_annotated, app_annotated


def _collect_annotation_domain_inventory(
    dataset_path: str,
    images: List[str],
) -> Tuple[int, int, Dict[str, set[str]], bool]:
    """Collect source coverage and output-only files in one cached traversal."""
    output_paths: Dict[str, set[str]] = {
        key: set() for key in _ANNOTATION_KEYS
    }
    recognized_output_roots = {
        os.path.normcase(os.path.normpath(os.path.join(dataset_path, "output")))
    }
    if not images:
        has_output = any(os.path.isdir(path) for path in recognized_output_roots)
        return 0, 0, output_paths, has_output

    source_annotated = 0
    app_annotated = 0
    directory_cache: Dict[str, frozenset[str]] = {}
    for rel_path in images:
        for output_root in resolve_dataset_export_read_dirs(
            dataset_path, rel_path, "output", use_split_dirs=True
        ):
            recognized_output_roots.add(
                os.path.normcase(os.path.normpath(output_root))
            )
        try:
            source_files = find_source_annotation_files(
                rel_path,
                dataset_path,
                directory_cache=directory_cache,
            )
        except Exception:
            source_files = {}
        try:
            output_files = find_output_annotation_files(
                rel_path,
                dataset_path,
                directory_cache=directory_cache,
            )
        except Exception:
            output_files = {}

        if _ANNOTATION_KEYS.intersection(source_files):
            source_annotated += 1

        # Keep the sidebar/progress definition aligned with Trainer's App
        # Output source. Canonical saved metadata is the source of truth for
        # Trainer candidates; discovered export files remain a legacy/fallback
        # signal and provide the per-format breakdown below.
        has_discovered_output = bool(_ANNOTATION_KEYS.intersection(output_files))
        has_canonical_output = _has_canonical_app_annotations(dataset_path, rel_path)
        if has_discovered_output or has_canonical_output:
            app_annotated += 1
        for key, value in output_files.items():
            if key not in output_paths or not value:
                continue
            path = value[0] if isinstance(value, tuple) else value
            if path:
                output_paths[key].add(os.path.normcase(os.path.normpath(str(path))))

    has_output = app_annotated > 0 or any(
        os.path.isdir(path) for path in recognized_output_roots
    )
    return source_annotated, app_annotated, output_paths, has_output


def _summarize_app_output(
    *,
    total_images: int,
    processed_images: int,
    output_paths: Dict[str, set[str]],
) -> AppProgressStats:
    """Build output-only format statistics from files already discovered."""
    yolo_bbox_paths = set(output_paths.get("YOLO_BBOX", set()))
    yolo_seg_paths = set(output_paths.get("YOLO_SEG", set()))
    voc_paths = set(output_paths.get("VOC", set()))
    coco_paths = set(output_paths.get("COCO", set())) | set(
        output_paths.get("COCO_SEG", set())
    )
    mask_paths = set(output_paths.get("IMAGE_MASK", set())) | set(
        output_paths.get("VOC_SEG", set())
    )

    yolo_counts = {
        path: count_yolo_annotations(path)
        for path in yolo_bbox_paths | yolo_seg_paths
    }
    yolo_boxes = sum(yolo_counts[path][0] for path in yolo_bbox_paths)
    yolo_polygons = sum(yolo_counts[path][1] for path in yolo_seg_paths)

    voc_boxes = 0
    voc_polygons = 0
    voc_box_files = 0
    voc_polygon_files = 0
    for path in voc_paths:
        try:
            mtime_ns = os.stat(path).st_mtime_ns
        except OSError:
            mtime_ns = -1
        boxes, polygons = _cached_voc_annotation_counts(path, mtime_ns)
        voc_boxes += int(boxes)
        voc_polygons += int(polygons)
        voc_box_files += int(boxes > 0)
        voc_polygon_files += int(polygons > 0)

    coco_boxes = 0
    coco_polygons = 0
    coco_box_files = 0
    coco_polygon_files = 0
    for path in coco_paths:
        try:
            mtime_ns = os.stat(path).st_mtime_ns
        except OSError:
            mtime_ns = -1
        parsed = _cached_coco_annotation_stats(path, mtime_ns)
        boxes = int(parsed.get("total_boxes", 0) or 0)
        polygons = int(parsed.get("total_polygons", 0) or 0)
        coco_boxes += boxes
        coco_polygons += polygons
        coco_box_files += int(boxes > 0)
        coco_polygon_files += int(polygons > 0)

    formats_breakdown = {
        "YOLO_BBOX": {"count": len(yolo_bbox_paths), "boxes": yolo_boxes},
        "YOLO_SEG": {"count": len(yolo_seg_paths), "polygons": yolo_polygons},
        "VOC": {
            "count": len(voc_paths),
            "boxes": voc_boxes,
            "polygons": voc_polygons,
        },
        "COCO": {
            "count": len(coco_paths),
            "boxes": coco_boxes,
            "polygons": coco_polygons,
        },
        "IMAGE_MASK": {"count": len(mask_paths)},
    }
    formats = [
        name
        for name, values in formats_breakdown.items()
        if any(int(value or 0) > 0 for value in values.values())
    ]
    total = max(0, int(total_images))
    processed = min(max(0, int(processed_images)), total)
    remaining = max(0, total - processed)
    progress = round((processed / total) * 100.0, 1) if total else 0.0

    return AppProgressStats(
        processed_images=processed,
        remaining_images=remaining,
        progress_percent=progress,
        formats=formats,
        bbox_files=len(yolo_bbox_paths) + voc_box_files + coco_box_files,
        polygon_files=(
            len(yolo_seg_paths) + voc_polygon_files + coco_polygon_files
        ),
        mask_files=len(mask_paths),
        # Multiple export formats can represent the same editable instances.
        # Match the source-statistics contract by avoiding stacked totals while
        # retaining per-format counts in ``formats_breakdown``.
        total_boxes=max(yolo_boxes, voc_boxes, coco_boxes),
        total_polygons=max(yolo_polygons, voc_polygons, coco_polygons),
        formats_breakdown=formats_breakdown,
    )


@lru_cache(maxsize=8192)
def _cached_voc_annotation_counts(path: str, mtime_ns: int) -> Tuple[int, int]:
    """Cache parsed app-output VOC counts until the file version changes."""
    del mtime_ns
    from core.io.dataset_idx import _count_voc_annotations

    boxes, polygons = _count_voc_annotations(path)
    return int(boxes), int(polygons)


@lru_cache(maxsize=64)
def _cached_coco_annotation_stats(path: str, mtime_ns: int) -> Dict[str, int]:
    """Cache parsed app-output COCO totals until the file version changes."""
    del mtime_ns
    from core.io.dataset_idx import _parse_coco_stats

    return dict(_parse_coco_stats(path))


def _apply_precise_annotated_count(
    stats: Optional[DatasetStats],
    dataset_path: Path,
    images: List[str],
) -> Optional[DatasetStats]:
    if stats is None:
        return None
    try:
        source_count, app_count, output_paths, has_output = (
            _collect_annotation_domain_inventory(str(dataset_path), images)
        )
        total = int(stats.total_images or len(images))
        stats.annotated_images = min(int(source_count), total)
        stats.app_annotated_images = min(int(app_count), total)
        stats.has_app_output = bool(has_output)
        stats.app_progress = _summarize_app_output(
            total_images=total,
            processed_images=app_count,
            output_paths=output_paths,
        )
    except Exception:
        pass
    return stats


def _minimal_stats_from_images(dataset_path: Path, images: List[str]) -> DatasetStats:
    """Build lightweight stats without full validation scan."""
    total = int(len(images or []))
    source_annotated = 0
    app_annotated = 0
    output_paths: Dict[str, set[str]] = {key: set() for key in _ANNOTATION_KEYS}
    has_output = False
    try:
        source_annotated, app_annotated, output_paths, has_output = (
            _collect_annotation_domain_inventory(
                str(dataset_path), list(images or [])
            )
        )
    except Exception:
        logger.debug("Could not build minimal dataset annotation inventory", exc_info=True)
    return DatasetStats(
        total_images=total,
        annotated_images=min(source_annotated, total),
        app_annotated_images=min(app_annotated, total),
        has_app_output=has_output,
        app_progress=_summarize_app_output(
            total_images=total,
            processed_images=app_annotated,
            output_paths=output_paths,
        ),
        formats=[],
    )


def _require_core():
    if not _DATA_LOADER_OK or not _APP_STATE_OK or not _CONTROLLER_OK:
        raise HTTPException(
            status_code=500,
            detail="core modules are not importable – check your Python environment.",
        )


def _infer_split(rel_path: str) -> str:
    """Infer split name from relative image path."""
    dataset_prefix, below_images = image_path_context(rel_path)
    parts = (dataset_prefix or below_images).replace("\\", "/").split("/")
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
    source_labels: Optional[List[str]],
    assignment_labels: Optional[List[str]],
    label_aliases: Optional[Dict[str, str]],
    image_width: int,
    image_height: int,
    app_state: Optional[AppState],
) -> Tuple[List[List[float]], List[str], List[List[List[int]]], List[str]]:
    """Load one image annotation using the API's source/format priority rules."""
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
            box_labels = [_resolve_label_alias(v, label_aliases or {}) for v in box_labels]
            polygon_labels = [_resolve_label_alias(v, label_aliases or {}) for v in polygon_labels]

            return boxes, box_labels, polygons, polygon_labels

    boxes: List[List[float]] = []
    box_labels: List[str] = []
    polygons: List[List[List[int]]] = []
    polygon_labels: List[str] = []

    # 1. Try the app's output folder first so the latest user edits win.
    output_files = find_output_annotation_files(rel_path, str(dataset_path))
    # 2. Merge in root dataset annotation paths for any format the output folder
    #    does not cover; keep the output-folder entry when both exist.
    root_files = find_source_annotation_files(rel_path, str(dataset_path))
    ann_files: Dict[str, Tuple[str, str]] = dict(root_files)
    ann_files.update(output_files)

    if "YOLO_BBOX" in ann_files and image_width > 0 and image_height > 0:
        yolo_path, yolo_source = ann_files["YOLO_BBOX"]
        yolo_labels = _labels_for_annotation_source(
            yolo_source,
            source_labels=list(source_labels or []),
            assignment_labels=list(assignment_labels or []),
            fallback_labels=list(class_labels or []),
        )
        b, bl, _, _ = load_yolo_annotations(
            yolo_path,
            image_width,
            image_height,
            yolo_labels,
            labels_from_dataset=bool(yolo_labels),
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
        yolo_path, yolo_source = ann_files["YOLO_SEG"]
        yolo_labels = _labels_for_annotation_source(
            yolo_source,
            source_labels=list(source_labels or []),
            assignment_labels=list(assignment_labels or []),
            fallback_labels=list(class_labels or []),
        )
        _, _, p, pl = load_yolo_annotations(
            yolo_path,
            image_width,
            image_height,
            yolo_labels,
            labels_from_dataset=bool(yolo_labels),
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
    box_labels = [_resolve_label_alias(v, label_aliases or {}) for v in box_labels]
    polygon_labels = [_resolve_label_alias(v, label_aliases or {}) for v in polygon_labels]

    return boxes, box_labels, polygons, polygon_labels

# Heatmap uses coverage counting: every cell whose centre falls inside an
# annotation's normalised bbox (or polygon) is incremented once. This matches
# the convention used by mainstream annotation-analytics tools (Supervisely,
# Roboflow, FiftyOne) and keeps the per-cell counts dense enough to reveal
# spatial bias across a whole dataset. A tiny-annotation fallback increments
# just the centre cell so sub-cell annotations remain visible.

def _increment_heatmap(grid: Any, x: float, y: float) -> None:
    """Increment the single cell containing (x, y) in normalised [0, 1] space.

    Accepts either a plain list-of-lists or a numpy int array. Falls back to
    whichever interface the caller uses.
    """
    if _NUMPY_OK and isinstance(grid, np.ndarray):
        if grid.size == 0:
            return
        if not (0.0 <= x <= 1.0) or not (0.0 <= y <= 1.0):
            return
        h, w = grid.shape
        gx = min(w - 1, max(0, int(x * w)))
        gy = min(h - 1, max(0, int(y * h)))
        grid[gy, gx] += 1
        return

    if not grid or not grid[0]:
        return
    if not (0.0 <= x <= 1.0) or not (0.0 <= y <= 1.0):
        return

    h = len(grid)
    w = len(grid[0])
    gx = min(w - 1, max(0, int(x * w)))
    gy = min(h - 1, max(0, int(y * h)))
    grid[gy][gx] += 1


def _heatmap_box_bounds(
    w: int,
    h: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute the inclusive (gx0, gy0, gx1, gy1) cell range whose centres fall
    inside the normalised rectangle [x1, x2] × [y1, y2], or None if empty."""
    nx1 = max(0.0, min(1.0, min(x1, x2)))
    ny1 = max(0.0, min(1.0, min(y1, y2)))
    nx2 = max(0.0, min(1.0, max(x1, x2)))
    ny2 = max(0.0, min(1.0, max(y1, y2)))

    if nx2 <= nx1 or ny2 <= ny1:
        return None

    # Cell centre is at ((gx+0.5)/w, (gy+0.5)/h). A cell is "inside" iff
    # its centre is within the rectangle: gx ∈ [x1*w - 0.5, x2*w - 0.5].
    gx0 = int(math.ceil(nx1 * w - 0.5))
    gy0 = int(math.ceil(ny1 * h - 0.5))
    gx1 = int(math.floor(nx2 * w - 0.5))
    gy1 = int(math.floor(ny2 * h - 0.5))

    gx0 = max(0, gx0)
    gy0 = max(0, gy0)
    gx1 = min(w - 1, gx1)
    gy1 = min(h - 1, gy1)
    if gx1 < gx0 or gy1 < gy0:
        return None
    return gx0, gy0, gx1, gy1


def _increment_heatmap_box(
    grid: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> None:
    """Increment every cell whose centre lies inside a normalised [0, 1] rectangle.

    NumPy fast-path uses a single vectorised slice increment
    (``grid[gy0:gy1+1, gx0:gx1+1] += 1``), which is 20–50× faster than the
    pure-Python nested loop on larger grids or larger bboxes. Falls back to a
    list-of-lists path when numpy is unavailable.
    """
    if _NUMPY_OK and isinstance(grid, np.ndarray):
        if grid.size == 0:
            return
        h, w = grid.shape
        bounds = _heatmap_box_bounds(w, h, x1, y1, x2, y2)
        if bounds is None:
            # Sub-cell annotation: count it once at its centre so it stays visible.
            nx1 = max(0.0, min(1.0, min(x1, x2)))
            ny1 = max(0.0, min(1.0, min(y1, y2)))
            nx2 = max(0.0, min(1.0, max(x1, x2)))
            ny2 = max(0.0, min(1.0, max(y1, y2)))
            if nx2 > nx1 and ny2 > ny1:
                _increment_heatmap(grid, (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5)
            return
        gx0, gy0, gx1, gy1 = bounds
        grid[gy0 : gy1 + 1, gx0 : gx1 + 1] += 1
        return

    if not grid or not grid[0]:
        return

    h = len(grid)
    w = len(grid[0])
    bounds = _heatmap_box_bounds(w, h, x1, y1, x2, y2)
    if bounds is None:
        nx1 = max(0.0, min(1.0, min(x1, x2)))
        ny1 = max(0.0, min(1.0, min(y1, y2)))
        nx2 = max(0.0, min(1.0, max(x1, x2)))
        ny2 = max(0.0, min(1.0, max(y1, y2)))
        if nx2 > nx1 and ny2 > ny1:
            _increment_heatmap(grid, (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5)
        return
    gx0, gy0, gx1, gy1 = bounds
    for gy in range(gy0, gy1 + 1):
        row = grid[gy]
        for gx in range(gx0, gx1 + 1):
            row[gx] += 1


def _point_in_polygon(
    x: float, y: float, polygon: List[Tuple[float, float]]
) -> bool:
    """Ray-casting point-in-polygon test in normalised coordinates (fallback)."""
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
    grid: Any,
    polygon: List[Tuple[float, float]],
) -> None:
    """Increment every cell whose centre falls inside a normalised polygon.

    Fast path (numpy + Pillow): rasterise the polygon directly into a
    ``(H, W)`` boolean mask via ``PIL.ImageDraw.polygon``, then do a single
    vectorised ``grid[mask] += 1``. This is typically an order of magnitude
    faster than per-cell ray casting on realistic grids (50x50 … 100x100).
    """
    if len(polygon) < 3:
        return

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]

    min_x = max(0.0, min(1.0, min(xs)))
    min_y = max(0.0, min(1.0, min(ys)))
    max_x = max(0.0, min(1.0, max(xs)))
    max_y = max(0.0, min(1.0, max(ys)))

    if max_x <= min_x or max_y <= min_y:
        return

    if _NUMPY_OK and _PIL_OK and isinstance(grid, np.ndarray):
        if grid.size == 0:
            return
        h, w = grid.shape
        # Render polygon into a W×H L-mode image. PIL.ImageDraw.polygon fills
        # interior pixels using its own scanline algorithm (O(bbox area)),
        # which is dramatically faster than pure-Python per-cell tests.
        mask_img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask_img)
        # Offset by 0.5 so cell centres align with integer pixel centres in
        # the rasterised mask — matches the "cell centre inside polygon"
        # semantics of the reference Python implementation.
        pts = [
            (
                float(p[0]) * w - 0.5,
                float(p[1]) * h - 0.5,
            )
            for p in polygon
        ]
        draw.polygon(pts, fill=1)
        mask = np.asarray(mask_img, dtype=bool)
        if mask.any():
            grid[mask] += 1
        else:
            # Sub-cell polygon: centroid fallback keeps it visible.
            _increment_heatmap(grid, sum(xs) / len(xs), sum(ys) / len(ys))
        return

    # Pure-Python fallback (no numpy/PIL available).
    if not grid or not grid[0]:
        return
    h = len(grid)
    w = len(grid[0])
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
    if not hit:
        _increment_heatmap(grid, sum(xs) / len(xs), sum(ys) / len(ys))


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


def _percentile_float(values: List[float], p: float) -> float:
    """Linear percentile interpolation for a list of floats."""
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


def _upgma_cluster(
    labels: List[str],
    distances: List[List[float]],
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """
    Minimal UPGMA (average-linkage) hierarchical clustering.

    Returns (leaf_order, merges) where:
      - leaf_order is a permutation of range(len(labels)) giving a tree-consistent
        reading order (so adjacent rows in the matrix are close in similarity).
      - merges is a list of {left, right, distance, size} nodes. Node ids
        < len(labels) are leaves; ids >= len(labels) refer to earlier merges.

    Small NxN only (N <= ~20 classes expected). O(N^3) naive but fine at that scale.
    """
    n = len(labels)
    if n == 0:
        return [], []
    if n == 1:
        return [0], []

    active = list(range(n))  # node ids (leaf or internal)
    order: Dict[int, List[int]] = {i: [i] for i in range(n)}
    sizes: Dict[int, int] = {i: 1 for i in range(n)}
    dmat: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dmat[(i, j)] = float(distances[i][j])

    merges: List[Dict[str, Any]] = []
    next_id = n
    while len(active) > 1:
        best_pair: Optional[Tuple[int, int]] = None
        best_dist = float("inf")
        for idx_a in range(len(active)):
            for idx_b in range(idx_a + 1, len(active)):
                a, b = active[idx_a], active[idx_b]
                key = (a, b) if a < b else (b, a)
                d = dmat.get(key, float("inf"))
                if d < best_dist:
                    best_dist = d
                    best_pair = (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        merged_id = next_id
        next_id += 1

        merges.append(
            {
                "left": int(a),
                "right": int(b),
                "distance": float(best_dist) if math.isfinite(best_dist) else 1.0,
                "size": int(sizes[a] + sizes[b]),
            }
        )

        order[merged_id] = order[a] + order[b]
        sizes[merged_id] = sizes[a] + sizes[b]

        for other in active:
            if other == a or other == b:
                continue
            key_a = (a, other) if a < other else (other, a)
            key_b = (b, other) if b < other else (other, b)
            d_a = dmat.get(key_a, float("inf"))
            d_b = dmat.get(key_b, float("inf"))
            merged_d = (d_a * sizes[a] + d_b * sizes[b]) / float(sizes[a] + sizes[b])
            new_key = (merged_id, other) if merged_id < other else (other, merged_id)
            dmat[new_key] = merged_d

        active.remove(a)
        active.remove(b)
        active.append(merged_id)

    root = active[0]
    return order[root], merges


def _stratified_reservoir(
    items: List[Any],
    cap: int,
) -> List[Any]:
    """Stride-sample `items` down to at most `cap` entries preserving order."""
    n = len(items)
    if n <= cap or cap <= 0:
        return list(items)
    step = n / float(cap)
    out: List[Any] = []
    pos = 0.0
    while int(pos) < n and len(out) < cap:
        out.append(items[int(pos)])
        pos += step
    return out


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
    session = get_session()
    persisted_aliases = _load_persisted_label_aliases(dataset_path)

    labels_provided = body.labels is not None
    requested_labels = _normalize_labels(list(body.labels or []))

    # Fast path: if this dataset is already loaded in the current backend
    # session, return the existing state without rescanning disk.
    if session.is_loaded() and session.dataset_path == dataset_path:
        if bool(getattr(body, "reset_annotations", False)) and session.app_state is not None:
            try:
                session.app_state.annotations.clear()
            except Exception:
                session.app_state.annotations = {}
            session.invalidate_class_counts()

        next_labels = list(session.labels or [])
        source_labels_fast = list(getattr(session, "source_labels", []) or [])

        if labels_provided:
            if requested_labels:
                next_labels = list(requested_labels)
            else:
                # Explicit empty labels from Setup means: use dataset labels
                # (fresh start), with defaults only when dataset has no labels.
                try:
                    source_labels_fast = list(extract_dataset_labels(str(dataset_path)) or [])
                except Exception:
                    source_labels_fast = list(getattr(session, "source_labels", []) or [])
                normalized_source = _normalize_labels(source_labels_fast)
                next_labels = normalized_source if normalized_source else list(DEFAULT_LABELS)

            active_aliases = getattr(session, "label_aliases", {}) or persisted_aliases
            next_labels = _apply_aliases_to_label_list(
                next_labels,
                active_aliases,
            )
            active_aliases = _sanitize_aliases_for_active_labels(
                active_aliases,
                next_labels,
            )
            source_labels_fast = _apply_aliases_to_label_list(
                _normalize_labels(list(source_labels_fast or [])),
                active_aliases,
            )
            with dataset_export_lock(str(dataset_path)):
                session.labels = list(next_labels)
                session.source_labels = list(source_labels_fast or [])
                session.label_aliases = dict(active_aliases)
                if session.app_state is not None:
                    session.app_state.class_labels = list(next_labels)
                advance_dataset_export_generation(str(dataset_path))
                session.invalidate_class_counts()
        stats_cached = _latest_cached_validation_stats(dataset_path)
        if stats_cached is None:
            stats_cached = _minimal_stats_from_images(dataset_path, list(session.images or []))
        else:
            # Validation-job stats are a snapshot. Recompute the live annotation
            # domains so reloading the same dataset cannot regress App Output
            # counts after annotations were saved or synced.
            stats_cached = _apply_precise_annotated_count(
                stats_cached,
                dataset_path,
                list(session.images or []),
            )
        return DatasetLoadResponse(
            success=True,
            message=f"Loaded {len(session.images)} image(s) from '{dataset_path.name}'.",
            images=_build_image_list(session.images),
            labels=list(session.labels or next_labels or DEFAULT_LABELS),
            source_labels=list(getattr(session, "source_labels", []) or source_labels_fast),
            stats=stats_cached,
        )

    index = None
    if not body.skip_validation:
        # ---- validate -------------------------------------------------------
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
    else:
        if not dataset_path.exists():
            raise HTTPException(status_code=400, detail="Dataset path does not exist.")
        if not dataset_path.is_dir():
            raise HTTPException(status_code=400, detail="Dataset path is not a directory.")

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
        source_labels: List[str] = extract_dataset_labels(str(dataset_path))
    except Exception as exc:
        logger.warning("extract_dataset_labels raised: %s – using defaults", exc)
        source_labels = []

    labels: List[str] = list(requested_labels)
    if not labels:
        labels = _normalize_labels(list(source_labels or []))
    if not labels:
        labels = list(DEFAULT_LABELS)
    labels = _apply_aliases_to_label_list(labels, persisted_aliases)
    persisted_aliases = _sanitize_aliases_for_active_labels(persisted_aliases, labels)
    source_labels = _apply_aliases_to_label_list(
        _normalize_labels(list(source_labels or [])),
        persisted_aliases,
    )

    # ---- dataset stats (best-effort) ----------------------------------------
    stats: Optional[DatasetStats] = None
    if body.skip_validation:
        stats = _latest_cached_validation_stats(dataset_path)
        if stats is None:
            stats = _minimal_stats_from_images(dataset_path, images)
        else:
            stats = _apply_precise_annotated_count(stats, dataset_path, images)
    else:
        # Prefer index-derived stats (single scan, includes masks reliably).
        stats = _build_dataset_stats_from_index(index)
        if stats is None:
            try:
                info = get_dataset_info(str(dataset_path))
                stats = _build_dataset_stats(info)
            except Exception as exc:
                logger.warning("get_dataset_info raised: %s", exc)
        stats = _apply_precise_annotated_count(stats, dataset_path, images)

    # ---- initialise session state -------------------------------------------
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
        session.labels = list(labels)
        session.source_labels = list(source_labels or [])
        session.label_aliases = dict(persisted_aliases)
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
        source_labels=list(source_labels or []),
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
        stats = _apply_precise_annotated_count(stats, dataset_path, list(getattr(index, "images", []) or []))

    return DatasetValidateResponse(valid=is_valid, message=message, stats=stats)


# ---------------------------------------------------------------------------
# Background label-rename autosave jobs
# ---------------------------------------------------------------------------


def _run_label_rename_autosave_job(
    job_id: str,
    dataset_path: str,
    images: List[str],
    class_labels: List[str],
    source_labels: List[str],
    assignment_labels: List[str],
    aliases: Dict[str, str],
    min_area: int,
    simplify_factor: float,
    generation: int,
) -> None:
    session = get_session()

    def _update(**kwargs) -> bool:
        # The route creates the job entry before starting this worker.  If a
        # dataset reset removes it, do not let stale work recreate the entry.
        return session.update_dataset_job(job_id, **kwargs)

    if not _update(
        progress=0.01,
        message="Preparing label-rename autosave…",
        done=False,
        error=None,
        stats=None,
        job_type="label_rename_autosave",
    ):
        logger.info("Label-rename export job was removed before execution.")
        return

    try:
        def _progress(done_count: int, total_count: int) -> None:
            total = max(1, int(total_count))
            done = max(0, min(total, int(done_count)))
            pct = 0.05 + 0.90 * (float(done) / float(total))
            _update(
                progress=pct,
                message=f"Rewriting annotations ({done}/{total})…",
            )

        superseded = [False]
        rewritten, ok = _autosave_label_rename_outputs(
            dataset_path=Path(dataset_path),
            images=list(images or []),
            class_labels=list(class_labels or []),
            source_labels=list(source_labels or []),
            assignment_labels=list(assignment_labels or []),
            aliases=dict(aliases or {}),
            min_area=int(min_area),
            simplify_factor=float(simplify_factor),
            on_progress=_progress,
            generation=int(generation),
            on_superseded=lambda: superseded.__setitem__(0, True),
        )
        if superseded[0]:
            _update(
                progress=1.0,
                message="Label rename autosave superseded by a newer label generation.",
                done=True,
                error=None,
                stats=None,
            )
        elif ok:
            _update(
                progress=1.0,
                message=f"Label rename autosave completed for {rewritten} image(s).",
                done=True,
                error=None,
                stats=None,
            )
        else:
            _update(
                progress=1.0,
                message="Label rename autosave finished with export errors.",
                done=True,
                error="export_failed",
                stats=None,
            )
    except Exception as exc:
        _update(
            progress=1.0,
            message=str(exc),
            done=True,
            error=str(exc),
            stats=None,
        )
    finally:
        # Disk changed; invalidate caches for counts/review/analytics.
        session.invalidate_class_counts()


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
        _update(
            progress=0.92,
            message="Counting source annotations and app output…",
        )
        stats = _apply_precise_annotated_count(
            stats,
            Path(dataset_path),
            list(getattr(index, "images", []) or []),
        )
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
    session.create_dataset_job(
        job_id,
        progress=0.0,
        message="Queued…",
        done=False,
        error=None,
        stats=None,
        dataset_path=dataset_path,
    )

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
    job = session.get_dataset_job(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "JOB_NOT_FOUND",
                "message": "The dataset validation job is no longer available.",
            },
        )
    return DatasetValidateJobStatus(
        progress=float(job.get("progress", 0.0)),
        message=str(job.get("message", "")),
        done=bool(job.get("done", False)),
        error=job.get("error"),
        stats=job.get("stats"),
    )


@router.get("/label-rename-status/{job_id}", response_model=DatasetValidateJobStatus)
def label_rename_status(job_id: str) -> DatasetValidateJobStatus:
    """Poll background label-rename autosave progress."""
    session = get_session()
    job = session.get_dataset_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    if str(job.get("job_type", "")) != "label_rename_autosave":
        raise HTTPException(status_code=400, detail="job_id is not a label-rename autosave job.")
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
            job = session.get_dataset_job(job_id)
            if not job:
                await websocket.send_json(
                    {
                        "progress": 1.0,
                        "message": "The dataset validation job is no longer available.",
                        "done": True,
                        "error": "JOB_NOT_FOUND",
                    }
                )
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
    images = list(session.images or [])
    if stats is None:
        stats = _minimal_stats_from_images(dataset_path, images)
    else:
        stats = _apply_precise_annotated_count(stats, dataset_path, images)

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
    include_boxes: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Build dataset-level analytics payload for the Analytics web page.

    Notes:
    - Source priority: in-memory edits > app output folder > root dataset.
    - Results are cached per (grid_size, max_points, class_name) and
      invalidated automatically whenever any annotation is saved, deleted or
      batch-rewritten (see ``SessionState.invalidate_class_counts``).
    - Class-based aggregates use one canonical label stream per image
      (polygons preferred, boxes fallback) to avoid double-counting when both
      geometries are exported for the same object.
    - Pass ``force=true`` to bypass the cache (wired to the Regenerate button).
    - class_name filters the heat map to one class label (all other analytics stay dataset-level).
    - include_boxes adds sampled bbox overlays for the heat map (off by default
      for faster generation on large datasets).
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

    cache_key = (grid_size, max_points, heatmap_class, bool(include_boxes))
    if not force:
        cached = session.get_analytics_cache(cache_key)
        if cached is not None:
            return cached

    dataset_path = Path(str(session.dataset_path))
    configured_labels: List[str] = []
    configured_set = set()
    for raw in session.labels or []:
        label = str(raw or "").strip()
        if not label or label in configured_set:
            continue
        configured_set.add(label)
        configured_labels.append(label)
    source_label_map = _source_label_map(session)
    assignment_label_map = _assignment_label_map(session)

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
    # Numpy-backed when available: lets us use vectorised slice increments
    # and PIL polygon rasterisation for ~10–50× faster coverage counting.
    heat_grid: Any
    if _NUMPY_OK:
        heat_grid = np.zeros((grid_size, grid_size), dtype=np.int32)
    else:
        heat_grid = [[0 for _ in range(grid_size)] for _ in range(grid_size)]
    heat_boxes: List[Dict[str, Any]] = []
    heat_boxes_total = 0
    size_bin_counter: Counter[str] = Counter()
    aspect_bin_counter: Counter[str] = Counter()

    # Per-class enrichment accumulators (Section 2 feed).
    #  class_area_pct_positive_images: per-image class footprint (% of image),
    #    sampled only on images where the class is present.
    #  class_height_px_instances / class_height_pct_instances: same for height.
    #  class_image_counts: number of images containing at least one instance of the
    #    class (== classes[].total counted once per image).
    #  class_instances_per_image: per-image instance counts (full PMF needed for
    #    CDF and object-distribution ridgeline).
    #  cooccurrence_counts[a][b]: number of images containing both classes a and b
    #    (with a==b giving the raw image count for that class; symmetric).
    class_area_pct_positive_images: Dict[str, List[float]] = {}
    class_height_px_instances: Dict[str, List[int]] = {}
    class_height_pct_instances: Dict[str, List[float]] = {}
    class_image_counts: Dict[str, int] = {}
    class_instances_per_image: Dict[str, List[int]] = {}
    cooccurrence_counts: Dict[str, Dict[str, int]] = {}
    # Per-positive-image class samples used by the size-ellipse overlay.
    size_instance_samples: List[Dict[str, Any]] = []  # (class, area_pct, height_pct)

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
                class_labels=source_label_map or assignment_label_map,
                source_labels=source_label_map,
                assignment_labels=assignment_label_map,
                label_aliases=getattr(session, "label_aliases", {}) or {},
                image_width=width,
                image_height=height,
                # Read strictly from disk: app output folder first (latest
                # persisted edits), then root dataset annotations. Do NOT
                # consult app_state.annotations — it caches every image the
                # user has viewed this session, including empty/partial in-
                # memory entries that would incorrectly override the real
                # on-disk counts.
                app_state=None,
            )
            annotation_load_failed = False
        except Exception as exc:
            logger.warning("analytics annotation load failed for '%s': %s", rel_path, exc)
            boxes, box_labels, polygons, polygon_labels = [], [], [], []
            annotation_load_failed = True

        has_poly_labels = any(str(v or "").strip() for v in (polygon_labels or []))
        has_box_labels = any(str(v or "").strip() for v in (box_labels or []))
        if has_poly_labels:
            preferred_labels = list(polygon_labels or [])
            obj_count = len(polygons)
        elif has_box_labels:
            preferred_labels = list(box_labels or [])
            obj_count = len(boxes)
        else:
            preferred_labels = list(polygon_labels or []) if len(polygons) > 0 else list(box_labels or [])
            obj_count = len(polygons) if len(polygons) > 0 else len(boxes)
        # Canonical geometry stream per image (used by heatmap + size metrics):
        # polygons when they carry labels (or as empty-label fallback), boxes otherwise.
        use_polygon_geometry = has_poly_labels or (not has_box_labels and len(polygons) > 0)
        use_box_geometry = not use_polygon_geometry
        total_annotations += obj_count
        total_boxes_seen += len(boxes)
        total_polygons_seen += len(polygons)
        object_counts_by_image.append(obj_count)
        if annotation_load_failed:
            missing_annotation_images += 1
        elif obj_count == 0:
            null_examples += 1

        # Keep class metrics aligned with class-counts endpoint and avoid
        # double-counting when both bbox and polygon exports represent the same
        # objects.
        label_counter: Counter[str] = Counter()
        for raw_label in preferred_labels:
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

        # Per-image class enrichment: image count, pairwise co-occurrence,
        # per-class instance-count PMF (only non-zero buckets; zero bucket is
        # reconstructed after the loop from total_images).
        classes_in_image = [cls for cls, k in label_counter.items() if k > 0]
        for cls_a in classes_in_image:
            class_image_counts[cls_a] = class_image_counts.get(cls_a, 0) + 1
            row = cooccurrence_counts.setdefault(cls_a, {})
            for cls_b in classes_in_image:
                row[cls_b] = row.get(cls_b, 0) + 1
        for cls, k in label_counter.items():
            if k > 0:
                class_instances_per_image.setdefault(cls, []).append(int(k))

        if width > 0 and height > 0:
            image_area = max(1.0, float(width * height))
            width_f = float(width)
            height_f = float(height)
            # Per-image accumulators so class-area stats use "positive-image area".
            per_image_class_area_pct: Dict[str, float] = {}
            per_image_class_height_pct: Dict[str, List[float]] = {}

            if use_box_geometry:
                for idx, box in enumerate(boxes):
                    if len(box) < 4:
                        continue
                    x1_raw, y1_raw, x2_raw, y2_raw = [float(v) for v in box[:4]]
                    bw_raw = max(0.0, x2_raw - x1_raw)
                    bh_raw = max(0.0, y2_raw - y1_raw)
                    if (bw_raw * bh_raw) / image_area < 0.0008:
                        tiny_boxes += 1

                    box_label_full = str(
                        box_labels[idx] if idx < len(box_labels) else ""
                    ).strip()
                    if box_label_full:
                        area_pct_val = (bw_raw * bh_raw) / image_area * 100.0
                        height_pct_val = (bh_raw / height_f) * 100.0
                        per_image_class_area_pct[box_label_full] = (
                            per_image_class_area_pct.get(box_label_full, 0.0)
                            + float(area_pct_val)
                        )
                        per_image_class_height_pct.setdefault(box_label_full, []).append(
                            float(height_pct_val)
                        )
                        class_height_pct_instances.setdefault(box_label_full, []).append(
                            float(height_pct_val)
                        )
                        class_height_px_instances.setdefault(box_label_full, []).append(
                            int(round(bh_raw))
                        )

                    if heatmap_class:
                        if box_label_full != heatmap_class:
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

                    # Coverage counting: every cell the bbox overlaps gets +1.
                    _increment_heatmap_box(
                        heat_grid,
                        bx1 / width_f,
                        by1 / height_f,
                        bx2 / width_f,
                        by2 / height_f,
                    )

                    heat_boxes_total += 1
                    if include_boxes:
                        heat_boxes.append(
                            {
                                "image_id": image_id,
                                "split": split,
                                "label": box_label_full,
                                "x": bx1 / width_f,
                                "y": by1 / height_f,
                                "w": bw / width_f,
                                "h": bh / height_f,
                            }
                        )

            if use_polygon_geometry:
                for idx, poly in enumerate(polygons):
                    if len(poly) < 3:
                        continue

                    poly_label = str(
                        polygon_labels[idx] if idx < len(polygon_labels) else ""
                    ).strip()

                    norm_poly: List[Tuple[float, float]] = []
                    for pt in poly:
                        if len(pt) >= 2:
                            px = float(pt[0])
                            py = float(pt[1])
                            nx = max(0.0, min(1.0, px / width_f))
                            ny = max(0.0, min(1.0, py / height_f))
                            norm_poly.append((nx, ny))

                    if len(norm_poly) < 3:
                        continue

                    xs = [p[0] for p in norm_poly]
                    ys = [p[1] for p in norm_poly]
                    min_x = min(xs)
                    max_x = max(xs)
                    min_y = min(ys)
                    max_y = max(ys)
                    span_x = max_x - min_x
                    span_y = max_y - min_y

                    # Per-class instance sizes are derived from the polygon's bbox
                    # span (same convention used for boxes, so the two are
                    # comparable in the size-signature plots).
                    if poly_label:
                        area_pct_val = float(span_x * span_y * 100.0)
                        height_pct_val = float(span_y * 100.0)
                        per_image_class_area_pct[poly_label] = (
                            per_image_class_area_pct.get(poly_label, 0.0)
                            + area_pct_val
                        )
                        per_image_class_height_pct.setdefault(poly_label, []).append(
                            height_pct_val
                        )
                        class_height_pct_instances.setdefault(poly_label, []).append(
                            height_pct_val
                        )
                        class_height_px_instances.setdefault(poly_label, []).append(
                            int(round(span_y * height_f))
                        )

                    if heatmap_class and poly_label != heatmap_class:
                        continue

                    # Coverage counting: every cell the polygon covers gets +1.
                    _increment_heatmap_polygon(heat_grid, norm_poly)

                    heat_boxes_total += 1
                    if include_boxes:
                        heat_boxes.append(
                            {
                                "image_id": image_id,
                                "split": split,
                                "label": poly_label,
                                "x": min_x,
                                "y": min_y,
                                "w": max(0.0, span_x),
                                "h": max(0.0, span_y),
                            }
                        )

            for cls, area_pct_sum in per_image_class_area_pct.items():
                if area_pct_sum <= 0.0:
                    continue
                class_area_pct_positive_images.setdefault(cls, []).append(
                    float(area_pct_sum)
                )
                height_vals = per_image_class_height_pct.get(cls, [])
                if height_vals:
                    size_instance_samples.append(
                        {
                            "label": cls,
                            "area_pct": float(area_pct_sum),
                            "height_pct": float(sum(height_vals) / len(height_vals)),
                        }
                    )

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

    # ------------------------------------------------------------------
    # Section: Class Balance (bubble quadrant)
    # ------------------------------------------------------------------
    observed_labels = [lbl for lbl in ordered_labels if class_totals.get(lbl, 0) > 0]
    total_images_for_balance = max(0, len(session.images or []))

    class_balance_items: List[Dict[str, Any]] = []
    for lbl in observed_labels:
        objects = int(class_totals.get(lbl, 0))
        images_with = int(class_image_counts.get(lbl, 0))
        area_vals = class_area_pct_positive_images.get(lbl) or []
        area_pct_avg = float(sum(area_vals) / len(area_vals)) if area_vals else 0.0
        count_per_image_avg = (
            float(objects) / float(images_with) if images_with > 0 else 0.0
        )
        image_ratio = (
            float(images_with) / float(total_images_for_balance)
            if total_images_for_balance > 0
            else 0.0
        )
        class_balance_items.append(
            {
                "label": lbl,
                "images_with_class": images_with,
                "image_ratio": image_ratio,
                "objects": objects,
                "count_per_image_avg": count_per_image_avg,
                "area_pct_avg": area_pct_avg,
            }
        )
    class_balance_items.sort(
        key=lambda it: (-int(it["images_with_class"]), str(it["label"]).lower())
    )

    # ------------------------------------------------------------------
    # Section: Class Co-occurrence (lift matrix + dendrogram ordering)
    # ------------------------------------------------------------------
    cooc_labels = [
        lbl for lbl in observed_labels if class_image_counts.get(lbl, 0) > 0
    ]
    n_cooc = len(cooc_labels)
    cooc_matrix: List[List[int]] = [[0] * n_cooc for _ in range(n_cooc)]
    lift_matrix: List[List[float]] = [[0.0] * n_cooc for _ in range(n_cooc)]
    jaccard_matrix: List[List[float]] = [[0.0] * n_cooc for _ in range(n_cooc)]
    total_images_for_cooc = float(max(1, total_images_for_balance))

    for i, a in enumerate(cooc_labels):
        row_a = cooccurrence_counts.get(a, {})
        images_a = int(class_image_counts.get(a, 0))
        for j, b in enumerate(cooc_labels):
            images_b = int(class_image_counts.get(b, 0))
            together = int(row_a.get(b, 0))
            cooc_matrix[i][j] = together
            if i == j:
                jaccard_matrix[i][j] = 1.0
                lift_matrix[i][j] = 1.0
                continue
            union = images_a + images_b - together
            jaccard_matrix[i][j] = (
                float(together) / float(union) if union > 0 else 0.0
            )
            expected = (
                float(images_a) / total_images_for_cooc
                * float(images_b) / total_images_for_cooc
            )
            observed = float(together) / total_images_for_cooc
            lift_matrix[i][j] = (
                float(observed / expected) if expected > 0 else 0.0
            )

    distance_matrix = [
        [1.0 - jaccard_matrix[i][j] for j in range(n_cooc)] for i in range(n_cooc)
    ]
    dendro_leaves, dendro_merges = _upgma_cluster(cooc_labels, distance_matrix)

    top_pairs: List[Dict[str, Any]] = []
    avoid_pairs: List[Dict[str, Any]] = []
    if n_cooc >= 2:
        pair_records: List[Dict[str, Any]] = []
        for i in range(n_cooc):
            for j in range(i + 1, n_cooc):
                pair_records.append(
                    {
                        "a": cooc_labels[i],
                        "b": cooc_labels[j],
                        "count": int(cooc_matrix[i][j]),
                        "lift": float(lift_matrix[i][j]),
                        "jaccard": float(jaccard_matrix[i][j]),
                    }
                )
        top_pairs = sorted(
            pair_records, key=lambda r: (-r["lift"], -r["count"])
        )[:5]
        avoid_candidates = [r for r in pair_records if r["count"] > 0]
        avoid_pairs = sorted(
            avoid_candidates, key=lambda r: (r["lift"], -r["count"])
        )[:5]

    # ------------------------------------------------------------------
    # Section: Object Distribution (per-class PMFs + CDFs)
    # ------------------------------------------------------------------
    object_distribution_classes: List[Dict[str, Any]] = []
    for lbl in observed_labels:
        per_image = list(class_instances_per_image.get(lbl, []) or [])
        images_with = len(per_image)
        zeros = max(0, total_images_for_balance - images_with)
        max_k_val = int(max(per_image) if per_image else 0)
        histogram = [0] * (max_k_val + 1)
        histogram[0] = zeros
        for k in per_image:
            idx = max(0, min(max_k_val, int(k)))
            histogram[idx] += 1
        all_counts = [0] * zeros + per_image
        median_val = _percentile_float([float(v) for v in all_counts], 0.5)
        p90_val = _percentile_float([float(v) for v in all_counts], 0.9)
        object_distribution_classes.append(
            {
                "label": lbl,
                "histogram": histogram,
                "max_k": max_k_val,
                "median": float(median_val),
                "p90": float(p90_val),
                "images_with_class": images_with,
                "images_without_class": zeros,
            }
        )
    object_distribution_classes.sort(
        key=lambda it: (-int(sum(it["histogram"][1:])), str(it["label"]).lower())
    )

    # ------------------------------------------------------------------
    # Section: Class Size Statistics (per-class stats + sampled instances)
    # ------------------------------------------------------------------
    def _stats_triplet(values: List[float]) -> Dict[str, float]:
        if not values:
            return {"avg": 0.0, "min": 0.0, "max": 0.0}
        return {
            "avg": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }

    class_size_items: List[Dict[str, Any]] = []
    for lbl in observed_labels:
        area_vals = list(class_area_pct_positive_images.get(lbl, []) or [])
        height_pct_vals = list(class_height_pct_instances.get(lbl, []) or [])
        height_px_vals = [float(v) for v in class_height_px_instances.get(lbl, []) or []]
        class_size_items.append(
            {
                "label": lbl,
                "object_count": int(class_totals.get(lbl, 0)),
                "area_pct": _stats_triplet(area_vals),
                "height_pct": _stats_triplet(height_pct_vals),
                "height_px": {
                    "avg": float(sum(height_px_vals) / len(height_px_vals))
                    if height_px_vals
                    else 0.0,
                    "min": int(min(height_px_vals)) if height_px_vals else 0,
                    "max": int(max(height_px_vals)) if height_px_vals else 0,
                },
            }
        )
    class_size_items.sort(
        key=lambda it: (-float(it["area_pct"]["avg"]), str(it["label"]).lower())
    )

    # Stratified per-class sample of positive-image class points for the
    # ellipse scatter
    # (cap per class so a single dominant class can't swamp the view).
    per_class_instances: Dict[str, List[Dict[str, Any]]] = {}
    for rec in size_instance_samples:
        per_class_instances.setdefault(rec["label"], []).append(rec)
    max_size_instances_per_class = 400
    sampled_size_instances: List[Dict[str, Any]] = []
    for lbl in observed_labels:
        pts = per_class_instances.get(lbl, [])
        sampled_size_instances.extend(
            _stratified_reservoir(pts, max_size_instances_per_class)
        )

    size_instance_cap_total = 5000
    if len(sampled_size_instances) > size_instance_cap_total:
        sampled_size_instances = _stratified_reservoir(
            sampled_size_instances, size_instance_cap_total
        )

    class_items = [
        {
            "label": label,
            "total": int(class_totals.get(label, 0)),
            "splits": class_splits.get(label, _empty_split_counts()),
        }
        for label in ordered_labels
        if int(class_totals.get(label, 0)) > 0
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

    sampled_heat_boxes: List[Dict[str, Any]] = []
    if include_boxes:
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

    # Materialise heatmap into JSON-serialisable lists (numpy array → lists).
    if _NUMPY_OK and isinstance(heat_grid, np.ndarray):
        heat_grid_list: List[List[int]] = heat_grid.astype(int).tolist()
    else:
        heat_grid_list = [list(row) for row in heat_grid]
    flat_heat = [v for row in heat_grid_list for v in row]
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
            "cells": heat_grid_list,
            "boxes": sampled_heat_boxes,
            "total_boxes": int(heat_boxes_total),
            "stats": heat_stats,
        },
        "class_balance": {
            "items": class_balance_items,
        },
        "cooccurrence": {
            "labels": cooc_labels,
            "counts": cooc_matrix,
            "lift": lift_matrix,
            "jaccard": jaccard_matrix,
            "dendrogram_leaves": [int(i) for i in dendro_leaves],
            "dendrogram_merges": dendro_merges,
            "top_pairs": top_pairs,
            "avoid_pairs": avoid_pairs,
            "total_images": int(total_images_for_balance),
        },
        "object_distribution": {
            "classes": object_distribution_classes,
            "total_images": int(total_images_for_balance),
            "dataset_p90": float(
                _percentile_float([float(v) for v in object_counts_by_image], 0.9)
            ),
        },
        "class_size": {
            "classes": class_size_items,
            "instances": sampled_size_instances,
            "total_instances": int(len(size_instance_samples)),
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
    # Tag the payload with the mutation timestamp it was built against so
    # subsequent identical requests return in O(1) until an annotation changes.
    session.set_analytics_cache(cache_key, payload)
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
            source_labels=list(getattr(session, "source_labels", []) or []),
            stats=None,
        )

    try:
        images: List[str] = load_images(str(dataset_path))
    except Exception as exc:
        logger.exception("load_images raised during rescan")
        raise HTTPException(status_code=500, detail=f"Failed to load images: {exc}") from exc

    stats = _build_dataset_stats_from_index(index)
    stats = _apply_precise_annotated_count(stats, dataset_path, images)

    # Dataset composition changed; force class-count recompute.
    session.invalidate_class_counts()

    # Update session + app_state
    session.images = images
    try:
        session.source_labels = list(extract_dataset_labels(str(dataset_path)) or [])
    except Exception:
        session.source_labels = []
    session.label_aliases = _load_persisted_label_aliases(dataset_path)
    session.label_aliases = _sanitize_aliases_for_active_labels(
        session.label_aliases,
        list(session.labels or []),
    )
    session.source_labels = _apply_aliases_to_label_list(
        _normalize_labels(list(getattr(session, "source_labels", []) or [])),
        session.label_aliases,
    )
    session.labels = _apply_aliases_to_label_list(
        list(session.labels or []),
        session.label_aliases,
    )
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
        source_labels=list(getattr(session, "source_labels", []) or []),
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

    return {
        "labels": session.labels,
        "source_labels": list(getattr(session, "source_labels", []) or []),
    }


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

    new_labels = _normalize_labels([str(lbl) for lbl in new_labels])
    rename_log = _normalize_rename_log(body.get("rename_log"))
    dataset_path = Path(str(session.dataset_path))
    captured_generation = 0
    captured_images: List[str] = []
    captured_source_labels: List[str] = []
    captured_aliases: Dict[str, str] = {}
    captured_min_area = 0
    captured_simplify_factor = 0.0
    with dataset_export_lock(str(dataset_path)):
        session.label_aliases = _compose_label_aliases(
            getattr(session, "label_aliases", {}) or {},
            rename_log,
        )
        session.label_aliases = _sanitize_aliases_for_active_labels(
            session.label_aliases,
            new_labels,
        )
        _apply_label_renames_to_session_annotations(session, session.label_aliases)
        session.labels = list(new_labels)
        session.source_labels = _apply_aliases_to_label_list(
            _normalize_labels(list(getattr(session, "source_labels", []) or [])),
            session.label_aliases,
        )
        _persist_label_aliases(dataset_path, session.label_aliases)
        captured_generation = advance_dataset_export_generation(str(dataset_path))
        if rename_log:
            mask_settings = session.get_mask_settings()
            ai_settings = session.get_ai_settings()
            polygon_detail = float(mask_settings.get("polygon_detail", 0.1))
            captured_simplify_factor = max(0.0, polygon_detail / 1000.0)
            captured_min_area = int(ai_settings.get("min_area", 0))
            captured_images = list(session.images or [])
            captured_source_labels = list(getattr(session, "source_labels", []) or [])
            captured_aliases = dict(session.label_aliases or {})
        if session.app_state is not None:
            session.app_state.class_labels = list(new_labels)
    autosave_job_id: Optional[str] = None
    if rename_log:
        try:
            autosave_job_id = uuid.uuid4().hex
            session.create_dataset_job(
                autosave_job_id,
                progress=0.0,
                message="Queued label-rename autosave…",
                done=False,
                error=None,
                stats=None,
                dataset_path=str(dataset_path),
                job_type="label_rename_autosave",
            )
            thread = threading.Thread(
                target=_run_label_rename_autosave_job,
                args=(
                    autosave_job_id,
                    str(dataset_path),
                    captured_images,
                    list(new_labels or []),
                    captured_source_labels,
                    list(new_labels or []),
                    captured_aliases,
                    int(captured_min_area),
                    float(captured_simplify_factor),
                    int(captured_generation),
                ),
                daemon=True,
                name=f"dataset-label-rename-{autosave_job_id[:8]}",
            )
            thread.start()
        except Exception as exc:
            logger.warning("Label rename autosave enqueue failed: %s", exc)
            autosave_job_id = None
    session.invalidate_class_counts()
    msg = f"Updated {len(new_labels)} label(s)."
    if rename_log:
        if autosave_job_id:
            msg += (
                " Label rename autosave is running in background."
                f" Job id: {autosave_job_id}."
            )
        else:
            msg += " Label rename autosave could not be started."
    return SuccessResponse(success=True, message=msg)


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

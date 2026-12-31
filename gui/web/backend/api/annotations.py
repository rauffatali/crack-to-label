"""
Annotation CRUD endpoints.

GET  /api/images/{image_id}/annotations  - load output-resume annotations → AppState
PUT  /api/images/{image_id}/annotations  - save to AppState + write selected exports
POST /api/images/{image_id}/annotations/load-boxes        - manually load boxes
POST /api/images/{image_id}/annotations/load-polygons     - manually load polygons
POST /api/images/{image_id}/annotations/generate-from-mask - generate boxes from mask
DELETE /api/images/{image_id}/annotations  - clear annotations for an image
"""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from copy import copy
import json
import logging
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from ..schemas import AnnotationData, AnnotationSaveResponse, SaveAnnotationRequest, SuccessResponse
from ..session import get_session
from ..services import annotation_feedback as feedback_service
from core.trainer import annotation_feedback as feedback_store
from ..services.annotation_review import image_token, require_current, review_image
from .images import _image_metadata, _review_image_geometry
from ..services.annotation_persistence.annotation_save_transaction import (
    AnnotationPersistenceError,
    FeedbackPublicationError,
    AnnotationValidationError,
    run_annotation_save_transaction,
    validate_annotation_geometry,
)
from ..services.annotation_persistence.save_coordination import dataset_export_lock
from core.trainer.output_identity import RawOutputValidationError
from core.trainer.readiness import dataset_lifecycle_lock
from core.io.annotation_metadata import default_source_dataset_id
from core.io.json_writer import dump_indented
from core.io.metadata_matcher import (
    bounds_match_score,
    match_raster_metadata,
    match_review_metadata,
    polygon_bounds,
)
from core.state.annotation_provenance import (
    AnnotationProvenance,
    provenance_from_value,
    provenance_list,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["annotations"])


class _MaskPolygonInputError(ValueError):
    """A discovered mask could not be decoded into conversion input."""

# ---------------------------------------------------------------------------
# Core imports (wrapped so missing optional deps don't crash the server)
# ---------------------------------------------------------------------------

try:
    from core.io.data_loader import (
        coco_annotation_cache,
        find_source_annotation_files,
        find_output_annotation_files,
        find_output_class_mask,
        load_coco_annotations,
        load_and_binarize_mask,
        load_image_payload,
        load_voc_annotations,
        load_yolo_annotations,
    )
    from core.services.mask import class_labels_for_polygons, load_mask_class_values
    from core.io.utils import (
        polygon_to_bbox,
        resolve_dataset_export_dir,
        resolve_dataset_export_read_dirs,
    )

    _LOADER_OK = True
except ImportError as _e:
    logger.error("core.io.data_loader import failed: %s", _e)
    _LOADER_OK = False

try:
    from core.state.app import ImageAnnotation

    _STATE_OK = True
except ImportError as _e:
    logger.error("core.state.app import failed: %s", _e)
    _STATE_OK = False

try:
    from core.io.export import _default_source_dataset_id, sync_dataset_exports

    _EXPORT_OK = True
except ImportError as _e:
    logger.error("core.io.export import failed: %s", _e)
    _EXPORT_OK = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_session():
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    return session


def _get_rel_path(session, image_id: int) -> str:
    if image_id < 0 or image_id >= len(session.images):
        raise HTTPException(
            status_code=404, detail=f"Image id {image_id} is out of range."
        )
    return session.images[image_id]


def _abs_path(session, rel_path: str) -> str:
    """Absolute path string for an image given its relative path."""
    return str(session.dataset_path / rel_path)


def _source_label_map(session) -> List[str]:
    """
    Prefer dataset/source labels for loading existing annotations from disk.
    Session labels are assignment labels and used as fallback only.
    """
    source: List[str] = []
    seen = set()
    for raw in (getattr(session, "source_labels", []) or []):
        lbl = str(raw or "").strip()
        if not lbl or lbl in seen:
            continue
        seen.add(lbl)
        source.append(lbl)
    if source:
        return source
    configured: List[str] = []
    for raw in (session.labels or []):
        lbl = str(raw or "").strip()
        if not lbl or lbl in seen:
            continue
        seen.add(lbl)
        configured.append(lbl)
    return configured


def _assignment_label_map(session) -> List[str]:
    seen = set()
    out: List[str] = []
    for raw in (session.labels or []):
        lbl = str(raw or "").strip()
        if not lbl or lbl in seen:
            continue
        seen.add(lbl)
        out.append(lbl)
    return out


def _resolve_label_alias(session, label: str) -> str:
    aliases = getattr(session, "label_aliases", {}) or {}
    cur = str(label or "")
    seen = set()
    while cur in aliases and cur not in seen:
        seen.add(cur)
        nxt = str(aliases.get(cur) or "").strip()
        if not nxt or nxt == cur:
            break
        cur = nxt
    return cur


def _apply_label_aliases(session, labels: List[str]) -> List[str]:
    return [_resolve_label_alias(session, str(v or "")) for v in list(labels or [])]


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


def _output_root(dataset_path: str, rel_path: str) -> Path:
    """Resolve the canonical app-output root for one image."""
    return Path(
        resolve_dataset_export_dir(
            dataset_path, rel_path, "output", use_split_dirs=True
        )
    )


def _unlink_if_exists(path: Path) -> bool:
    try:
        if path.exists() and path.is_file():
            path.unlink()
            return True
    except Exception as exc:
        logger.warning("Could not delete '%s': %s", path, exc)
    return False


def _remove_output_annotations_for_image(dataset_path: str, rel_path: str) -> int:
    """
    Remove app-output annotation artifacts for a single image.

    This makes "save empty" persistent across app restarts.
    """
    output_root = _output_root(dataset_path, rel_path)
    base_name = Path(rel_path).stem
    rel_norm = rel_path.replace("\\", "/")
    filename = os.path.basename(rel_norm)
    stem = os.path.splitext(filename)[0]
    lookup_keys = {rel_norm, filename, stem}

    removed = 0

    # Direct per-image files
    direct_files = [
        output_root / "bbox" / "yolo" / f"{base_name}.txt",
        output_root / "mask" / "yolo" / f"{base_name}.txt",
        output_root / "bbox" / "voc" / f"{base_name}.xml",
        output_root / "severity" / "yolo" / "bbox" / f"{base_name}.txt",
        output_root / "severity" / "yolo" / "seg" / f"{base_name}.txt",
        output_root / "severity" / "voc" / "bbox" / "voc" / f"{base_name}.xml",
    ]
    for path in direct_files:
        if _unlink_if_exists(path):
            removed += 1

    # Per-image masks
    mask_dirs = [
        output_root / "mask" / "binary_mask",
        output_root / "mask" / "multiclass_mask",
        output_root / "mask" / "instance_mask",
        output_root / "mask" / "instance_rgb_mask",
        output_root / "mask" / "voc" / "SegmentationClass",
        output_root / "mask" / "voc" / "SegmentationObject",
        output_root / "severity" / "mask" / "multiclass_mask",
        output_root / "severity" / "voc" / "mask" / "voc" / "SegmentationClass",
        output_root / "severity" / "voc" / "mask" / "voc" / "SegmentationObject",
    ]
    for mask_dir in mask_dirs:
        if not mask_dir.exists():
            continue
        for candidate in mask_dir.glob(f"{base_name}.*"):
            if _unlink_if_exists(candidate):
                removed += 1

    # COCO output files keep many images; remove only this image's records.
    coco_dirs = [
        output_root / "bbox" / "coco",
        output_root / "instance" / "coco",
        output_root / "severity" / "coco" / "bbox",
        output_root / "severity" / "coco" / "instance",
    ]
    coco_names = ["_annotations.coco.json", "annotations.json", "instances.json", "coco.json"]
    for coco_dir in coco_dirs:
        for coco_name in coco_names:
            coco_path = coco_dir / coco_name
            if not coco_path.exists():
                continue

            try:
                with coco_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)

                images = list(data.get("images", []))
                annotations = list(data.get("annotations", []))

                drop_ids = set()
                kept_images = []
                for image in images:
                    file_name = str(image.get("file_name", "")).replace("\\", "/").strip()
                    base = os.path.basename(file_name)
                    name_no_ext = os.path.splitext(base)[0]
                    if file_name in lookup_keys or base in lookup_keys or name_no_ext in lookup_keys:
                        image_id = image.get("id")
                        if image_id is not None:
                            drop_ids.add(image_id)
                    else:
                        kept_images.append(image)

                if not drop_ids and len(kept_images) == len(images):
                    continue

                kept_annotations = [ann for ann in annotations if ann.get("image_id") not in drop_ids]
                data["images"] = kept_images
                data["annotations"] = kept_annotations

                with coco_path.open("w", encoding="utf-8") as f:
                    dump_indented(data, f, indent=2, ensure_ascii=False)
                removed += 1
            except Exception as exc:
                logger.warning("Could not prune COCO output '%s': %s", coco_path, exc)

    return removed


def _image_payload_geometry(dataset_path: str, rel_path: str) -> Tuple[int, int, int, Optional[Tuple[int, int]]]:
    """
    Return EXIF-corrected image geometry as (width, height, orientation, raw_size).
    Polygon coordinates in the web UI use the EXIF-corrected display frame.
    """
    try:
        payload = load_image_payload(dataset_path, rel_path)
        img = payload.get("image")
        width, height = img.size if img is not None else (0, 0)
        orientation = int(payload.get("orientation", 1) or 1)
        raw = payload.get("raw_size")
        raw_size = tuple(raw) if isinstance(raw, (list, tuple)) and len(raw) >= 2 else None
        return int(width), int(height), orientation, raw_size
    except Exception as exc:
        logger.warning("Could not determine image geometry for '%s': %s", rel_path, exc)
    return (0, 0, 1, None)


def _polygons_tuples_to_lists(
    polygons: List[List[Tuple[float, float]]],
) -> List[List[List[float]]]:
    """
    Convert load_yolo_annotations / load_coco_annotations polygon output
    (list of lists of (x, y) tuples) to the serialised format used by
    ImageAnnotation and the API (list of lists of [x, y] float lists).
    """
    result: List[List[List[float]]] = []
    for poly in polygons:
        serialised = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                serialised.append([float(pt[0]), float(pt[1])])
        if len(serialised) >= 3:
            result.append(serialised)
    return result


def _synthesize_boxes_from_polygons(
    ann: "ImageAnnotation", *, linked_box_rounding: Optional[float] = None,
) -> "ImageAnnotation":
    """Derive missing box annotations from loaded polygons."""
    if ann is None or not ann.polygons:
        return ann

    ann.ensure_label_lengths()

    def _coerce_instance_id(value, fallback: int) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = 0
        return parsed if parsed > 0 else fallback

    def _most_frequent_non_empty(values: List[str]) -> str:
        counts: Dict[str, int] = {}
        best = ""
        best_count = 0
        for raw in values:
            value = str(raw or "").strip()
            if not value:
                continue
            counts[value] = counts.get(value, 0) + 1
            if counts[value] > best_count:
                best = value
                best_count = counts[value]
        return best

    def _matches_existing_box(
        candidate: Tuple[int, int, int, int],
        existing: Tuple[int, int, int, int],
    ) -> bool:
        cx1, cy1, cx2, cy2 = candidate
        ex1, ey1, ex2, ey2 = existing
        ix1 = max(cx1, ex1)
        iy1 = max(cy1, ey1)
        ix2 = min(cx2, ex2)
        iy2 = min(cy2, ey2)
        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        if inter_w <= 0 or inter_h <= 0:
            return False
        inter = float(inter_w * inter_h)
        area_c = float(max(0, cx2 - cx1) * max(0, cy2 - cy1))
        area_e = float(max(0, ex2 - ex1) * max(0, ey2 - ey1))
        if area_c <= 0 or area_e <= 0:
            return False
        iou = inter / max(1.0, area_c + area_e - inter)
        cover_c = inter / max(1.0, area_c)
        cover_e = inter / max(1.0, area_e)
        return iou >= 0.85 or (cover_c >= 0.85 and cover_e >= 0.85)

    def _edges_are_close(
        candidate: Tuple[int, int, int, int],
        existing: Tuple[int, int, int, int],
        tolerance: int = 2,
    ) -> bool:
        return all(abs(a - b) <= tolerance for a, b in zip(candidate, existing))

    def _labels_are_compatible(candidate: str, existing: str) -> bool:
        candidate_value = str(candidate or "").strip()
        existing_value = str(existing or "").strip()
        return not candidate_value or not existing_value or candidate_value == existing_value

    existing_boxes: List[Tuple[int, int, Tuple[int, int, int, int], str]] = []
    existing_box_ids: set[int] = set()
    for idx, box in enumerate(list(ann.boxes or [])):
        try:
            x1 = int(float(box[0]))
            y1 = int(float(box[1]))
            x2 = int(float(box[2]))
            y2 = int(float(box[3]))
        except Exception:
            continue
        bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        box_instance_id = 0
        if idx < len(ann.box_instance_ids):
            try:
                box_instance_id = int(ann.box_instance_ids[idx])
            except Exception:
                box_instance_id = 0
        if box_instance_id > 0:
            existing_box_ids.add(box_instance_id)
        label = str(ann.labels[idx] if idx < len(ann.labels) else "").strip()
        existing_boxes.append((idx, box_instance_id, bbox, label))

    groups: Dict[int, Dict[str, object]] = {}

    for idx, poly in enumerate(list(ann.polygons or [])):
        if not isinstance(poly, (list, tuple)) or len(poly) < 3:
            continue
        points: List[Tuple[float, float]] = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                points.append((float(pt[0]), float(pt[1])))
        if len(points) < 3:
            continue

        instance_id = _coerce_instance_id(
            ann.polygon_instance_ids[idx] if idx < len(ann.polygon_instance_ids) else 0,
            idx + 1,
        )
        group = groups.setdefault(
            instance_id,
            {
                "min_x": None,
                "min_y": None,
                "max_x": None,
                "max_y": None,
                "labels": [],
                "severity": [],
                "visibility": [],
                "confidence": [],
                "repair_condition": [],
                "crack_type": [],
                "needs_review": [],
                "candidate_classes": [],
                "review_status": [],
                "provenance": [],
            },
        )
        x1, y1, x2, y2 = polygon_to_bbox(points)
        group["min_x"] = x1 if group["min_x"] is None else min(group["min_x"], x1)
        group["min_y"] = y1 if group["min_y"] is None else min(group["min_y"], y1)
        group["max_x"] = x2 if group["max_x"] is None else max(group["max_x"], x2)
        group["max_y"] = y2 if group["max_y"] is None else max(group["max_y"], y2)
        group["labels"].append(str((ann.polygon_labels[idx] if idx < len(ann.polygon_labels) else "") or "").strip())
        group["severity"].append(str((ann.polygon_severity[idx] if idx < len(ann.polygon_severity) else "unknown") or "unknown").strip() or "unknown")
        group["visibility"].append(str((ann.polygon_visibility[idx] if idx < len(ann.polygon_visibility) else "unknown") or "unknown").strip() or "unknown")
        group["confidence"].append(str((ann.polygon_confidence[idx] if idx < len(ann.polygon_confidence) else "unknown") or "unknown").strip() or "unknown")
        group["repair_condition"].append(str((ann.polygon_repair_condition[idx] if idx < len(ann.polygon_repair_condition) else "unknown") or "unknown").strip() or "unknown")
        group["crack_type"].append(str((ann.polygon_crack_type[idx] if idx < len(ann.polygon_crack_type) else "unknown") or "unknown").strip() or "unknown")
        group["needs_review"].append(bool(ann.polygon_needs_review[idx] if idx < len(ann.polygon_needs_review) else False))
        candidate_classes = ann.polygon_candidate_classes[idx] if idx < len(ann.polygon_candidate_classes) else []
        group["candidate_classes"].append(list(candidate_classes or []))
        review_status = str(ann.polygon_review_status[idx] if idx < len(ann.polygon_review_status) else "not_reviewed").strip().lower()
        group["review_status"].append("reviewed" if review_status == "reviewed" else "not_reviewed")
        group["provenance"].append(ann.polygon_provenance[idx] if idx < len(ann.polygon_provenance) else AnnotationProvenance(origin="derived"))

    if not groups:
        return ann

    boxes: List[List[float]] = []
    labels: List[str] = []
    box_instance_ids: List[int] = []
    box_severity: List[str] = []
    box_visibility: List[str] = []
    box_confidence: List[str] = []
    box_repair_condition: List[str] = []
    box_crack_type: List[str] = []
    box_needs_review: List[bool] = []
    box_candidate_classes: List[List[str]] = []
    box_review_status: List[str] = []
    box_provenance: List[AnnotationProvenance] = []

    for instance_id, group in groups.items():
        min_x = group["min_x"]
        min_y = group["min_y"]
        max_x = group["max_x"]
        max_y = group["max_y"]
        if None in (min_x, min_y, max_x, max_y):
            continue
        if max_x <= min_x or max_y <= min_y:
            continue
        envelope = (min_x, min_y, max_x, max_y)
        candidate_bbox = (int(min_x), int(min_y), int(max_x), int(max_y))
        candidate_label = _most_frequent_non_empty(list(group["labels"]))

        if linked_box_rounding is not None:
            geometry_matches = [
                index for index, box_id, _, label in existing_boxes
                if box_id == instance_id and _labels_are_compatible(candidate_label, label)
                and all(abs(actual - expected) <= linked_box_rounding
                        for actual, expected in zip(ann.boxes[index], envelope))
            ]
            exact_box = list(envelope)
        else:
            geometry_matches = [
                index for index, _, box, label in existing_boxes
                if _labels_are_compatible(candidate_label, label)
                and (_edges_are_close(candidate_bbox, box) or _matches_existing_box(candidate_bbox, box))
            ]
            exact_box = [float(value) for value in candidate_bbox]
        if geometry_matches:
            for box_index in geometry_matches:
                if box_index >= len(ann.boxes):
                    continue
                ann.boxes[box_index] = list(exact_box)
                ann.box_instance_ids[box_index] = int(instance_id)
                if not str(ann.labels[box_index] or "").strip() and candidate_label:
                    ann.labels[box_index] = candidate_label
                if getattr(ann.box_provenance[box_index], "origin", "unknown") == "unknown":
                    source_prov = next((p for p in list(group["provenance"]) if getattr(p, "origin", "unknown") != "unknown"), None)
                    if source_prov is not None:
                        ann.box_provenance[box_index] = source_prov
            existing_boxes = [
                (
                    box_index,
                    int(instance_id) if box_index in geometry_matches else box_instance_id,
                    candidate_bbox if box_index in geometry_matches else existing_bbox,
                    candidate_label if box_index in geometry_matches and candidate_label else existing_label,
                )
                for box_index, box_instance_id, existing_bbox, existing_label in existing_boxes
            ]
            existing_box_ids.add(int(instance_id))
            continue

        if instance_id in existing_box_ids:
            continue

        boxes.append([float(min_x), float(min_y), float(max_x), float(max_y)])
        labels.append(candidate_label)
        box_instance_ids.append(int(instance_id))
        box_severity.append(_most_frequent_non_empty(list(group["severity"])) or "unknown")
        box_visibility.append(_most_frequent_non_empty(list(group["visibility"])) or "unknown")
        box_confidence.append(_most_frequent_non_empty(list(group["confidence"])) or "unknown")
        box_repair_condition.append(_most_frequent_non_empty(list(group["repair_condition"])) or "unknown")
        box_crack_type.append(_most_frequent_non_empty(list(group["crack_type"])) or "unknown")
        box_needs_review.append(any(bool(v) for v in list(group["needs_review"])))
        candidate_classes = next((list(v) for v in list(group["candidate_classes"]) if isinstance(v, list) and v), [])
        box_candidate_classes.append(candidate_classes)
        box_review_status.append("reviewed" if any(str(v).strip().lower() == "reviewed" for v in list(group["review_status"])) else "not_reviewed")
        box_provenance.append(next((p for p in list(group["provenance"]) if getattr(p, "origin", "unknown") != "unknown"), AnnotationProvenance(origin="derived")))

    if boxes:
        ann.boxes.extend(boxes)
        ann.labels.extend(labels)
        ann.box_instance_ids.extend(box_instance_ids)
        ann.box_severity.extend(box_severity)
        ann.box_visibility.extend(box_visibility)
        ann.box_confidence.extend(box_confidence)
        ann.box_repair_condition.extend(box_repair_condition)
        ann.box_crack_type.extend(box_crack_type)
        ann.box_needs_review.extend(box_needs_review)
        ann.box_candidate_classes.extend(box_candidate_classes)
        ann.box_review_status.extend(box_review_status)
        ann.box_provenance.extend(box_provenance)

    ann.ensure_label_lengths()
    return ann


def _build_annotation_entry(
    boxes: List,
    box_labels: List[str],
    polygons_raw: List,
    polygon_labels: List[str],
    box_instance_ids: Optional[List[int]] = None,
    polygon_instance_ids: Optional[List[int]] = None,
    box_severity: Optional[List[str]] = None,
    box_visibility: Optional[List[str]] = None,
    box_confidence: Optional[List[str]] = None,
    box_repair_condition: Optional[List[str]] = None,
    box_crack_type: Optional[List[str]] = None,
    box_needs_review: Optional[List[bool]] = None,
    box_candidate_classes: Optional[List[List[str]]] = None,
    box_review_status: Optional[List[str]] = None,
    polygon_severity: Optional[List[str]] = None,
    polygon_visibility: Optional[List[str]] = None,
    polygon_confidence: Optional[List[str]] = None,
    polygon_repair_condition: Optional[List[str]] = None,
    polygon_crack_type: Optional[List[str]] = None,
    polygon_needs_review: Optional[List[bool]] = None,
    polygon_candidate_classes: Optional[List[List[str]]] = None,
    polygon_review_status: Optional[List[str]] = None,
    linked_box_rounding: Optional[float] = None,
    box_provenance: Optional[List[object]] = None,
    polygon_provenance: Optional[List[object]] = None,
) -> "ImageAnnotation":
    """
    Construct an ImageAnnotation from raw loader output.

    Polygons from loaders come as ``List[Tuple[int,int]]`` per polygon –
    serialise them to ``List[List[int]]`` for storage.
    """
    # Convert box elements to plain float lists
    boxes_clean = [[float(v) for v in b] for b in (boxes or [])]

    # Serialise polygons
    polygons_serialised = _polygons_tuples_to_lists(polygons_raw or [])

    # Ensure label lists match annotation lists in length
    n_boxes = len(boxes_clean)
    n_polys = len(polygons_serialised)

    bl = list(box_labels or [])
    while len(bl) < n_boxes:
        bl.append("")
    bl = bl[:n_boxes]

    pl = list(polygon_labels or [])
    while len(pl) < n_polys:
        pl.append("")
    pl = pl[:n_polys]

    def _coerce_instance_id(value) -> Optional[int]:
        try:
            iv = int(value)
        except Exception:
            return None
        return iv if iv > 0 else None

    def _normalize_instance_ids(
        raw_ids: Optional[List[int]],
        count: int,
        next_id_start: int = 1,
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        raw = list(raw_ids or [])
        next_id = max(1, int(next_id_start))
        for i in range(count):
            parsed = _coerce_instance_id(raw[i]) if i < len(raw) else None
            if parsed is None:
                parsed = next_id
                next_id += 1
            else:
                next_id = max(next_id, parsed + 1)
            out.append(int(parsed))
        return out, next_id

    def _normalize_attr_values(
        raw_values: Optional[List[str]],
        count: int,
        default: str = "unknown",
    ) -> List[str]:
        values = [str(v).strip() if str(v).strip() else default for v in list(raw_values or [])]
        if len(values) < count:
            values.extend([default for _ in range(count - len(values))])
        elif len(values) > count:
            values = values[:count]
        return values
    def _normalize_review_values(
        raw_values: Optional[List[bool]],
        count: int,
    ) -> List[bool]:
        values = [bool(v) for v in list(raw_values or [])]
        if len(values) < count:
            values.extend([False for _ in range(count - len(values))])
        elif len(values) > count:
            values = values[:count]
        return values
    def _normalize_candidate_classes(
        raw_values: Optional[List[List[str]]],
        count: int,
    ) -> List[List[str]]:
        out: List[List[str]] = []
        for raw in list(raw_values or []):
            if isinstance(raw, (list, tuple)):
                out.append([str(v).strip() for v in raw if str(v).strip()])
            else:
                out.append([])
        if len(out) < count:
            out.extend([[] for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out
    def _normalize_review_status(
        raw_values: Optional[List[str]],
        count: int,
    ) -> List[str]:
        out = []
        for raw in list(raw_values or []):
            status = str(raw or "").strip().lower()
            out.append("reviewed" if status == "reviewed" else "not_reviewed")
        if len(out) < count:
            out.extend(["not_reviewed" for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out

    box_ids, next_id = _normalize_instance_ids(box_instance_ids, n_boxes, 1)
    poly_ids, _ = _normalize_instance_ids(polygon_instance_ids, n_polys, next_id)
    box_sev = _normalize_attr_values(box_severity, n_boxes)
    box_vis = _normalize_attr_values(box_visibility, n_boxes)
    box_conf = _normalize_attr_values(box_confidence, n_boxes)
    box_repair = _normalize_attr_values(box_repair_condition, n_boxes)
    box_crack = _normalize_attr_values(box_crack_type, n_boxes)
    box_review = _normalize_review_values(box_needs_review, n_boxes)
    box_candidates = _normalize_candidate_classes(box_candidate_classes, n_boxes)
    box_status = _normalize_review_status(box_review_status, n_boxes)
    poly_sev = _normalize_attr_values(polygon_severity, n_polys)
    poly_vis = _normalize_attr_values(polygon_visibility, n_polys)
    poly_conf = _normalize_attr_values(polygon_confidence, n_polys)
    poly_repair = _normalize_attr_values(polygon_repair_condition, n_polys)
    poly_crack = _normalize_attr_values(polygon_crack_type, n_polys)
    poly_review = _normalize_review_values(polygon_needs_review, n_polys)
    poly_candidates = _normalize_candidate_classes(polygon_candidate_classes, n_polys)
    poly_status = _normalize_review_status(polygon_review_status, n_polys)
    box_prov = provenance_list(box_provenance, n_boxes, default_origin="imported")
    poly_prov = provenance_list(polygon_provenance, n_polys, default_origin="imported")

    ann = ImageAnnotation(
        boxes=boxes_clean,
        labels=bl,
        box_instance_ids=box_ids,
        box_severity=box_sev,
        box_visibility=box_vis,
        box_confidence=box_conf,
        box_repair_condition=box_repair,
        box_crack_type=box_crack,
        box_needs_review=box_review,
        box_candidate_classes=box_candidates,
        box_review_status=box_status,
        box_provenance=box_prov,
        polygons=polygons_serialised,
        polygon_labels=pl,
        polygon_instance_ids=poly_ids,
        polygon_severity=poly_sev,
        polygon_visibility=poly_vis,
        polygon_confidence=poly_conf,
        polygon_repair_condition=poly_repair,
        polygon_crack_type=poly_crack,
        polygon_needs_review=poly_review,
        polygon_candidate_classes=poly_candidates,
        polygon_review_status=poly_status,
        polygon_provenance=poly_prov,
    )
    return _dedupe_annotation_entry(
        ann, linked_box_rounding=linked_box_rounding if box_instance_ids is not None else None,
    )


def _annotation_from_payload(body: AnnotationData) -> "ImageAnnotation":
    """Build an ImageAnnotation from API payload shape."""
    boxes_clean = [[float(v) for v in b] for b in (body.boxes or [])]
    box_labels = list(body.box_labels or [])
    box_instance_ids = list(getattr(body, "box_instance_ids", []) or [])
    box_severity = list(getattr(body, "box_severity", []) or [])
    box_visibility = list(getattr(body, "box_visibility", []) or [])
    box_confidence = list(getattr(body, "box_confidence", []) or [])
    box_repair_condition = list(getattr(body, "box_repair_condition", []) or [])
    box_crack_type = list(getattr(body, "box_crack_type", []) or [])
    box_needs_review = list(getattr(body, "box_needs_review", []) or [])
    box_candidate_classes = list(getattr(body, "box_candidate_classes", []) or [])
    box_review_status = list(getattr(body, "box_review_status", []) or [])
    box_provenance = list(getattr(body, "box_provenance", []) or [])

    polygons_clean = []
    for poly in body.polygons or []:
        pts = [[float(pt[0]), float(pt[1])] for pt in poly if len(pt) >= 2]
        if len(pts) >= 3:
            polygons_clean.append(pts)
    polygon_labels = list(body.polygon_labels or [])
    polygon_instance_ids = list(getattr(body, "polygon_instance_ids", []) or [])
    polygon_severity = list(getattr(body, "polygon_severity", []) or [])
    polygon_visibility = list(getattr(body, "polygon_visibility", []) or [])
    polygon_confidence = list(getattr(body, "polygon_confidence", []) or [])
    polygon_repair_condition = list(getattr(body, "polygon_repair_condition", []) or [])
    polygon_crack_type = list(getattr(body, "polygon_crack_type", []) or [])
    polygon_needs_review = list(getattr(body, "polygon_needs_review", []) or [])
    polygon_candidate_classes = list(getattr(body, "polygon_candidate_classes", []) or [])
    polygon_review_status = list(getattr(body, "polygon_review_status", []) or [])
    polygon_provenance = list(getattr(body, "polygon_provenance", []) or [])

    while len(box_labels) < len(boxes_clean):
        box_labels.append("")
    box_labels = box_labels[: len(boxes_clean)]

    while len(polygon_labels) < len(polygons_clean):
        polygon_labels.append("")
    polygon_labels = polygon_labels[: len(polygons_clean)]

    def _coerce_instance_id(value) -> Optional[int]:
        try:
            iv = int(value)
        except Exception:
            return None
        return iv if iv > 0 else None

    def _normalize_instance_ids(
        raw_ids: List[int],
        count: int,
        next_id_start: int = 1,
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        next_id = max(1, int(next_id_start))
        for i in range(count):
            parsed = _coerce_instance_id(raw_ids[i]) if i < len(raw_ids) else None
            if parsed is None:
                parsed = next_id
                next_id += 1
            else:
                next_id = max(next_id, parsed + 1)
            out.append(int(parsed))
        return out, next_id

    def _normalize_attr_values(
        raw_values: List[str],
        count: int,
        default: str = "unknown",
    ) -> List[str]:
        out = [str(v).strip() if str(v).strip() else default for v in list(raw_values or [])]
        if len(out) < count:
            out.extend([default for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out
    def _normalize_review_values(raw_values: List[bool], count: int) -> List[bool]:
        out = [bool(v) for v in list(raw_values or [])]
        if len(out) < count:
            out.extend([False for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out
    def _normalize_candidate_classes(raw_values: List[List[str]], count: int) -> List[List[str]]:
        out: List[List[str]] = []
        for raw in list(raw_values or []):
            if isinstance(raw, (list, tuple)):
                out.append([str(v).strip() for v in raw if str(v).strip()])
            else:
                out.append([])
        if len(out) < count:
            out.extend([[] for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out
    def _normalize_review_status(raw_values: List[str], count: int) -> List[str]:
        out = []
        for raw in list(raw_values or []):
            status = str(raw or "").strip().lower()
            out.append("reviewed" if status == "reviewed" else "not_reviewed")
        if len(out) < count:
            out.extend(["not_reviewed" for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out

    box_ids, next_id = _normalize_instance_ids(box_instance_ids, len(boxes_clean), 1)
    poly_ids, _ = _normalize_instance_ids(polygon_instance_ids, len(polygons_clean), next_id)
    box_severity = _normalize_attr_values(box_severity, len(boxes_clean))
    box_visibility = _normalize_attr_values(box_visibility, len(boxes_clean))
    box_confidence = _normalize_attr_values(box_confidence, len(boxes_clean))
    box_repair_condition = _normalize_attr_values(box_repair_condition, len(boxes_clean))
    box_crack_type = _normalize_attr_values(box_crack_type, len(boxes_clean))
    box_needs_review = _normalize_review_values(box_needs_review, len(boxes_clean))
    box_candidate_classes = _normalize_candidate_classes(box_candidate_classes, len(boxes_clean))
    box_review_status = _normalize_review_status(box_review_status, len(boxes_clean))
    polygon_severity = _normalize_attr_values(polygon_severity, len(polygons_clean))
    polygon_visibility = _normalize_attr_values(polygon_visibility, len(polygons_clean))
    polygon_confidence = _normalize_attr_values(polygon_confidence, len(polygons_clean))
    polygon_repair_condition = _normalize_attr_values(polygon_repair_condition, len(polygons_clean))
    polygon_crack_type = _normalize_attr_values(polygon_crack_type, len(polygons_clean))
    polygon_needs_review = _normalize_review_values(polygon_needs_review, len(polygons_clean))
    polygon_candidate_classes = _normalize_candidate_classes(polygon_candidate_classes, len(polygons_clean))
    polygon_review_status = _normalize_review_status(polygon_review_status, len(polygons_clean))
    box_provenance = provenance_list(box_provenance, len(boxes_clean))
    polygon_provenance = provenance_list(polygon_provenance, len(polygons_clean))

    return _dedupe_annotation_entry(ImageAnnotation(
        boxes=boxes_clean,
        labels=box_labels,
        box_instance_ids=box_ids,
        box_severity=box_severity,
        box_visibility=box_visibility,
        box_confidence=box_confidence,
        box_repair_condition=box_repair_condition,
        box_crack_type=box_crack_type,
        box_needs_review=box_needs_review,
        box_candidate_classes=box_candidate_classes,
        box_review_status=box_review_status,
        box_provenance=[p.to_dict() if hasattr(p, "to_dict") else p for p in box_provenance],
        polygons=polygons_clean,
        polygon_labels=polygon_labels,
        polygon_instance_ids=poly_ids,
        polygon_severity=polygon_severity,
        polygon_visibility=polygon_visibility,
        polygon_confidence=polygon_confidence,
        polygon_repair_condition=polygon_repair_condition,
        polygon_crack_type=polygon_crack_type,
        polygon_needs_review=polygon_needs_review,
        polygon_candidate_classes=polygon_candidate_classes,
        polygon_review_status=polygon_review_status,
        polygon_provenance=[p.to_dict() if hasattr(p, "to_dict") else p for p in polygon_provenance],
    ), linked_box_rounding=0.0)


def _dedupe_annotation_entry(
    ann: "ImageAnnotation", *, linked_box_rounding: Optional[float] = None,
) -> "ImageAnnotation":
    """Collapse duplicate shapes while keeping the first non-empty metadata."""
    if ann is None:
        return ann

    ann = _synthesize_boxes_from_polygons(ann, linked_box_rounding=linked_box_rounding)
    ann.ensure_label_lengths()

    def _box_key(box) -> str:
        try:
            x1 = float(box[0])
            y1 = float(box[1])
            x2 = float(box[2])
            y2 = float(box[3])
        except Exception:
            return ""
        left = min(x1, x2)
        top = min(y1, y2)
        right = max(x1, x2)
        bottom = max(y1, y2)
        return "|".join(f"{value:.6f}" for value in (left, top, right, bottom))

    def _poly_key(poly) -> str:
        points: List[str] = []
        for pt in list(poly or []):
            if len(pt) < 2:
                continue
            try:
                x = float(pt[0])
                y = float(pt[1])
            except Exception:
                continue
            points.append(f"{x:.6f},{y:.6f}")
        if len(points) < 3:
            return ""
        return ";".join(points)

    def _is_blank(value: object) -> bool:
        return not str(value or "").strip() or str(value or "").strip().lower() in {"unknown", "not_reviewed"}

    def _merge_box_metadata(dst: int, src: int) -> None:
        if _is_blank(ann.labels[dst]) and not _is_blank(ann.labels[src]):
            ann.labels[dst] = ann.labels[src]
        if int(ann.box_instance_ids[dst] or 0) <= 0 and int(ann.box_instance_ids[src] or 0) > 0:
            ann.box_instance_ids[dst] = ann.box_instance_ids[src]

        for field_name in (
            "box_severity",
            "box_visibility",
            "box_confidence",
            "box_repair_condition",
            "box_crack_type",
        ):
            values = getattr(ann, field_name)
            if _is_blank(values[dst]) and not _is_blank(values[src]):
                values[dst] = values[src]

        if bool(ann.box_needs_review[src]):
            ann.box_needs_review[dst] = True

        if not list(ann.box_candidate_classes[dst]) and list(ann.box_candidate_classes[src]):
            ann.box_candidate_classes[dst] = list(ann.box_candidate_classes[src])
        elif list(ann.box_candidate_classes[src]):
            merged = list(ann.box_candidate_classes[dst] or [])
            for value in ann.box_candidate_classes[src]:
                if value not in merged:
                    merged.append(value)
            ann.box_candidate_classes[dst] = merged

        if ann.box_review_status[dst] != "reviewed" and ann.box_review_status[src] == "reviewed":
            ann.box_review_status[dst] = "reviewed"

    def _merge_polygon_metadata(dst: int, src: int) -> None:
        if _is_blank(ann.polygon_labels[dst]) and not _is_blank(ann.polygon_labels[src]):
            ann.polygon_labels[dst] = ann.polygon_labels[src]
        if int(ann.polygon_instance_ids[dst] or 0) <= 0 and int(ann.polygon_instance_ids[src] or 0) > 0:
            ann.polygon_instance_ids[dst] = ann.polygon_instance_ids[src]

        for field_name in (
            "polygon_severity",
            "polygon_visibility",
            "polygon_confidence",
            "polygon_repair_condition",
            "polygon_crack_type",
        ):
            values = getattr(ann, field_name)
            if _is_blank(values[dst]) and not _is_blank(values[src]):
                values[dst] = values[src]

        if bool(ann.polygon_needs_review[src]):
            ann.polygon_needs_review[dst] = True

        if not list(ann.polygon_candidate_classes[dst]) and list(ann.polygon_candidate_classes[src]):
            ann.polygon_candidate_classes[dst] = list(ann.polygon_candidate_classes[src])
        elif list(ann.polygon_candidate_classes[src]):
            merged = list(ann.polygon_candidate_classes[dst] or [])
            for value in ann.polygon_candidate_classes[src]:
                if value not in merged:
                    merged.append(value)
            ann.polygon_candidate_classes[dst] = merged

        if ann.polygon_review_status[dst] != "reviewed" and ann.polygon_review_status[src] == "reviewed":
            ann.polygon_review_status[dst] = "reviewed"

    seen_boxes: Dict[str, int] = {}
    keep_box_indices: List[int] = []
    for idx, box in enumerate(list(ann.boxes or [])):
        key = _box_key(box)
        if not key:
            key = f"__box_invalid__:{idx}"
        existing = seen_boxes.get(key)
        if existing is None:
            seen_boxes[key] = idx
            keep_box_indices.append(idx)
            continue
        _merge_box_metadata(existing, idx)

    seen_polys: Dict[str, int] = {}
    keep_poly_indices: List[int] = []
    for idx, poly in enumerate(list(ann.polygons or [])):
        key = _poly_key(poly)
        if not key:
            key = f"__poly_invalid__:{idx}"
        existing = seen_polys.get(key)
        if existing is None:
            seen_polys[key] = idx
            keep_poly_indices.append(idx)
            continue
        _merge_polygon_metadata(existing, idx)

    def _pick(values: List, indices: List[int]) -> List:
        return [values[i] for i in indices if i < len(values)]

    ann.boxes = _pick(list(ann.boxes or []), keep_box_indices)
    ann.labels = _pick(list(ann.labels or []), keep_box_indices)
    ann.box_instance_ids = _pick(list(ann.box_instance_ids or []), keep_box_indices)
    ann.box_severity = _pick(list(ann.box_severity or []), keep_box_indices)
    ann.box_visibility = _pick(list(ann.box_visibility or []), keep_box_indices)
    ann.box_confidence = _pick(list(ann.box_confidence or []), keep_box_indices)
    ann.box_repair_condition = _pick(list(ann.box_repair_condition or []), keep_box_indices)
    ann.box_crack_type = _pick(list(ann.box_crack_type or []), keep_box_indices)
    ann.box_needs_review = _pick(list(ann.box_needs_review or []), keep_box_indices)
    ann.box_candidate_classes = _pick(list(ann.box_candidate_classes or []), keep_box_indices)
    ann.box_review_status = _pick(list(ann.box_review_status or []), keep_box_indices)
    ann.box_provenance = _pick(list(ann.box_provenance or []), keep_box_indices)

    ann.polygons = _pick(list(ann.polygons or []), keep_poly_indices)
    ann.polygon_labels = _pick(list(ann.polygon_labels or []), keep_poly_indices)
    ann.polygon_instance_ids = _pick(list(ann.polygon_instance_ids or []), keep_poly_indices)
    ann.polygon_severity = _pick(list(ann.polygon_severity or []), keep_poly_indices)
    ann.polygon_visibility = _pick(list(ann.polygon_visibility or []), keep_poly_indices)
    ann.polygon_confidence = _pick(list(ann.polygon_confidence or []), keep_poly_indices)
    ann.polygon_repair_condition = _pick(list(ann.polygon_repair_condition or []), keep_poly_indices)
    ann.polygon_crack_type = _pick(list(ann.polygon_crack_type or []), keep_poly_indices)
    ann.polygon_needs_review = _pick(list(ann.polygon_needs_review or []), keep_poly_indices)
    ann.polygon_candidate_classes = _pick(list(ann.polygon_candidate_classes or []), keep_poly_indices)
    ann.polygon_review_status = _pick(list(ann.polygon_review_status or []), keep_poly_indices)
    ann.polygon_provenance = _pick(list(ann.polygon_provenance or []), keep_poly_indices)

    ann.ensure_label_lengths()
    return ann


def _load_boxes_from_annotation_files(
    ann_files: dict,
    rel_path: str,
    class_labels: List[str],
    *,
    source_labels: Optional[List[str]] = None,
    assignment_labels: Optional[List[str]] = None,
    image_width: int,
    image_height: int,
) -> Tuple[List, List[str]]:
    """Load boxes, preferring COCO instance boxes when segmentation exists."""
    boxes: List = []
    box_labels: List[str] = []

    def _load_yolo_boxes() -> Tuple[List, List[str]]:
        if "YOLO_BBOX" not in ann_files or image_width <= 0 or image_height <= 0:
            return [], []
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
            preserve_box_precision="YOLO_SEG" in ann_files,
        )
        return b, bl

    # COCO instance annotations keep polygon bboxes paired with their
    # segmentation geometry. Prefer those exact boxes over quantized YOLO.
    if "COCO_SEG" in ann_files and "COCO" in ann_files:
        try:
            coco_path = ann_files["COCO"][0]
            boxes, box_labels, _, _ = load_coco_annotations(
                coco_path,
                rel_path,
                include_segmentation_bboxes=True,
            )
        except Exception as exc:
            logger.warning("load_coco_annotations (instance bbox) failed for '%s': %s", coco_path, exc)

    if not boxes:
        try:
            boxes, box_labels = _load_yolo_boxes()
        except Exception as exc:
            logger.warning("load_yolo_annotations (bbox) failed: %s", exc)

    if not boxes and "VOC" in ann_files:
        try:
            voc_path = ann_files["VOC"][0]
            b, bl, _, _ = load_voc_annotations(voc_path)
            boxes, box_labels = b, bl
        except Exception as exc:
            logger.warning("load_voc_annotations (bbox) failed for '%s': %s", voc_path, exc)

    if not boxes and "COCO" in ann_files:
        try:
            coco_path = ann_files["COCO"][0]
            boxes, box_labels, _, _ = load_coco_annotations(
                coco_path,
                rel_path,
                include_segmentation_bboxes=True,
            )
        except Exception as exc:
            logger.warning("load_coco_annotations (bbox) failed for '%s': %s", coco_path, exc)

    try:
        session = get_session()
        box_labels = _apply_label_aliases(session, box_labels)
    except Exception:
        pass
    return boxes, box_labels


def _labels_from_output_class_mask(
    polygons: List,
    mask_source: str,
    rel_path: str,
    class_labels: List[str],
    *,
    dataset_path: str,
    source_labels: Optional[List[str]],
    assignment_labels: Optional[List[str]],
    image_width: int,
    image_height: int,
    image_orientation: int,
    image_raw_size: Optional[Tuple[int, int]],
    corrected_image=None,
) -> Optional[List[str]]:
    """Class labels for mask-traced polygons from the app's multiclass mask.

    Binary and instance masks carry no class; the multiclass export stores
    ``class index + 1`` per pixel, so each polygon takes its majority class.
    Only app output masks are used, since their class order is known.
    """
    if not str(mask_source or "").replace("\\", "/").startswith("output/"):
        return None
    class_mask_path = find_output_class_mask(rel_path, dataset_path)
    if not class_mask_path:
        return None
    values = load_mask_class_values(
        class_mask_path,
        orientation=image_orientation,
        target_size=(image_width, image_height),
        raw_size=image_raw_size,
        corrected_image=corrected_image,
        image_path=str(Path(dataset_path) / rel_path),
        dataset_root=dataset_path,
    )
    if values is None:
        return None
    labels = _labels_for_annotation_source(
        "output/mask/multiclass_mask",
        source_labels=list(source_labels or []),
        assignment_labels=list(assignment_labels or []),
        fallback_labels=list(class_labels or []),
    )
    return class_labels_for_polygons(polygons, values, labels)


def _load_polygons_from_annotation_files(
    ann_files: dict,
    rel_path: str,
    class_labels: List[str],
    *,
    dataset_path: str,
    source_labels: Optional[List[str]] = None,
    assignment_labels: Optional[List[str]] = None,
    image_width: int,
    image_height: int,
    image_orientation: int = 1,
    image_raw_size: Optional[Tuple[int, int]] = None,
    mask_only: bool = False,
    min_area: int = 0,
    simplify_factor: float = 0.0007,
    corrected_image=None,
    strict_mask_errors: bool = False,
) -> Tuple[List, List[str]]:
    """Load polygons with CTk-equivalent priority and optional mask-only mode."""
    polygons_raw: List = []
    polygon_labels: List[str] = []

    if not mask_only and "COCO_SEG" in ann_files:
        try:
            coco_path = ann_files["COCO_SEG"][0]
            _, _, p, pl = load_coco_annotations(coco_path, rel_path)
            polygons_raw, polygon_labels = p, pl
        except Exception as exc:
            logger.warning("load_coco_annotations (seg) failed for '%s': %s", coco_path, exc)

    if not mask_only and not polygons_raw and "YOLO_SEG" in ann_files and image_width > 0 and image_height > 0:
        try:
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
            polygons_raw, polygon_labels = p, pl
        except Exception as exc:
            logger.warning("load_yolo_annotations (seg) failed for '%s': %s", yolo_path, exc)

    if not mask_only and not polygons_raw and "VOC_SEG" in ann_files:
        try:
            xml_path = ann_files.get("VOC", (None, None))[0]
            mask_path = ann_files["VOC_SEG"][0]
            voc_class_labels = _labels_for_annotation_source(
                ann_files["VOC_SEG"][1],
                source_labels=list(source_labels or []),
                assignment_labels=list(assignment_labels or []),
                fallback_labels=list(class_labels or []),
            )
            _, _, p, pl = load_voc_annotations(xml_path, mask_path, voc_class_labels)
            polygons_raw, polygon_labels = p, pl
        except Exception as exc:
            logger.warning("load_voc_annotations (seg) failed: %s", exc)

    if not polygons_raw and "IMAGE_MASK" in ann_files and image_width > 0 and image_height > 0:
        try:
            import numpy as np
            from PIL import Image

            from core.services.mask import polygons_from_mask
            from core.services.polygon import normalize_polygons

            mask_path = ann_files["IMAGE_MASK"][0]
            if not dataset_path:
                raise RuntimeError("Dataset root is required for mask orientation.")
            mask_img = load_and_binarize_mask(
                mask_path,
                orientation=image_orientation,
                target_size=(image_width, image_height),
                raw_size=image_raw_size,
                corrected_image=corrected_image,
                image_path=str(Path(dataset_path) / rel_path),
                dataset_root=dataset_path,
            )
            if mask_img is None:
                raise _MaskPolygonInputError("Mask could not be decoded or oriented.")
            if mask_img:
                if isinstance(mask_img, Image.Image) and mask_img.size != (image_width, image_height):
                    mask_img = mask_img.resize((image_width, image_height), Image.Resampling.NEAREST)
                mask_array = np.array(mask_img)
                polys = polygons_from_mask(
                    mask_array=mask_array,
                    min_area=max(0, int(min_area)),
                    simplify_factor=max(0.0, float(simplify_factor)),
                )
                if polys:
                    polygons_raw = normalize_polygons(polys)
                    polygon_labels = ["" for _ in polygons_raw]
                    if not mask_only:
                        polygon_labels = _labels_from_output_class_mask(
                            polygons_raw,
                            ann_files["IMAGE_MASK"][1],
                            rel_path,
                            class_labels,
                            dataset_path=dataset_path,
                            source_labels=source_labels,
                            assignment_labels=assignment_labels,
                            image_width=image_width,
                            image_height=image_height,
                            image_orientation=image_orientation,
                            image_raw_size=image_raw_size,
                            corrected_image=corrected_image,
                        ) or polygon_labels
        except Exception as exc:
            if strict_mask_errors:
                raise
            logger.warning("mask→polygons failed: %s", exc)

    try:
        session = get_session()
        polygon_labels = _apply_label_aliases(session, polygon_labels)
    except Exception:
        pass
    return polygons_raw, polygon_labels


_polygon_bounds = polygon_bounds
_bounds_match_score = bounds_match_score


def _refine_annotation_polygons_from_mask(
    ann: "ImageAnnotation",
    ann_files: dict,
    rel_path: str,
    class_labels: List[str],
    *,
    dataset_path: str,
    source_labels: Optional[List[str]],
    assignment_labels: Optional[List[str]],
    image_width: int,
    image_height: int,
    image_orientation: int,
    image_raw_size: Optional[Tuple[int, int]],
    min_area: int,
    simplify_factor: float,
) -> "ImageAnnotation":
    """
    Replace saved low-detail polygon geometry with mask-derived geometry when
    a raster mask is available, preserving labels and review metadata.
    """
    if not ann or "IMAGE_MASK" not in (ann_files or {}):
        return ann
    ann.ensure_label_lengths()
    existing_polys = list(ann.polygons or [])
    if not existing_polys:
        return ann

    try:
        mask_polygons_raw, _ = _load_polygons_from_annotation_files(
            ann_files,
            rel_path,
            class_labels,
            dataset_path=dataset_path,
            source_labels=source_labels,
            assignment_labels=assignment_labels,
            image_width=image_width,
            image_height=image_height,
            image_orientation=image_orientation,
            image_raw_size=image_raw_size,
            mask_only=True,
            min_area=min_area,
            simplify_factor=simplify_factor,
        )
    except Exception as exc:
        logger.debug("mask polygon refinement failed for '%s': %s", rel_path, exc)
        return ann

    mask_polys = _polygons_tuples_to_lists(mask_polygons_raw or [])
    if not mask_polys:
        return ann
    existing_points = sum(len(poly or []) for poly in existing_polys)
    mask_points = sum(len(poly or []) for poly in mask_polys)
    if mask_points <= existing_points:
        return ann

    # Refinement may change geometry, but it must never guess polygon identity.
    # A count change means that one saved polygon was split/merged by the mask,
    # so labels and instance metadata cannot be transferred safely.
    if len(mask_polys) != len(existing_polys):
        return ann

    old_bounds = [_polygon_bounds(poly) for poly in existing_polys]
    new_bounds = [_polygon_bounds(poly) for poly in mask_polys]
    scores = [
        [_bounds_match_score(new_bound, old_bound) for old_bound in old_bounds]
        for new_bound in new_bounds
    ]

    # If two saved polygons are similarly plausible for a mask polygon, retain
    # the saved geometry instead of risking a label swap.
    for row in scores:
        ranked = sorted(row, reverse=True)
        if not ranked or ranked[0] < 0.55:
            return ann
        if len(ranked) > 1 and ranked[0] - ranked[1] < 0.08:
            return ann

    candidates = sorted(
        (
            (score, new_idx, old_idx)
            for new_idx, row in enumerate(scores)
            for old_idx, score in enumerate(row)
        ),
        reverse=True,
    )
    matched_old_by_new: Dict[int, int] = {}
    used_old: set[int] = set()
    for score, new_idx, old_idx in candidates:
        if score < 0.55:
            break
        if new_idx in matched_old_by_new or old_idx in used_old:
            continue
        matched_old_by_new[new_idx] = old_idx
        used_old.add(old_idx)

    if len(matched_old_by_new) != len(mask_polys):
        return ann

    def _get(values: List, idx: int, default):
        if idx < len(values):
            return values[idx]
        return default

    polygon_labels: List[str] = []
    polygon_instance_ids: List[int] = []
    polygon_severity: List[str] = []
    polygon_visibility: List[str] = []
    polygon_confidence: List[str] = []
    polygon_repair_condition: List[str] = []
    polygon_crack_type: List[str] = []
    polygon_needs_review: List[bool] = []
    polygon_candidate_classes: List[List[str]] = []
    polygon_review_status: List[str] = []
    polygon_provenance: List[object] = []

    for i, poly in enumerate(mask_polys):
        old_idx = matched_old_by_new[i]
        polygon_provenance.append(_get(list(getattr(ann, "polygon_provenance", []) or []), old_idx, None))
        polygon_labels.append(str(_get(ann.polygon_labels, old_idx, "") or ""))
        polygon_instance_ids.append(int(_get(ann.polygon_instance_ids, old_idx, 0) or 0))
        polygon_severity.append(str(_get(ann.polygon_severity, old_idx, "unknown") or "unknown"))
        polygon_visibility.append(str(_get(ann.polygon_visibility, old_idx, "unknown") or "unknown"))
        polygon_confidence.append(str(_get(ann.polygon_confidence, old_idx, "unknown") or "unknown"))
        polygon_repair_condition.append(str(_get(ann.polygon_repair_condition, old_idx, "unknown") or "unknown"))
        polygon_crack_type.append(str(_get(ann.polygon_crack_type, old_idx, "unknown") or "unknown"))
        polygon_needs_review.append(bool(_get(ann.polygon_needs_review, old_idx, False)))
        raw_candidates = _get(ann.polygon_candidate_classes, old_idx, [])
        polygon_candidate_classes.append(list(raw_candidates or []))
        polygon_review_status.append(
            "reviewed"
            if str(_get(ann.polygon_review_status, old_idx, "not_reviewed") or "").strip().lower() == "reviewed"
            else "not_reviewed"
        )

    ann.polygons = mask_polys
    ann.polygon_labels = polygon_labels
    ann.polygon_instance_ids = polygon_instance_ids
    ann.polygon_severity = polygon_severity
    ann.polygon_visibility = polygon_visibility
    ann.polygon_confidence = polygon_confidence
    ann.polygon_repair_condition = polygon_repair_condition
    ann.polygon_crack_type = polygon_crack_type
    ann.polygon_needs_review = polygon_needs_review
    ann.polygon_candidate_classes = polygon_candidate_classes
    ann.polygon_review_status = polygon_review_status
    ann.polygon_provenance = polygon_provenance
    return _dedupe_annotation_entry(ann)


def _load_from_disk(
    dataset_path: str,
    rel_path: str,
    class_labels: List[str],
    *,
    source_labels: Optional[List[str]] = None,
    assignment_labels: Optional[List[str]] = None,
    image_width: int,
    image_height: int,
    image_orientation: int = 1,
    image_raw_size: Optional[Tuple[int, int]] = None,
    min_area: int = 0,
    simplify_factor: float = 0.0007,
    refine_mask_polygons: bool = False,
    ann_finder: Callable[[str, str], dict] = find_source_annotation_files,
    before_refine: Optional[Callable[["ImageAnnotation", dict], None]] = None,
    instance_id_resolver: Optional[
        Callable[[List, List[str], List, List[str], dict], Optional[Tuple[List[int], List[int]]]]
    ] = None,
) -> "ImageAnnotation":
    """
    Discover and load annotations for a single image using the same priority
    intent as the CTk UI (`SegmentationAnnotator._hydrate_current_annotations_from_disk`):

    - Boxes: YOLO_BBOX > VOC > COCO
    - Polygons: COCO_SEG > YOLO_SEG > VOC_SEG > IMAGE_MASK

    Returns an ImageAnnotation (may be empty if no files are found).
    """
    ann_files: dict = {}
    try:
        ann_files = ann_finder(rel_path, dataset_path)
    except Exception as exc:
        logger.warning("annotation finder raised for '%s': %s", rel_path, exc)

    boxes, box_labels = _load_boxes_from_annotation_files(
        ann_files,
        rel_path,
        class_labels,
        source_labels=source_labels,
        assignment_labels=assignment_labels,
        image_width=image_width,
        image_height=image_height,
    )
    polygons_raw, polygon_labels = _load_polygons_from_annotation_files(
        ann_files,
        rel_path,
        class_labels,
        dataset_path=dataset_path,
        source_labels=source_labels,
        assignment_labels=assignment_labels,
        image_width=image_width,
        image_height=image_height,
        image_orientation=image_orientation,
        image_raw_size=image_raw_size,
        min_area=min_area,
        simplify_factor=simplify_factor,
    )

    restored_ids = (
        instance_id_resolver(boxes, box_labels, polygons_raw, polygon_labels, ann_files)
        if instance_id_resolver is not None
        else None
    )
    ann = _build_annotation_entry(
        boxes,
        box_labels,
        polygons_raw,
        polygon_labels,
        box_instance_ids=restored_ids[0] if restored_ids else None,
        polygon_instance_ids=restored_ids[1] if restored_ids else None,
        # YOLO rounds center, size and contour separately to six decimal places.
        linked_box_rounding=(max(image_width, image_height) * 1.25e-6 + 1e-9
                             if {"YOLO_BBOX", "YOLO_SEG"} <= ann_files.keys()
                             and "COCO_SEG" not in ann_files else None),
    )
    if before_refine is not None:
        # Runs on the saved vector geometry: mask refinement replaces it with
        # traced polygons that sidecar metadata can no longer be matched to,
        # while carrying already-applied attributes over to them.
        before_refine(ann, ann_files)
    if refine_mask_polygons:
        ann = _refine_annotation_polygons_from_mask(
            ann,
            ann_files,
            rel_path,
            class_labels,
            dataset_path=dataset_path,
            source_labels=source_labels,
            assignment_labels=assignment_labels,
            image_width=image_width,
            image_height=image_height,
            image_orientation=image_orientation,
            image_raw_size=image_raw_size,
            min_area=min_area,
            simplify_factor=simplify_factor,
        )
    return ann



def _raster_geometry_kinds(ann_files: dict) -> set:
    """Geometry kinds that _load_from_disk traced from raster files."""
    found = set(ann_files or {})
    if found & {"COCO_SEG", "YOLO_SEG"} or not found & {"VOC_SEG", "IMAGE_MASK"}:
        return set()
    # Without box files, boxes are derived from the traced polygons too.
    return {"polygon"} if found & {"YOLO_BBOX", "VOC", "COCO"} else {"polygon", "bbox"}


def _normalize_review_status_value(raw: str) -> str:
    return "reviewed" if str(raw or "").strip().lower() == "reviewed" else "not_reviewed"


def _normalize_quality_attr_value(raw: object) -> str:
    text = str(raw or "").strip().lower()
    return text if text else "unknown"


def _normalize_candidate_class_list(raw: object) -> List[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[str] = []
    seen = set()
    for item in raw:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _candidate_metadata_paths_for_image(dataset_path: str, rel_path: str) -> List[str]:
    """Return canonical-first metadata paths, then compatible legacy locations."""
    paths: List[str] = []
    if str(rel_path or "").strip():
        for output_dir in resolve_dataset_export_read_dirs(
            dataset_path, rel_path, "output", use_split_dirs=True
        ):
            paths.append(os.path.join(output_dir, "METADATA.json"))
    paths.append(os.path.join(dataset_path, "output", "METADATA.json"))
    dedup: List[str] = []
    seen = set()
    for p in paths:
        norm = os.path.normpath(str(p))
        if norm in seen:
            continue
        seen.add(norm)
        dedup.append(norm)
    return dedup


def _all_metadata_paths(dataset_path: str) -> List[str]:
    """Return known metadata files with centralized output roots first."""
    dataset_root = Path(dataset_path)
    candidates: List[str] = [str(dataset_root / "output" / "METADATA.json")]
    try:
        discovered = list(dataset_root.rglob("METADATA.json"))
        discovered.sort(
            key=lambda path: (
                0
                if path.relative_to(dataset_root).parts
                and path.relative_to(dataset_root).parts[0].lower() == "output"
                else 1,
                path.relative_to(dataset_root).as_posix().lower(),
            )
        )
        candidates.extend(str(path) for path in discovered)
    except Exception:
        pass
    out: List[str] = []
    seen = set()
    for p in candidates:
        norm = os.path.normpath(str(p))
        if norm in seen or not os.path.exists(norm):
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _build_review_metadata_records_index(metadata_path: str) -> Dict[str, List[dict]]:
    with open(metadata_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    index: Dict[str, List[dict]] = {}
    for record in payload.get("annotations", []) or []:
        key = str(record.get("image_id", "")).replace("\\", "/")
        index.setdefault(key, []).append(record)
    return index


def _load_review_metadata_records(
    dataset_path: str, rel_path: str, *, read_cache=None
) -> Tuple[List[dict], List[dict]]:
    """Return (box_records, polygon_records) for one image from its METADATA sidecar."""
    annotations: List[dict] = []
    image_key = rel_path.replace("\\", "/")
    for metadata_path in _candidate_metadata_paths_for_image(dataset_path, rel_path):
        if not os.path.exists(metadata_path):
            continue
        try:
            if read_cache is not None:
                index = read_cache.documents.read(
                    metadata_path, "metadata-records",
                    lambda: _build_review_metadata_records_index(metadata_path),
                )
                matching = index.get(image_key, [])
            else:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                matching = [
                    record for record in list(payload.get("annotations", []) or [])
                    if str(record.get("image_id", "")).replace("\\", "/") == image_key
                ]
        except Exception as exc:
            logger.warning("Failed to read metadata overlay '%s': %s", metadata_path, exc)
            continue
        if matching:
            annotations.extend(matching)
            break
    box_records: List[dict] = []
    polygon_records: List[dict] = []
    for record in annotations:
        fmt = str(record.get("annotation_format", "")).strip().lower()
        if fmt == "bbox":
            box_records.append(record)
        elif fmt in {"instance_mask", "polygon"}:
            polygon_records.append(record)
    return box_records, polygon_records


def _restore_instance_ids_from_metadata(
    dataset_path: str,
    rel_path: str,
    boxes: List,
    box_labels: List[str],
    polygons: List,
    polygon_labels: List[str],
    raster_kinds: Collection[str] = (),
    records: Optional[Tuple[List[dict], List[dict]]] = None,
) -> Optional[Tuple[List[int], List[int]]]:
    """Recover saved instance ids for shapes loaded from disk formats.

    Disk formats do not store instance ids, so multi-part instances and
    box/polygon links are lost on load. Shapes matched to sidecar records by
    geometry take the recorded id; unmatched shapes get fresh ids above every
    recorded id. Returns None when the sidecar has no usable ids.
    ``records`` reuses sidecar records already loaded for this image.
    """
    box_records, polygon_records = records if records is not None else _load_review_metadata_records(dataset_path, rel_path)
    if not box_records and not polygon_records:
        return None

    def _record_id(record: dict) -> int:
        try:
            value = int(record.get("instance_id") or 0)
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    recorded_ids = [_record_id(r) for r in box_records + polygon_records]
    if not any(recorded_ids):
        return None
    image_key = rel_path.replace("\\", "/")
    source_dataset_id = default_source_dataset_id(dataset_path)

    def _matched_ids(kind: str, geometries: List, labels: List[str], records: List[dict]) -> Dict[int, int]:
        if not geometries or not records:
            return {}
        result = match_review_metadata(
            kind=kind,
            geometries=list(geometries),
            labels=list(labels),
            instance_ids=[],
            records=records,
            source_dataset_id=source_dataset_id,
            image_id=image_key,
        )
        matches = dict(result.matches)
        if kind in raster_kinds:
            matches.update(
                match_raster_metadata(
                    kind=kind, geometries=list(geometries), labels=list(labels), records=records, result=result
                )
            )
        return {target: _record_id(records[record]) for target, record in matches.items()}

    next_id = max(recorded_ids) + 1

    def _assign(count: int, matched: Dict[int, int]) -> List[int]:
        nonlocal next_id
        out: List[int] = []
        for index in range(count):
            restored = matched.get(index, 0)
            if restored > 0:
                out.append(restored)
            else:
                out.append(next_id)
                next_id += 1
        return out

    box_ids = _assign(len(boxes), _matched_ids("bbox", boxes, box_labels, box_records))
    polygon_ids = _assign(len(polygons), _matched_ids("polygon", polygons, polygon_labels, polygon_records))
    return box_ids, polygon_ids


def _apply_review_metadata_overlay(
    ann: "ImageAnnotation",
    dataset_path: str,
    rel_path: str,
    match_instance_ids: bool = True,
    raster_kinds: Collection[str] = (),
    records: Optional[Tuple[List[dict], List[dict]]] = None,
) -> None:
    """
    Overlay review fields from split-aware METADATA sidecars onto an annotation entry.

    This allows review metadata to survive restarts even when base formats
    (YOLO/COCO/VOC/masks) do not carry review attributes.

    Pass ``match_instance_ids=False`` when the entry's instance ids were
    assigned positionally by the loader: they can coincide with unrelated
    persisted ids and pair records with the wrong shapes.

    ``raster_kinds`` ("bbox"/"polygon") marks geometry traced from raster
    files (VOC segmentation or image masks); shapes of those kinds that the
    geometry matcher cannot pair get a conservative bounds-based fallback.
    Matched shapes without a label take the record's canonical label.
    ``records`` reuses sidecar records already loaded for this image.
    """
    image_key = rel_path.replace("\\", "/")
    box_records, polygon_records = records if records is not None else _load_review_metadata_records(dataset_path, rel_path)
    if not box_records and not polygon_records:
        return

    def _needs_review(record: dict) -> bool:
        return bool(record.get("needs_review", False))

    ann.ensure_label_lengths()
    source_dataset_id = default_source_dataset_id(dataset_path)
    box_result = match_review_metadata(
        kind="bbox",
        geometries=list(ann.boxes or []),
        labels=list(ann.labels or []),
        instance_ids=list(ann.box_instance_ids or []) if match_instance_ids else [],
        records=box_records,
        source_dataset_id=source_dataset_id,
        image_id=image_key,
    )
    polygon_result = match_review_metadata(
        kind="polygon",
        geometries=list(ann.polygons or []),
        labels=list(ann.polygon_labels or []),
        instance_ids=list(ann.polygon_instance_ids or []) if match_instance_ids else [],
        records=polygon_records,
        source_dataset_id=source_dataset_id,
        image_id=image_key,
    )

    box_matches = dict(box_result.matches)
    if "bbox" in raster_kinds:
        box_matches.update(
            match_raster_metadata(
                kind="bbox",
                geometries=list(ann.boxes or []),
                labels=list(ann.labels or []),
                records=box_records,
                result=box_result,
            )
        )
    polygon_matches = dict(polygon_result.matches)
    if "polygon" in raster_kinds:
        polygon_matches.update(
            match_raster_metadata(
                kind="polygon",
                geometries=list(ann.polygons or []),
                labels=list(ann.polygon_labels or []),
                records=polygon_records,
                result=polygon_result,
            )
        )

    # Shapes traced from binary/instance masks carry no class; a matched
    # record supplies it. Existing labels are never changed.
    for labels, matches, records in (
        (ann.labels, box_matches, box_records),
        (ann.polygon_labels, polygon_matches, polygon_records),
    ):
        for i, record_index in matches.items():
            if i < len(labels) and not str(labels[i] or "").strip():
                labels[i] = str(records[record_index].get("canonical_label") or "").strip()

    for i, record_index in box_matches.items():
        record = box_records[record_index]
        ann.box_severity[i] = _normalize_quality_attr_value(record.get("severity", ann.box_severity[i]))
        ann.box_visibility[i] = _normalize_quality_attr_value(record.get("visibility", ann.box_visibility[i]))
        ann.box_confidence[i] = _normalize_quality_attr_value(record.get("confidence", ann.box_confidence[i]))
        ann.box_repair_condition[i] = _normalize_quality_attr_value(
            record.get("repair_condition", ann.box_repair_condition[i])
        )
        ann.box_crack_type[i] = _normalize_quality_attr_value(record.get("crack_type", ann.box_crack_type[i]))
        if "needs_review" in record:
            ann.box_needs_review[i] = _needs_review(record)
        if "review_status" in record:
            ann.box_review_status[i] = _normalize_review_status_value(record.get("review_status"))
        if "candidate_classes" in record:
            ann.box_candidate_classes[i] = _normalize_candidate_class_list(record.get("candidate_classes"))
        if isinstance(record.get("provenance"), dict):
            ann.box_provenance[i] = provenance_from_value(record.get("provenance"))

    for i, record_index in polygon_matches.items():
        record = polygon_records[record_index]
        ann.polygon_severity[i] = _normalize_quality_attr_value(record.get("severity", ann.polygon_severity[i]))
        ann.polygon_visibility[i] = _normalize_quality_attr_value(record.get("visibility", ann.polygon_visibility[i]))
        ann.polygon_confidence[i] = _normalize_quality_attr_value(record.get("confidence", ann.polygon_confidence[i]))
        ann.polygon_repair_condition[i] = _normalize_quality_attr_value(
            record.get("repair_condition", ann.polygon_repair_condition[i])
        )
        ann.polygon_crack_type[i] = _normalize_quality_attr_value(record.get("crack_type", ann.polygon_crack_type[i]))
        if "needs_review" in record:
            ann.polygon_needs_review[i] = _needs_review(record)
        if "review_status" in record:
            ann.polygon_review_status[i] = _normalize_review_status_value(record.get("review_status"))
        if "candidate_classes" in record:
            ann.polygon_candidate_classes[i] = _normalize_candidate_class_list(record.get("candidate_classes"))
        if isinstance(record.get("provenance"), dict):
            ann.polygon_provenance[i] = provenance_from_value(record.get("provenance"))

    for kind, result, matches, records in (
        ("bbox", box_result, box_matches, box_records),
        ("polygon", polygon_result, polygon_matches, polygon_records),
    ):
        unmatched_targets = len(ann.boxes if kind == "bbox" else ann.polygons) - len(matches)
        unmatched_records = len(records) - len(matches)
        ambiguous = len(set(result.ambiguous_targets) - set(matches))
        if unmatched_targets or unmatched_records or ambiguous:
            logger.warning(
                "Review metadata overlay incomplete for '%s' (%s): "
                "%d current unmatched, %d sidecar unmatched, %d ambiguous current",
                image_key,
                kind,
                unmatched_targets,
                unmatched_records,
                ambiguous,
            )

    ann.ensure_label_lengths()


def _summarize_review_for_entry(ann: "ImageAnnotation") -> dict:
    ann.ensure_label_lengths()
    labels = set()
    severities = set()
    confidences = set()
    has_needs_review = False
    has_unresolved = False
    has_reviewed = False

    for i, label in enumerate(list(ann.labels or [])):
        lbl = str(label or "").strip()
        try:
            lbl = _resolve_label_alias(get_session(), lbl)
        except Exception:
            pass
        if lbl:
            labels.add(lbl)
        severities.add(str((ann.box_severity[i] if i < len(ann.box_severity) else "unknown") or "unknown").strip() or "unknown")
        confidences.add(str((ann.box_confidence[i] if i < len(ann.box_confidence) else "unknown") or "unknown").strip() or "unknown")
        needs_review = bool(ann.box_needs_review[i] if i < len(ann.box_needs_review) else False)
        status = _normalize_review_status_value(ann.box_review_status[i] if i < len(ann.box_review_status) else "not_reviewed")
        has_needs_review = has_needs_review or needs_review
        has_unresolved = has_unresolved or (needs_review and status != "reviewed")
        has_reviewed = has_reviewed or (status == "reviewed")

    for i, label in enumerate(list(ann.polygon_labels or [])):
        lbl = str(label or "").strip()
        try:
            lbl = _resolve_label_alias(get_session(), lbl)
        except Exception:
            pass
        if lbl:
            labels.add(lbl)
        severities.add(str((ann.polygon_severity[i] if i < len(ann.polygon_severity) else "unknown") or "unknown").strip() or "unknown")
        confidences.add(str((ann.polygon_confidence[i] if i < len(ann.polygon_confidence) else "unknown") or "unknown").strip() or "unknown")
        needs_review = bool(ann.polygon_needs_review[i] if i < len(ann.polygon_needs_review) else False)
        status = _normalize_review_status_value(ann.polygon_review_status[i] if i < len(ann.polygon_review_status) else "not_reviewed")
        has_needs_review = has_needs_review or needs_review
        has_unresolved = has_unresolved or (needs_review and status != "reviewed")
        has_reviewed = has_reviewed or (status == "reviewed")

    return {
        "labels": sorted(labels),
        "severities": sorted(severities),
        "confidences": sorted(confidences),
        "has_needs_review": has_needs_review,
        "has_unresolved_review": has_unresolved,
        "has_reviewed": has_reviewed,
    }


def _load_metadata_review_index(dataset_path: str) -> Dict[str, dict]:
    summaries: Dict[str, dict] = {}
    selected_sources: Dict[str, str] = {}
    for metadata_path in _all_metadata_paths(dataset_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning("Failed to read metadata review index '%s': %s", metadata_path, exc)
            continue

        for record in list(payload.get("annotations", []) or []):
            image_id = str(record.get("image_id", "")).replace("\\", "/").strip()
            if not image_id:
                continue
            selected_source = selected_sources.setdefault(image_id, metadata_path)
            if selected_source != metadata_path:
                continue
            item = summaries.setdefault(
                image_id,
                {
                    "labels": set(),
                    "severities": set(),
                    "confidences": set(),
                    "has_needs_review": False,
                    "has_unresolved_review": False,
                    "has_reviewed": False,
                },
            )
            label = str(record.get("canonical_label", "")).strip()
            try:
                label = _resolve_label_alias(get_session(), label)
            except Exception:
                pass
            if label:
                item["labels"].add(label)
            item["severities"].add(str(record.get("severity", "unknown") or "unknown").strip() or "unknown")
            item["confidences"].add(str(record.get("confidence", "unknown") or "unknown").strip() or "unknown")
            needs_review = bool(record.get("needs_review", False))
            status = _normalize_review_status_value(record.get("review_status", "not_reviewed"))
            item["has_needs_review"] = bool(item["has_needs_review"] or needs_review)
            item["has_unresolved_review"] = bool(item["has_unresolved_review"] or (needs_review and status != "reviewed"))
            item["has_reviewed"] = bool(item["has_reviewed"] or status == "reviewed")

    out: Dict[str, dict] = {}
    for key, item in summaries.items():
        out[key] = {
            "labels": sorted(item["labels"]),
            "severities": sorted(item["severities"]),
            "confidences": sorted(item["confidences"]),
            "has_needs_review": bool(item["has_needs_review"]),
            "has_unresolved_review": bool(item["has_unresolved_review"]),
            "has_reviewed": bool(item["has_reviewed"]),
        }
    return out


def _annotation_to_response(ann: "ImageAnnotation") -> AnnotationData:
    """Serialise an ImageAnnotation into the API response model."""
    boxes = [[float(v) for v in b] for b in (ann.boxes or [])]
    box_labels = list(ann.labels or [])

    # Polygons stored in state are already [[x, y], ...] per polygon
    polygons = []
    for poly in ann.polygons or []:
        pts = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([float(pt[0]), float(pt[1])])
        if pts:
            polygons.append(pts)

    polygon_labels = list(ann.polygon_labels or [])
    try:
        session = get_session()
        box_labels = _apply_label_aliases(session, box_labels)
        polygon_labels = _apply_label_aliases(session, polygon_labels)
    except Exception:
        pass
    box_instance_ids = list(getattr(ann, "box_instance_ids", []) or [])
    polygon_instance_ids = list(getattr(ann, "polygon_instance_ids", []) or [])
    box_severity = list(getattr(ann, "box_severity", []) or [])
    box_visibility = list(getattr(ann, "box_visibility", []) or [])
    box_confidence = list(getattr(ann, "box_confidence", []) or [])
    box_repair_condition = list(getattr(ann, "box_repair_condition", []) or [])
    box_crack_type = list(getattr(ann, "box_crack_type", []) or [])
    box_needs_review = [bool(v) for v in list(getattr(ann, "box_needs_review", []) or [])]
    box_candidate_classes = list(getattr(ann, "box_candidate_classes", []) or [])
    box_review_status = list(getattr(ann, "box_review_status", []) or [])
    box_provenance = list(getattr(ann, "box_provenance", []) or [])
    polygon_severity = list(getattr(ann, "polygon_severity", []) or [])
    polygon_visibility = list(getattr(ann, "polygon_visibility", []) or [])
    polygon_confidence = list(getattr(ann, "polygon_confidence", []) or [])
    polygon_repair_condition = list(getattr(ann, "polygon_repair_condition", []) or [])
    polygon_crack_type = list(getattr(ann, "polygon_crack_type", []) or [])
    polygon_needs_review = [bool(v) for v in list(getattr(ann, "polygon_needs_review", []) or [])]
    polygon_candidate_classes = list(getattr(ann, "polygon_candidate_classes", []) or [])
    polygon_review_status = list(getattr(ann, "polygon_review_status", []) or [])
    polygon_provenance = list(getattr(ann, "polygon_provenance", []) or [])

    # Trim label lists to match
    box_labels = box_labels[: len(boxes)]
    while len(box_labels) < len(boxes):
        box_labels.append("")
    box_instance_ids = box_instance_ids[: len(boxes)]
    while len(box_instance_ids) < len(boxes):
        box_instance_ids.append(0)
    box_severity = box_severity[: len(boxes)]
    while len(box_severity) < len(boxes):
        box_severity.append("unknown")
    box_visibility = box_visibility[: len(boxes)]
    while len(box_visibility) < len(boxes):
        box_visibility.append("unknown")
    box_confidence = box_confidence[: len(boxes)]
    while len(box_confidence) < len(boxes):
        box_confidence.append("unknown")
    box_repair_condition = box_repair_condition[: len(boxes)]
    while len(box_repair_condition) < len(boxes):
        box_repair_condition.append("unknown")
    box_crack_type = box_crack_type[: len(boxes)]
    while len(box_crack_type) < len(boxes):
        box_crack_type.append("unknown")
    box_needs_review = box_needs_review[: len(boxes)]
    while len(box_needs_review) < len(boxes):
        box_needs_review.append(False)
    normalized_box_candidates: List[List[str]] = []
    for raw in box_candidate_classes[: len(boxes)]:
        if isinstance(raw, (list, tuple)):
            normalized_box_candidates.append([str(v).strip() for v in raw if str(v).strip()])
        else:
            normalized_box_candidates.append([])
    while len(normalized_box_candidates) < len(boxes):
        normalized_box_candidates.append([])
    box_candidate_classes = normalized_box_candidates
    box_review_status = box_review_status[: len(boxes)]
    box_review_status = [
        "reviewed" if str(v or "").strip().lower() == "reviewed" else "not_reviewed"
        for v in box_review_status
    ]
    while len(box_review_status) < len(boxes):
        box_review_status.append("not_reviewed")
    box_provenance = provenance_list(box_provenance, len(boxes))

    polygon_labels = polygon_labels[: len(polygons)]
    while len(polygon_labels) < len(polygons):
        polygon_labels.append("")
    polygon_instance_ids = polygon_instance_ids[: len(polygons)]
    while len(polygon_instance_ids) < len(polygons):
        polygon_instance_ids.append(0)
    polygon_severity = polygon_severity[: len(polygons)]
    while len(polygon_severity) < len(polygons):
        polygon_severity.append("unknown")
    polygon_visibility = polygon_visibility[: len(polygons)]
    while len(polygon_visibility) < len(polygons):
        polygon_visibility.append("unknown")
    polygon_confidence = polygon_confidence[: len(polygons)]
    while len(polygon_confidence) < len(polygons):
        polygon_confidence.append("unknown")
    polygon_repair_condition = polygon_repair_condition[: len(polygons)]
    while len(polygon_repair_condition) < len(polygons):
        polygon_repair_condition.append("unknown")
    polygon_crack_type = polygon_crack_type[: len(polygons)]
    while len(polygon_crack_type) < len(polygons):
        polygon_crack_type.append("unknown")
    polygon_needs_review = polygon_needs_review[: len(polygons)]
    while len(polygon_needs_review) < len(polygons):
        polygon_needs_review.append(False)
    normalized_polygon_candidates: List[List[str]] = []
    for raw in polygon_candidate_classes[: len(polygons)]:
        if isinstance(raw, (list, tuple)):
            normalized_polygon_candidates.append([str(v).strip() for v in raw if str(v).strip()])
        else:
            normalized_polygon_candidates.append([])
    while len(normalized_polygon_candidates) < len(polygons):
        normalized_polygon_candidates.append([])
    polygon_candidate_classes = normalized_polygon_candidates
    polygon_review_status = polygon_review_status[: len(polygons)]
    polygon_review_status = [
        "reviewed" if str(v or "").strip().lower() == "reviewed" else "not_reviewed"
        for v in polygon_review_status
    ]
    while len(polygon_review_status) < len(polygons):
        polygon_review_status.append("not_reviewed")
    polygon_provenance = provenance_list(polygon_provenance, len(polygons))

    return AnnotationData(
        boxes=boxes,
        box_labels=box_labels,
        box_instance_ids=box_instance_ids,
        box_severity=box_severity,
        box_visibility=box_visibility,
        box_confidence=box_confidence,
        box_repair_condition=box_repair_condition,
        box_crack_type=box_crack_type,
        box_needs_review=box_needs_review,
        box_candidate_classes=box_candidate_classes,
        box_review_status=box_review_status,
        box_provenance=[p.to_dict() if hasattr(p, "to_dict") else p for p in box_provenance],
        polygons=polygons,
        polygon_labels=polygon_labels,
        polygon_instance_ids=polygon_instance_ids,
        polygon_severity=polygon_severity,
        polygon_visibility=polygon_visibility,
        polygon_confidence=polygon_confidence,
        polygon_repair_condition=polygon_repair_condition,
        polygon_crack_type=polygon_crack_type,
        polygon_needs_review=polygon_needs_review,
        polygon_candidate_classes=polygon_candidate_classes,
        polygon_review_status=polygon_review_status,
        polygon_provenance=[p.to_dict() if hasattr(p, "to_dict") else p for p in polygon_provenance],
    )


def _parse_save_formats(formats: Optional[List[str]]) -> dict:
    """Map save-time format strings to sync_dataset_exports boolean flags."""
    flags = {
        "export_yolo_bbox": False,
        "export_yolo_seg": False,
        "export_coco": False,
        "export_voc_bbox": False,
        "export_voc_seg": False,
        "export_mask_binary": False,
        "export_mask_multiclass": False,
        "export_mask_instance": False,
        "export_mask_instance_rgb": False,
        "export_metadata_json": True,
    }

    requested = list(formats or [])
    for fmt in requested:
        key = str(fmt).strip().lower()
        if key == "yolo_bbox":
            flags["export_yolo_bbox"] = True
        elif key == "yolo_seg":
            flags["export_yolo_seg"] = True
        elif key == "yolo":
            flags["export_yolo_bbox"] = True
            flags["export_yolo_seg"] = True
        elif key == "coco":
            flags["export_coco"] = True
        elif key == "voc_bbox":
            flags["export_voc_bbox"] = True
        elif key == "voc_seg":
            flags["export_voc_seg"] = True
        elif key == "voc":
            # Backward-compatible alias: enable both VOC outputs.
            flags["export_voc_bbox"] = True
            flags["export_voc_seg"] = True
        elif key == "mask_binary":
            flags["export_mask_binary"] = True
        elif key == "mask_multiclass":
            flags["export_mask_multiclass"] = True
        elif key == "mask_instance":
            flags["export_mask_instance"] = True
        elif key in ("mask_rgb", "mask_instance_rgb"):
            flags["export_mask_instance_rgb"] = True
        elif key == "metadata_json":
            flags["export_metadata_json"] = True

    return flags


def _accumulate_class_counts(ann: "ImageAnnotation", counts: Dict[str, int]) -> None:
    """Increment per-label totals from one annotation entry (boxes + polygons)."""
    labels = list(ann.labels or []) + list(ann.polygon_labels or [])
    session = get_session()
    for raw in labels:
        label = _resolve_label_alias(session, str(raw or "").strip())
        if not label:
            continue
        counts[label] = counts.get(label, 0) + 1


def _accumulate_label_values(labels: List[str], counts: Dict[str, int]) -> None:
    """Increment per-label totals from a plain string-label list."""
    session = get_session()
    for raw in labels:
        label = _resolve_label_alias(session, str(raw or "").strip())
        if not label:
            continue
        counts[label] = counts.get(label, 0) + 1


def _map_yolo_label_token(token: str, class_labels: List[str]) -> str:
    """Map YOLO class token to a human label using current session labels when possible."""
    text = str(token or "").strip()
    if not text:
        return ""
    try:
        class_id = int(float(text))
        if 0 <= class_id < len(class_labels):
            mapped = str(class_labels[class_id] or "").strip()
            if mapped:
                return mapped
    except Exception:
        pass
    return text


def _extract_yolo_labels(
    txt_path: str,
    class_labels: List[str],
    *,
    for_polygons: bool,
) -> List[str]:
    labels: List[str] = []
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                is_box = len(parts) == 5
                is_poly = len(parts) > 5
                if for_polygons and not is_poly:
                    continue
                if not for_polygons and not is_box:
                    continue
                mapped = _map_yolo_label_token(parts[0], class_labels)
                if mapped:
                    labels.append(mapped)
    except Exception as exc:
        logger.debug("yolo label extraction failed for '%s': %s", txt_path, exc)
    return labels


def _extract_voc_labels(xml_path: str, *, for_polygons: bool) -> List[str]:
    labels: List[str] = []
    try:
        root = ET.parse(xml_path).getroot()
        for obj in root.findall("object"):
            has_box = obj.find("bndbox") is not None
            has_poly = obj.find("polygon") is not None
            if for_polygons and not has_poly:
                continue
            if not for_polygons and not has_box:
                continue
            name = str(obj.findtext("name", "") or "").strip()
            if name:
                labels.append(name)
    except Exception as exc:
        logger.debug("voc label extraction failed for '%s': %s", xml_path, exc)
    return labels


def _build_coco_cache(coco_path: str, coco_cache: Dict[str, dict]) -> Optional[dict]:
    cached = coco_cache.get(coco_path)
    if cached is not None:
        return cached

    try:
        with open(coco_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        categories = {
            int(cat.get("id")): str(cat.get("name") or "").strip()
            for cat in (data.get("categories") or [])
            if cat.get("id") is not None
        }

        image_keys: Dict[str, set] = {}
        for img in data.get("images") or []:
            image_id = img.get("id")
            if image_id is None:
                continue
            file_name = str(img.get("file_name") or "").replace("\\", "/").strip()
            if not file_name:
                continue
            base = os.path.basename(file_name)
            stem = os.path.splitext(base)[0]
            for key in (file_name, base, stem):
                image_keys.setdefault(key, set()).add(int(image_id))

        labels_by_image: Dict[int, Dict[str, List[str]]] = {}
        for ann in data.get("annotations") or []:
            image_id = ann.get("image_id")
            if image_id is None:
                continue

            raw_name = categories.get(int(ann.get("category_id", -1)))
            label = str(raw_name or ann.get("category_id") or "").strip()
            if not label:
                continue

            bucket = labels_by_image.setdefault(int(image_id), {"boxes": [], "polygons": []})
            bbox = ann.get("bbox")
            seg = ann.get("segmentation")
            has_bbox = isinstance(bbox, list) and len(bbox) >= 4
            has_seg = (isinstance(seg, list) and len(seg) > 0) or (isinstance(seg, dict) and bool(seg))

            if has_bbox:
                bucket["boxes"].append(label)
            if has_seg:
                bucket["polygons"].append(label)

        cached = {"image_keys": image_keys, "labels_by_image": labels_by_image}
        coco_cache[coco_path] = cached
        return cached
    except Exception as exc:
        logger.debug("coco label extraction failed for '%s': %s", coco_path, exc)
        coco_cache[coco_path] = None
        return None


def _extract_coco_labels(
    coco_path: str,
    rel_path: str,
    *,
    for_polygons: bool,
    coco_cache: Dict[str, dict],
) -> List[str]:
    cache_entry = _build_coco_cache(coco_path, coco_cache)
    if not cache_entry:
        return []

    rel_norm = rel_path.replace("\\", "/")
    base = os.path.basename(rel_norm)
    stem = os.path.splitext(base)[0]
    image_keys = cache_entry["image_keys"]
    labels_by_image = cache_entry["labels_by_image"]

    image_ids = set(image_keys.get(rel_norm, set()))
    if not image_ids:
        image_ids |= set(image_keys.get(base, set()))
        image_ids |= set(image_keys.get(stem, set()))

    out: List[str] = []
    field = "polygons" if for_polygons else "boxes"
    for image_id in image_ids:
        bucket = labels_by_image.get(int(image_id), {})
        out.extend(bucket.get(field, []))
    return out


def _extract_labels_from_disk_for_image(
    dataset_path: str,
    rel_path: str,
    source_labels: List[str],
    assignment_labels: List[str],
    coco_cache: Dict[str, dict],
) -> Tuple[List[str], List[str]]:
    """
    Extract labels for one image using the same format-precedence idea as _load_from_disk,
    but without opening image pixels.
    """
    boxes: List[str] = []
    polygons: List[str] = []

    # Merge sources with output precedence so refined/re-annotated files win.
    root_files = find_source_annotation_files(rel_path, dataset_path)
    output_files = find_output_annotation_files(rel_path, dataset_path)
    ann_files: Dict[str, Tuple[str, str]] = dict(root_files)
    ann_files.update(output_files)

    # Box precedence: YOLO_BBOX > VOC > COCO
    if "YOLO_BBOX" in ann_files:
        yolo_path, yolo_source = ann_files["YOLO_BBOX"]
        labels = _labels_for_annotation_source(
            yolo_source,
            source_labels=source_labels,
            assignment_labels=assignment_labels,
            fallback_labels=source_labels or assignment_labels,
        )
        boxes = _extract_yolo_labels(yolo_path, labels, for_polygons=False)
    elif "VOC" in ann_files:
        boxes = _extract_voc_labels(ann_files["VOC"][0], for_polygons=False)
    elif "COCO" in ann_files:
        boxes = _extract_coco_labels(
            ann_files["COCO"][0],
            rel_path,
            for_polygons=False,
            coco_cache=coco_cache,
        )

    # Polygon precedence: COCO_SEG > YOLO_SEG > VOC_SEG > IMAGE_MASK
    if "COCO_SEG" in ann_files:
        polygons = _extract_coco_labels(
            ann_files["COCO_SEG"][0],
            rel_path,
            for_polygons=True,
            coco_cache=coco_cache,
        )
    elif "YOLO_SEG" in ann_files:
        yolo_path, yolo_source = ann_files["YOLO_SEG"]
        labels = _labels_for_annotation_source(
            yolo_source,
            source_labels=source_labels,
            assignment_labels=assignment_labels,
            fallback_labels=source_labels or assignment_labels,
        )
        polygons = _extract_yolo_labels(yolo_path, labels, for_polygons=True)
    elif "VOC_SEG" in ann_files and "VOC" in ann_files:
        polygons = _extract_voc_labels(ann_files["VOC"][0], for_polygons=True)

    try:
        session = get_session()
        boxes = _apply_label_aliases(session, boxes)
        polygons = _apply_label_aliases(session, polygons)
    except Exception:
        pass
    return boxes, polygons


# ---------------------------------------------------------------------------
# GET /api/annotations/class-counts
# ---------------------------------------------------------------------------


@router.get("/api/annotations/class-counts")
def get_class_counts() -> dict:
    """
    Return per-class saved annotation counts across the loaded dataset.

    Notes:
    - Counts use one canonical geometry source per image:
      prefer polygon labels when present, otherwise box labels.
      This avoids double-counting the same object when both bbox and
      segmentation exports exist for the same annotations.
    - Data comes from annotation files on disk (persisted state), not unsaved edits.
    - Labels configured in the current session are always included with zero values.
    """
    if not _LOADER_OK or not _STATE_OK:
        raise HTTPException(
            status_code=500, detail="Required core modules are not importable."
        )

    session = _require_session()
    dataset_path = str(session.dataset_path)

    cached_payload = session.get_class_counts_cache()
    if cached_payload is not None:
        return cached_payload

    configured_labels: List[str] = []
    configured_set = set()
    for raw in session.labels or []:
        label = str(raw or "").strip()
        if not label or label in configured_set:
            continue
        configured_set.add(label)
        configured_labels.append(label)

    counts: Dict[str, int] = {label: 0 for label in configured_labels}
    coco_cache: Dict[str, dict] = {}
    source_map = _source_label_map(session)
    assignment_map = _assignment_label_map(session)
    for rel_path in session.images or []:
        try:
            # Keep parity with Analytics page: count only persisted annotations on disk.
            box_labels, polygon_labels = _extract_labels_from_disk_for_image(
                dataset_path=dataset_path,
                rel_path=rel_path,
                source_labels=source_map,
                assignment_labels=assignment_map,
                coco_cache=coco_cache,
            )
            # Canonical per-image count source with empty-label guard:
            # prefer polygons only when they carry at least one non-empty label,
            # otherwise fall back to boxes. This avoids hiding valid box labels
            # when polygon labels exist but are blank.
            has_poly_labels = any(str(v or "").strip() for v in (polygon_labels or []))
            has_box_labels = any(str(v or "").strip() for v in (box_labels or []))
            if has_poly_labels:
                preferred_labels = polygon_labels
            elif has_box_labels:
                preferred_labels = box_labels
            else:
                preferred_labels = polygon_labels if len(polygon_labels) > 0 else box_labels
            _accumulate_label_values(preferred_labels, counts)
        except Exception as exc:
            logger.warning("class-count scan failed for '%s': %s", rel_path, exc)

    extra_labels = sorted(label for label in counts.keys() if label not in configured_set)
    ordered = configured_labels + extra_labels

    items = [{"label": label, "count": int(counts.get(label, 0))} for label in ordered]

    payload = {
        "counts": items,
        "total": int(sum(item["count"] for item in items)),
    }
    session.set_class_counts_cache(payload)
    return payload


@router.get("/api/annotations/review-index")
def get_review_index(refresh: bool = False) -> dict:
    """
    Return per-image review summary used by frontend image filters.

    Source priority:
    1) In-memory annotations (latest edits in current session)
    2) On-disk annotations (output folder first, then root dataset)
    3) split-aware output/METADATA.json sidecars (persisted review metadata)
    """
    if not _STATE_OK:
        raise HTTPException(status_code=500, detail="core.state.app is not importable.")
    session = _require_session()
    with session._lock:
        if refresh:
            # An explicit refresh must never return cached annotation summaries or tokens.
            session.invalidate_class_counts()
        cached_payload = session.get_review_index_cache()
        if cached_payload is not None:
            return cached_payload
        snapshot = copy(session)
    payload = _build_review_index(snapshot)
    with session._lock:
        require_current(session, snapshot)
        session.set_review_index_cache(payload)
    return payload


def _build_review_index(session) -> dict:
    dataset_path = str(session.dataset_path)
    source_map = _source_label_map(session)
    assignment_map = _assignment_label_map(session)
    metadata_summary = _load_metadata_review_index(dataset_path)
    coco_cache: Dict[str, dict] = {}
    app_state = session.app_state
    out_images: List[dict] = []
    unresolved_images = 0

    for image_id, rel_path in enumerate(session.images or []):
        rel_norm = rel_path.replace("\\", "/")
        abs_path = _abs_path(session, rel_path)
        base_summary = metadata_summary.get(
            rel_norm,
            {
                "labels": [],
                "severities": [],
                "confidences": [],
                "has_needs_review": False,
                "has_unresolved_review": False,
                "has_reviewed": False,
            },
        )
        # Copy so per-image mutations never leak into shared metadata map.
        summary = {
            "labels": list(base_summary.get("labels", []) or []),
            "severities": list(base_summary.get("severities", []) or []),
            "confidences": list(base_summary.get("confidences", []) or []),
            "has_needs_review": bool(base_summary.get("has_needs_review", False)),
            "has_unresolved_review": bool(base_summary.get("has_unresolved_review", False)),
            "has_reviewed": bool(base_summary.get("has_reviewed", False)),
        }
        entry = app_state.annotations.get(abs_path) if app_state is not None else None
        entry_has_shapes = bool(
            entry is not None
            and (list(getattr(entry, "boxes", []) or []) or list(getattr(entry, "polygons", []) or []))
        )
        cleared = entry is not None and abs_path in session.review_cleared
        if entry_has_shapes or cleared:
            summary = _summarize_review_for_entry(entry)

        summary_has_content = bool(
            list(summary.get("labels", []) or [])
            or list(summary.get("severities", []) or [])
            or list(summary.get("confidences", []) or [])
            or summary.get("has_needs_review", False)
            or summary.get("has_unresolved_review", False)
            or summary.get("has_reviewed", False)
        )
        if _LOADER_OK and not cleared and not entry_has_shapes and not summary_has_content:
            # Fast path for filtering: extract labels only (no image-open, no
            # full geometry decode). Review attrs come from metadata sidecars.
            box_labels, polygon_labels = _extract_labels_from_disk_for_image(
                dataset_path=dataset_path,
                rel_path=rel_path,
                source_labels=source_map,
                assignment_labels=assignment_map,
                coco_cache=coco_cache,
            )
            has_poly_labels = any(str(v or "").strip() for v in (polygon_labels or []))
            has_box_labels = any(str(v or "").strip() for v in (box_labels or []))
            if has_poly_labels:
                preferred_labels = list(polygon_labels or [])
            elif has_box_labels:
                preferred_labels = list(box_labels or [])
            else:
                preferred_labels = list(polygon_labels or []) if len(polygon_labels) > 0 else list(box_labels or [])
            if preferred_labels:
                summary["labels"] = sorted(
                    set(list(summary.get("labels", []) or []))
                    | set([str(v or "").strip() for v in preferred_labels if str(v or "").strip()])
                )

        if summary.get("has_unresolved_review"):
            unresolved_images += 1
        out_images.append(
            {
                "image_id": image_id,
                "review_token": image_token(session, image_id),
                "rel_path": rel_norm,
                "labels": list(summary.get("labels", []) or []),
                "severities": list(summary.get("severities", []) or []),
                "confidences": list(summary.get("confidences", []) or []),
                "has_needs_review": bool(summary.get("has_needs_review", False)),
                "has_unresolved_review": bool(summary.get("has_unresolved_review", False)),
                "has_reviewed": bool(summary.get("has_reviewed", False)),
            }
        )

    return {
        "review_generation": session.review_generation,
        "images": out_images,
        "total_images": len(out_images),
        "unresolved_images": unresolved_images,
    }


@router.get("/api/images/{image_id}/review-preview")
def review_preview(image_id: int, token: str) -> dict:
    with review_image(_require_session(), image_id, token) as snapshot:
        frame = _review_image_geometry(snapshot, image_id)
        detail = _image_metadata(snapshot, image_id, geometry=frame)
        if detail.width <= 0 or detail.height <= 0:
            raise HTTPException(status_code=404, detail="Image could not be decoded.")
        return {"detail": detail, "annotations": _read_annotations(
            snapshot, image_id, hydrate=False, image_geometry=frame
        )}


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}/annotations
# ---------------------------------------------------------------------------


@router.get("/api/images/{image_id}/annotations", response_model=AnnotationData)
def get_annotations(image_id: int) -> AnnotationData:
    """
    Load annotations for an image.

    Resume behavior mirrors CTk: hydrate from app output folders first.

    If in-memory annotations already exist (e.g. from a previous PUT) they are
    returned directly without a disk round-trip, so unsaved edits survive
    navigation.
    """
    return _read_annotations(_require_session(), image_id, hydrate=True)


def _read_annotations(session, image_id: int, *, hydrate: bool, image_geometry=None) -> AnnotationData:
    if not _LOADER_OK or not _STATE_OK:
        raise HTTPException(
            status_code=500, detail="Required core modules are not importable."
        )

    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)
    source_map = _source_label_map(session)
    assignment_map = _assignment_label_map(session)

    app_state = session.app_state

    # ---- Return in-memory entry whenever it exists ------------------------
    # This preserves explicit "empty" saves (all annotations deleted) and
    # avoids resurrecting stale output files during same-session navigation.
    existing = app_state.annotations.get(abs_path)
    if existing is not None:
        return _annotation_to_response(existing)

    # ---- Load image dimensions (needed for YOLO de-normalisation) --------
    iw, ih, orientation, raw_size = 0, 0, 1, None
    try:
        iw, ih, orientation, raw_size = (
            image_geometry if image_geometry is not None else _image_payload_geometry(dataset_path, rel_path)
        )
    except Exception as exc:
        logger.warning("Could not get image dimensions for '%s': %s", rel_path, exc)

    mask_settings = session.get_mask_settings()
    min_area = int(mask_settings.get("polygon_min_area", 0))
    polygon_detail = float(mask_settings.get("polygon_detail", 0.2))
    simplify_factor = max(0.0, polygon_detail / 1000.0)

    # ---- Load from output-disk (resume priority) --------------------------
    # METADATA can be large; parse it once for id restoration and overlay.
    metadata_cache: Dict[str, Tuple[List[dict], List[dict]]] = {}
    read_cache = session.review_reads if not hydrate else None
    ids_restored = [False]

    def _metadata_records() -> Tuple[List[dict], List[dict]]:
        if "records" not in metadata_cache:
            metadata_cache["records"] = (
                _load_review_metadata_records(dataset_path, rel_path, read_cache=read_cache)
                if read_cache is not None else _load_review_metadata_records(dataset_path, rel_path)
            )
        return metadata_cache["records"]

    def _restore_ids(b, bl, p, pl, ann_files):
        restored = _restore_instance_ids_from_metadata(
            dataset_path,
            rel_path,
            b,
            bl,
            p,
            pl,
            raster_kinds=_raster_geometry_kinds(ann_files),
            records=_metadata_records(),
        )
        ids_restored[0] = restored is not None
        return restored

    # Preview requests reuse a bounded, file-versioned index across images.
    scope = (coco_annotation_cache(
        index_loader=lambda path, build: read_cache.documents.read(path, "coco-index", build)
    ) if read_cache is not None else coco_annotation_cache())
    with scope:
        ann = _load_from_disk(
            dataset_path=dataset_path,
            rel_path=rel_path,
            class_labels=assignment_map or source_map,
            source_labels=source_map,
            assignment_labels=assignment_map,
            image_width=iw,
            image_height=ih,
            image_orientation=orientation,
            image_raw_size=raw_size,
            min_area=min_area,
            simplify_factor=simplify_factor,
            refine_mask_polygons=True,
            ann_finder=find_output_annotation_files,
            # Instance ids come back from the sidecar so multi-part instances
            # and box/polygon links survive reopening.
            instance_id_resolver=_restore_ids,
            # Restored ids come from the sidecar itself (unmatched shapes get
            # fresh ones), so the overlay can match on them instead of repeating
            # the geometry search; positional loader ids are never trusted.
            before_refine=lambda loaded, ann_files: _apply_review_metadata_overlay(
                ann=loaded,
                dataset_path=dataset_path,
                rel_path=rel_path,
                match_instance_ids=ids_restored[0],
                raster_kinds=_raster_geometry_kinds(ann_files),
                records=_metadata_records(),
            ),
        )

    # ---- Merge into AppState cache ---------------------------------------
    if hydrate:
        ann = app_state.annotations.setdefault(abs_path, ann)

    return _annotation_to_response(ann)


# ---------------------------------------------------------------------------
# PUT /api/images/{image_id}/annotations
# ---------------------------------------------------------------------------


def _put_annotations_legacy(image_id: int, body: SaveAnnotationRequest) -> SuccessResponse:
    """
    Save annotations for an image.

    1. Updates the in-memory ``AppState.annotations`` entry.
    2. Writes selected export formats to disk immediately for this image
       (YOLO / COCO / VOC / mask formats), matching the current web format
       selection.
    """
    if not _STATE_OK:
        raise HTTPException(status_code=500, detail="core.state.app is not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)
    requested_formats = [str(f or "").strip() for f in list(body.export_formats or []) if str(f or "").strip()]
    if not requested_formats:
        raise HTTPException(
            status_code=422,
            detail="Select at least one annotation export format before saving.",
        )

    # ---- Build ImageAnnotation from the request body --------------------
    ann = _annotation_from_payload(body)

    # ---- Update in-memory state ------------------------------------------
    session.app_state.annotations[abs_path] = ann
    session.invalidate_class_counts()

    # ---- Rewrite existing output artifacts for this image ----------------
    removed_count = _remove_output_annotations_for_image(dataset_path, rel_path)
    if removed_count > 0:
        logger.info(
            "Cleared %d output annotation artifact(s) for '%s' before rewrite.",
            removed_count,
            rel_path,
        )

    # ---- Write to disk (best-effort, selected export formats) -------------
    disk_ok = True
    if _EXPORT_OK and _LOADER_OK:
        try:
            mask_settings = session.get_mask_settings()
            polygon_detail: float = float(mask_settings.get("polygon_detail", 0.1))
            simplify_factor: float = max(0.0, polygon_detail / 1000.0)
            ai_settings = session.get_ai_settings()
            min_area: int = int(ai_settings.get("min_area", 0))

            flags = _parse_save_formats(body.export_formats)
            results = sync_dataset_exports(
                dataset_path=dataset_path,
                image_files=[rel_path],
                class_labels=session.labels or [],
                labels_from_dataset=bool(session.labels),
                in_memory_annotations={abs_path: ann},
                export_yolo=flags["export_yolo_bbox"] or flags["export_yolo_seg"],
                export_yolo_bbox=flags["export_yolo_bbox"],
                export_yolo_seg=flags["export_yolo_seg"],
                export_coco=flags["export_coco"],
                export_voc=flags["export_voc_bbox"] or flags["export_voc_seg"],
                export_voc_bbox=flags["export_voc_bbox"],
                export_voc_seg=flags["export_voc_seg"],
                export_mask_binary=flags["export_mask_binary"],
                export_mask_multiclass=flags["export_mask_multiclass"],
                export_mask_instance=flags["export_mask_instance"],
                export_mask_instance_rgb=flags["export_mask_instance_rgb"],
                export_severity_annotations=bool(body.save_severity_annotations),
                export_metadata_json=flags["export_metadata_json"],
                export_block_on_unresolved_review=False,
                min_area=min_area,
                simplify_factor=simplify_factor,
                incremental_shared_exports=True,
            )

            disk_ok = bool(results) and all(ok for _, ok, _ in results)
            if not disk_ok:
                logger.warning("One or more save-time exports failed for '%s': %s", rel_path, results)
        except Exception as exc:
            logger.exception("Disk write failed for '%s'", rel_path)
            disk_ok = False
    else:
        logger.warning("Disk write skipped – export modules not importable.")
        disk_ok = False

    msg = "Annotations saved."
    if not disk_ok:
        msg = "Annotations saved in memory only (disk write failed or unavailable)."

    return SuccessResponse(success=True, message=msg)


@router.get("/api/trainer/images/{image_id}/feedback")
@router.get("/api/images/{image_id}/annotation-feedback")
def get_annotation_feedback(image_id: int, project_scope: str | None = None) -> dict:
    session = _require_session()
    root = session.dataset_path
    with dataset_export_lock(str(root)), dataset_lifecycle_lock(root), session._lock:
        if session.dataset_path != root:
            raise feedback_service.conflict("The project changed. Reload the image.")
        if project_scope is not None and feedback_service.project_scope(Path(root)) != project_scope:
            raise feedback_service.conflict("The requested project is not loaded.")
        rel_path = _get_rel_path(session, image_id)
        return feedback_service.read_state(Path(root), rel_path, list(session.labels or []))


@router.put("/api/images/{image_id}/annotations", response_model=AnnotationSaveResponse)
def put_annotations(
    image_id: int, body: SaveAnnotationRequest, review_token: Optional[str] = None,
) -> AnnotationSaveResponse:
    """Stage and commit selected outputs before updating in-memory state."""
    if not _STATE_OK:
        raise HTTPException(status_code=500, detail="core.state.app is not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)
    requested_formats = [
        str(value or "").strip()
        for value in list(body.export_formats or [])
        if str(value or "").strip()
    ]
    if not requested_formats:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "ANNOTATION_FORMAT_REQUIRED",
                "message": "Select at least one annotation export format before saving.",
            },
        )

    try:
        # Validate the raw payload before normalization so malformed polygon
        # points cannot be silently filtered out by _annotation_from_payload.
        validate_annotation_geometry(body)
        ann = _annotation_from_payload(body)
        validate_annotation_geometry(ann)
    except (AnnotationValidationError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "ANNOTATION_INVALID", "message": str(exc)},
        ) from exc

    if not (_EXPORT_OK and _LOADER_OK):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ANNOTATION_PERSISTENCE_UNAVAILABLE",
                "message": "Annotation export support is unavailable. Retry after restarting the application.",
            },
        )

    polygon_detail = float(session.get_mask_settings().get("polygon_detail", 0.1))
    simplify_factor = max(0.0, polygon_detail / 1000.0)
    min_area = int(session.get_ai_settings().get("min_area", 0))
    flags = _parse_save_formats(body.export_formats)
    source_dataset_id = _default_source_dataset_id(dataset_path)

    prepared_feedback = None
    ordinary_journal = None
    ordinary_identity = None
    feedback_warning = None
    automatic = body.automatic_feedback
    suppress_empty = automatic is not None and not ann.boxes and not ann.polygons
    captures_feedback = body.feedback is not None or body.automatic_feedback is not None
    if body.feedback is not None and body.automatic_feedback is not None:
        raise feedback_service.invalid("A save can carry only one feedback context.")

    def _prepare_stage(staged_dataset: Path) -> None:
        _remove_output_annotations_for_image(str(staged_dataset), rel_path)

    def _export_stage(staged_dataset: Path):
        nonlocal feedback_warning
        staged_abs_path = str(staged_dataset / rel_path)
        results = sync_dataset_exports(
            dataset_path=str(staged_dataset),
            image_files=[rel_path],
            class_labels=class_labels,
            labels_from_dataset=bool(class_labels),
            in_memory_annotations={staged_abs_path: ann},
            export_yolo=flags["export_yolo_bbox"] or flags["export_yolo_seg"],
            export_yolo_bbox=flags["export_yolo_bbox"],
            export_yolo_seg=flags["export_yolo_seg"],
            export_coco=flags["export_coco"],
            export_voc=flags["export_voc_bbox"] or flags["export_voc_seg"],
            export_voc_bbox=flags["export_voc_bbox"],
            export_voc_seg=flags["export_voc_seg"],
            export_mask_binary=flags["export_mask_binary"],
            export_mask_multiclass=flags["export_mask_multiclass"],
            export_mask_instance=flags["export_mask_instance"],
            export_mask_instance_rgb=flags["export_mask_instance_rgb"],
            export_severity_annotations=bool(body.save_severity_annotations),
            export_metadata_json=flags["export_metadata_json"],
            export_block_on_unresolved_review=False,
            min_area=min_area,
            simplify_factor=simplify_factor,
            incremental_shared_exports=True,
            metadata_merge_source_path=(
                str(_output_root(dataset_path, rel_path) / "METADATA.json")
                if flags["export_metadata_json"]
                else None
            ),
            source_dataset_id=source_dataset_id,
        )
        if not results or any(not ok for _, ok, _ in results):
            raise AnnotationPersistenceError(
                "One or more annotation formats could not be staged. Existing outputs were not changed."
            )
        # VOC serializers embed the source image path; restore the live root
        # before promotion so staged paths never leak into committed artifacts.
        staged_prefix = str(staged_dataset)
        for xml_path in staged_dataset.rglob("*.xml"):
            text = xml_path.read_text(encoding="utf-8")
            if staged_prefix in text:
                xml_path.write_text(text.replace(staged_prefix, dataset_path), encoding="utf-8")
        if prepared_feedback is not None:
            try:
                feedback_warning = feedback_service.stage_review(
                    staged_dataset, rel_path, class_labels, prepared_feedback, ann, flags, _prepare_stage,
                )
            except (HTTPException, OSError, ValueError):
                if automatic is None or automatic.reviewed_empty:
                    raise
                logger.warning("AI feedback staging was unavailable for image id %d", image_id, exc_info=True)
                feedback_warning = "Annotations saved. AI feedback could not be recorded."
        if suppress_empty and (prepared_feedback is None or feedback_warning):
            _prepare_stage(staged_dataset)
            feedback_service.content_record_path(staged_dataset, rel_path).unlink(missing_ok=True)
        if ordinary_journal is not None:
            try:
                staged_identity = feedback_store.current_identity(staged_dataset, rel_path, class_labels)
            except RawOutputValidationError:
                staged_identity = None
            if not ordinary_identity or staged_identity != ordinary_identity:
                ordinary_journal.save_id = uuid4().hex
            try:
                feedback_store.write_journal(feedback_store.journal_path(staged_dataset, rel_path), ordinary_journal)
            except (OSError, ValueError):
                logger.warning("Could not refresh feedback metadata for image id %d", image_id, exc_info=True)
        return results

    try:
        with dataset_export_lock(dataset_path), dataset_lifecycle_lock(dataset_path):
            root = Path(dataset_path)
            has_journal = feedback_store.journal_path(root, rel_path).exists()
            session_guard = getattr(session, "_lock", nullcontext()) if (captures_feedback or review_token) else nullcontext()
            with session_guard:
                if review_token is not None and (
                    image_token(session, image_id) != review_token or str(session.dataset_path) != dataset_path
                ):
                    raise HTTPException(status_code=409, detail="Image changed. Refresh the image index.")
                if str(session.dataset_path) != dataset_path or _get_rel_path(session, image_id) != rel_path:
                    raise feedback_service.conflict("The project or image changed. Reload before saving.")
                class_labels = list(session.labels or [])
                unclassified_polygons = [
                    index for index, label in enumerate(ann.polygon_labels) if not label.strip()
                ]
                submitted_box_labels = body.box_labels[:len(body.boxes)]
                invalid_class = next((
                    (shape, index + 1, label)
                    for shape, values in (
                        ("Box", submitted_box_labels + [""] * (len(body.boxes) - len(submitted_box_labels))),
                        ("Polygon", ann.polygon_labels),
                    )
                    for index, label in enumerate(values)
                    if (label.strip() and class_labels and label not in class_labels)
                    or (not label.strip() and (shape == "Box" or captures_feedback
                                               or ann.polygon_provenance[index].ai_assisted))
                ), None)
                if invalid_class is not None:
                    shape, index, label = invalid_class
                    reason = f"uses the unavailable class {label!r}" if label.strip() else "has no class"
                    raise HTTPException(422, detail={
                        "code": "ANNOTATION_CLASS_REQUIRED",
                        "message": f"{shape} {index} {reason}. Assign a project label before saving.",
                    })
                journal_access = True
                with ExitStack() as locks:
                    if captures_feedback or has_journal:
                        try:
                            locks.enter_context(feedback_service.journal_lock(root, rel_path))
                        except (OSError, ValueError):
                            if automatic is not None and automatic.reviewed_empty:
                                raise feedback_service.empty_confirmation_stale()
                            if body.feedback is not None:
                                raise
                            journal_access = False
                            if automatic is not None:
                                feedback_warning = "Annotations saved. AI feedback could not be recorded."
                    if automatic is not None and automatic.skip_capture:
                        if automatic.reviewed_empty:
                            raise feedback_service.empty_confirmation_stale()
                        feedback_warning = "Annotations saved without AI feedback."
                    elif captures_feedback and journal_access:
                        try:
                            feedback_service.require_distinct_output(root, rel_path, session.images)
                            prepare = (feedback_service.prepare_automatic if automatic is not None
                                       else feedback_service.save_payload)
                            prepared_feedback = prepare(root, rel_path, class_labels, ann, body)
                        except HTTPException as error:
                            code = error.detail.get("code") if isinstance(error.detail, dict) else None
                            if automatic is None or code in (
                                "FEEDBACK_SAVE_RETRY", "EMPTY_CONFIRMATION_STALE", "EMPTY_PROMPT_REPLACEMENT",
                            ):
                                raise
                            if automatic.reviewed_empty:
                                raise feedback_service.empty_confirmation_stale() from error
                            feedback_warning = "Annotations saved. AI feedback was unavailable or no longer matched the saved draft."
                        else:
                            if prepared_feedback is None or isinstance(prepared_feedback, feedback_store.BatchReceipt):
                                return AnnotationSaveResponse(
                                    success=True, message="Review already saved.",
                                    confirmed_ids=prepared_feedback.confirmed_ids if prepared_feedback else [],
                                )
                    if prepared_feedback is None and has_journal and journal_access:
                        try:
                            ordinary_journal = feedback_store.read_journal(root, rel_path, feedback_service.project_scope(root))
                            try:
                                ordinary_identity = feedback_store.current_identity(root, rel_path, class_labels)
                            except RawOutputValidationError:
                                ordinary_identity = None
                        except (OSError, ValueError, TypeError, KeyError):
                            journal_access = False
                            logger.warning("Preserving unreadable feedback metadata for image id %d", image_id)
                    transaction = dict(
                        dataset_root=root,
                        rel_path=rel_path,
                        prepare_stage=_prepare_stage,
                        stage_export=_export_stage,
                        skip_copy_files=(
                            {"METADATA.json"} if flags["export_metadata_json"] else set()
                        ),
                        skip_json_validation_names=(
                            ({"METADATA.json"} if flags["export_metadata_json"] else set())
                            | ({feedback_store.journal_relative_path(rel_path).as_posix()}
                               if has_journal and ordinary_journal is None and prepared_feedback is None else set())
                        ),
                        skip_copy_per_image_annotations=True,
                        preserve_feedback_journal=not journal_access,
                    )
                    try:
                        run_annotation_save_transaction(**transaction)
                    except FeedbackPublicationError:
                        if body.feedback is not None or (automatic is not None and automatic.reviewed_empty):
                            raise
                        logger.warning("Retrying annotation save without unavailable feedback for image id %d", image_id)
                        prepared_feedback = None
                        ordinary_journal = None
                        ann = _annotation_from_payload(body)
                        if automatic is not None:
                            feedback_warning = "Annotations saved. AI feedback could not be published."
                        run_annotation_save_transaction(**(transaction | {"preserve_feedback_journal": True}))
                with getattr(session, "_lock", nullcontext()):
                    if str(session.dataset_path) == dataset_path:
                        session.app_state.annotations[abs_path] = ann
                        if not ann.boxes and not ann.polygons:
                            session.review_cleared.add(abs_path)
                        session.invalidate_class_counts()
    except HTTPException:
        raise
    except AnnotationPersistenceError as exc:
        logger.warning("Annotation save transaction failed for image id %d", image_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "ANNOTATION_PERSISTENCE_FAILED", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected annotation save failure for image id %d", image_id)
        raise HTTPException(
            status_code=500,
            detail={
                "code": "ANNOTATION_PERSISTENCE_FAILED",
                "message": "Annotations could not be saved. Existing outputs were preserved; retry the save.",
            },
        ) from exc

    confirmed_ids = (
        prepared_feedback[0].batch_receipts[automatic.batch_id].confirmed_ids
        if prepared_feedback is not None and automatic is not None else []
    )
    return AnnotationSaveResponse(
        success=True,
        message=("Annotations saved. Unassigned polygons are preserved in metadata and may be omitted from class-based exports."
                 if unclassified_polygons else "Annotations saved."),
        feedback_warning=feedback_warning, confirmed_ids=confirmed_ids,
    )


# ---------------------------------------------------------------------------
# POST /api/images/{image_id}/annotations/load-boxes
# ---------------------------------------------------------------------------


@router.post("/api/images/{image_id}/annotations/load-boxes", response_model=AnnotationData)
def load_boxes_from_file(image_id: int) -> AnnotationData:
    """Manually load boxes from dataset annotation files (CTk parity)."""
    if not _LOADER_OK or not _STATE_OK:
        raise HTTPException(status_code=500, detail="Required core modules are not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)

    iw, ih, orientation, raw_size = _image_payload_geometry(dataset_path, rel_path)
    ann_files = find_source_annotation_files(rel_path, dataset_path)
    boxes, box_labels = _load_boxes_from_annotation_files(
        ann_files,
        rel_path,
        _source_label_map(session),
        image_width=iw,
        image_height=ih,
    )
    if not boxes:
        raise HTTPException(status_code=404, detail="No boxes found in annotation files.")

    existing = session.app_state.annotations.get(abs_path) or ImageAnnotation()
    payload = AnnotationData(
        boxes=[[float(v) for v in b] for b in boxes],
        box_labels=list(box_labels or []),
        box_instance_ids=[],
        box_severity=["unknown" for _ in boxes],
        box_visibility=["unknown" for _ in boxes],
        box_confidence=["unknown" for _ in boxes],
        box_repair_condition=["unknown" for _ in boxes],
        box_crack_type=["unknown" for _ in boxes],
        box_needs_review=[False for _ in boxes],
        box_candidate_classes=[[] for _ in boxes],
        box_review_status=["not_reviewed" for _ in boxes],
        polygons=[
            [[float(pt[0]), float(pt[1])] for pt in poly if len(pt) >= 2]
            for poly in (existing.polygons or [])
        ],
        polygon_labels=list(existing.polygon_labels or []),
        polygon_instance_ids=list(getattr(existing, "polygon_instance_ids", []) or []),
        polygon_severity=list(getattr(existing, "polygon_severity", []) or []),
        polygon_visibility=list(getattr(existing, "polygon_visibility", []) or []),
        polygon_confidence=list(getattr(existing, "polygon_confidence", []) or []),
        polygon_repair_condition=list(getattr(existing, "polygon_repair_condition", []) or []),
        polygon_crack_type=list(getattr(existing, "polygon_crack_type", []) or []),
        polygon_needs_review=list(getattr(existing, "polygon_needs_review", []) or []),
        polygon_candidate_classes=list(getattr(existing, "polygon_candidate_classes", []) or []),
        polygon_review_status=list(getattr(existing, "polygon_review_status", []) or []),
    )
    ann = _annotation_from_payload(payload)
    session.app_state.annotations[abs_path] = ann
    session.invalidate_class_counts()
    return _annotation_to_response(ann)


# ---------------------------------------------------------------------------
# POST /api/images/{image_id}/annotations/load-polygons
# ---------------------------------------------------------------------------


@router.post("/api/images/{image_id}/annotations/load-polygons", response_model=AnnotationData)
def load_polygons_from_file(image_id: int) -> AnnotationData:
    """Manually load polygons from dataset annotation files (CTk parity)."""
    if not _LOADER_OK or not _STATE_OK:
        raise HTTPException(status_code=500, detail="Required core modules are not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)

    image_path = Path(dataset_path) / rel_path
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Requested image does not exist.")
    try:
        payload = load_image_payload(dataset_path, rel_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Requested image does not exist.") from exc
    except Exception as exc:
        logger.warning("Could not decode image id %d for polygon loading", image_id)
        raise HTTPException(status_code=422, detail="The requested image could not be decoded.") from exc

    source_image = payload.get("image")
    if source_image is None:
        raise HTTPException(status_code=422, detail="The requested image could not be decoded.")
    iw, ih = source_image.size
    orientation = int(payload.get("orientation", 1) or 1)
    raw = payload.get("raw_size")
    raw_size = tuple(raw) if isinstance(raw, (list, tuple)) and len(raw) >= 2 else None
    try:
        ann_files = find_source_annotation_files(rel_path, dataset_path)
    except Exception as exc:
        logger.exception("Annotation discovery failed for image id %d", image_id)
        raise HTTPException(status_code=500, detail="Could not inspect annotation sources.") from exc

    mask_settings = session.get_mask_settings()
    min_area = int(mask_settings.get("polygon_min_area", 0))
    polygon_detail = float(mask_settings.get("polygon_detail", 0.1))
    simplify_factor = max(0.0, polygon_detail / 1000.0)

    try:
        polygons_raw, polygon_labels = _load_polygons_from_annotation_files(
            ann_files,
            rel_path,
            _source_label_map(session),
            dataset_path=dataset_path,
            image_width=iw,
            image_height=ih,
            image_orientation=orientation,
            image_raw_size=raw_size,
            min_area=min_area,
            simplify_factor=simplify_factor,
            corrected_image=source_image,
            strict_mask_errors=True,
        )
    except _MaskPolygonInputError as exc:
        logger.warning("Invalid mask input for polygon loading (image id %d)", image_id)
        raise HTTPException(
            status_code=422,
            detail="The mask could not be decoded or oriented for polygon conversion.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected polygon loading failure for image id %d", image_id)
        raise HTTPException(status_code=500, detail="Failed to convert mask to polygons.") from exc
    finally:
        try:
            source_image.close()
        except Exception:
            pass
    polygons = _polygons_tuples_to_lists(polygons_raw)
    if not polygons:
        raise HTTPException(status_code=404, detail="No polygons found in annotation or mask files.")

    existing = session.app_state.annotations.get(abs_path) or ImageAnnotation()
    payload = AnnotationData(
        boxes=[[float(v) for v in b] for b in (existing.boxes or [])],
        box_labels=list(existing.labels or []),
        box_instance_ids=list(getattr(existing, "box_instance_ids", []) or []),
        box_severity=list(getattr(existing, "box_severity", []) or []),
        box_visibility=list(getattr(existing, "box_visibility", []) or []),
        box_confidence=list(getattr(existing, "box_confidence", []) or []),
        box_repair_condition=list(getattr(existing, "box_repair_condition", []) or []),
        box_crack_type=list(getattr(existing, "box_crack_type", []) or []),
        box_needs_review=list(getattr(existing, "box_needs_review", []) or []),
        box_candidate_classes=list(getattr(existing, "box_candidate_classes", []) or []),
        box_review_status=list(getattr(existing, "box_review_status", []) or []),
        polygons=polygons,
        polygon_labels=list(polygon_labels or []),
        polygon_instance_ids=[],
        polygon_severity=["unknown" for _ in polygons],
        polygon_visibility=["unknown" for _ in polygons],
        polygon_confidence=["unknown" for _ in polygons],
        polygon_repair_condition=["unknown" for _ in polygons],
        polygon_crack_type=["unknown" for _ in polygons],
        polygon_needs_review=[False for _ in polygons],
        polygon_candidate_classes=[[] for _ in polygons],
        polygon_review_status=["not_reviewed" for _ in polygons],
    )
    ann = _annotation_from_payload(payload)
    session.app_state.annotations[abs_path] = ann
    session.invalidate_class_counts()
    return _annotation_to_response(ann)


# ---------------------------------------------------------------------------
# POST /api/images/{image_id}/annotations/generate-from-mask
# ---------------------------------------------------------------------------


@router.post("/api/images/{image_id}/annotations/generate-from-mask", response_model=AnnotationData)
def generate_boxes_from_mask(image_id: int) -> AnnotationData:
    """Generate boxes from the raster image mask only."""
    if not _LOADER_OK or not _STATE_OK:
        raise HTTPException(status_code=500, detail="Required core modules are not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    dataset_path = str(session.dataset_path)
    abs_path = _abs_path(session, rel_path)

    iw, ih, orientation, raw_size = _image_payload_geometry(dataset_path, rel_path)
    ann_files = find_source_annotation_files(rel_path, dataset_path)

    mask_path = ann_files.get("IMAGE_MASK", (None,))[0]
    if not mask_path:
        raise HTTPException(status_code=404, detail="No image mask file available to generate boxes.")

    try:
        import numpy as np
        from PIL import Image

        from core.services.mask import mask_to_boxes
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mask-to-box conversion is unavailable: {exc}")

    mask_settings = session.get_mask_settings()
    split_components = bool(mask_settings.get("use_connected_components", False))
    connectivity = int(mask_settings.get("connectivity", 8))
    min_component_area = int(mask_settings.get("min_area_px", 0))
    gap_closing = int(mask_settings.get("gap_closing", 0))
    boxes = []
    try:
        mask_img = load_and_binarize_mask(
            mask_path,
            orientation=orientation,
            target_size=(iw, ih),
            raw_size=raw_size,
            image_path=os.path.join(dataset_path, rel_path),
            dataset_root=dataset_path,
        )
        if mask_img is not None:
            if isinstance(mask_img, Image.Image) and mask_img.size != (iw, ih):
                mask_img = mask_img.resize((iw, ih), Image.Resampling.NEAREST)
            mask_array = np.array(mask_img)
            boxes = mask_to_boxes(
                mask_array,
                split_connected_components=split_components,
                connectivity=connectivity,
                min_component_area=max(0, min_component_area),
                gap_closing=max(0, gap_closing),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("mask->boxes failed for '%s': %s", rel_path, exc)
        raise HTTPException(status_code=500, detail=f"Failed to generate boxes from mask: {exc}")

    if not boxes:
        raise HTTPException(status_code=404, detail="No boxes could be generated from the image mask.")

    boxes_clean = [[float(v) for v in b] for b in boxes]
    box_labels = ["" for _ in boxes_clean]

    existing = session.app_state.annotations.get(abs_path) or ImageAnnotation()
    payload = AnnotationData(
        boxes=boxes_clean,
        box_labels=box_labels,
        box_instance_ids=[],
        box_severity=["unknown" for _ in boxes_clean],
        box_visibility=["unknown" for _ in boxes_clean],
        box_confidence=["unknown" for _ in boxes_clean],
        box_repair_condition=["unknown" for _ in boxes_clean],
        box_crack_type=["unknown" for _ in boxes_clean],
        box_needs_review=[False for _ in boxes_clean],
        box_candidate_classes=[[] for _ in boxes_clean],
        box_review_status=["not_reviewed" for _ in boxes_clean],
        polygons=[
            [[float(pt[0]), float(pt[1])] for pt in poly if len(pt) >= 2]
            for poly in (existing.polygons or [])
        ],
        polygon_labels=list(existing.polygon_labels or []),
        polygon_instance_ids=list(getattr(existing, "polygon_instance_ids", []) or []),
        polygon_severity=list(getattr(existing, "polygon_severity", []) or []),
        polygon_visibility=list(getattr(existing, "polygon_visibility", []) or []),
        polygon_confidence=list(getattr(existing, "polygon_confidence", []) or []),
        polygon_repair_condition=list(getattr(existing, "polygon_repair_condition", []) or []),
        polygon_crack_type=list(getattr(existing, "polygon_crack_type", []) or []),
        polygon_needs_review=list(getattr(existing, "polygon_needs_review", []) or []),
        polygon_candidate_classes=list(getattr(existing, "polygon_candidate_classes", []) or []),
        polygon_review_status=list(getattr(existing, "polygon_review_status", []) or []),
    )
    ann = _annotation_from_payload(payload)
    session.app_state.annotations[abs_path] = ann
    session.invalidate_class_counts()
    return _annotation_to_response(ann)


# ---------------------------------------------------------------------------
# DELETE /api/images/{image_id}/annotations
# ---------------------------------------------------------------------------


@router.delete("/api/images/{image_id}/annotations", response_model=SuccessResponse)
def delete_annotations(image_id: int) -> SuccessResponse:
    """
    Clear all annotations for the given image from the in-memory cache.

    Note: this does *not* delete existing annotation files from disk.
    """
    if not _STATE_OK:
        raise HTTPException(status_code=500, detail="core.state.app is not importable.")

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    abs_path = _abs_path(session, rel_path)

    if abs_path in session.app_state.annotations:
        # Replace with an empty entry rather than deleting the key so that the
        # dict stays consistent for any iterators that hold a reference.
        session.app_state.annotations[abs_path] = ImageAnnotation()
        session.review_cleared.add(abs_path)
        session.invalidate_class_counts()

    return SuccessResponse(
        success=True,
        message=f"Annotations cleared for image id {image_id}.",
    )

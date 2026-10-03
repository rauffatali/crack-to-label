"""
Unified export utilities for handling both box and polygon annotations.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import os
import json
import numpy as np
import hashlib
import logging
from datetime import datetime

from PIL import Image

from core.state.app import ImageAnnotation
from core.state.annotation_provenance import provenance_from_value
from core.services.polygon import normalize_polygon
from core.services.polygon import normalize_polygons
from core.services.mask import (
    class_labels_for_polygons,
    load_and_binarize_mask,
    load_mask_class_values,
    polygons_from_mask,
)
from core.io.data_loader import (
    coco_annotation_cache,
    find_editable_annotation_files,
    find_output_class_mask,
    load_voc_annotations,
    load_yolo_annotations,
    load_coco_annotations,
)
from core.io.image import exif_transpose, get_exif_orientation
from core.io.utils import (
    polygons_to_binary_mask, 
    polygons_to_multiclass_mask,
    polygons_to_instance_mask, 
    polygons_to_instance_rgb,
    polygon_to_bbox,
    image_output_group,
    resolve_dataset_export_dir,
    resolve_dataset_export_read_dirs,
)
from core.io.annotation_metadata import default_source_dataset_id, metadata_annotation_id
from core.io.json_writer import dump_indented
from core.io.metadata_matcher import match_raster_metadata, match_review_metadata

logger = logging.getLogger(__name__)

SEVERITY_EXPORT_LEVELS = ["low", "medium", "high"]
SEVERITY_EXPORT_SET = set(SEVERITY_EXPORT_LEVELS)

DEFAULT_MAPPING_VERSION = "1.0.0"
DEFAULT_TAXONOMY_VERSION = "1.0.0"
DEFAULT_PROTOCOL_VERSION = "1.0.0"
DEFAULT_ANNOTATION_RELEASE_VERSION = "1.0.0"


def _exif_corrected_image_geometry(image_path: str) -> Tuple[Optional[int], Optional[int], int, Optional[Tuple[int, int]], int]:
    """
    Return (width, height, orientation, raw_size, depth) in the same coordinate
    frame used by the web UI after EXIF correction.
    """
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            orientation = get_exif_orientation(img)
            raw_size = img.size
            corrected = exif_transpose(img)
            width, height = corrected.size
            depth = 3 if corrected.mode == "RGB" else 1
            return int(width), int(height), int(orientation or 1), raw_size, depth
    except Exception:
        return None, None, 1, None, 0


def _normalize_severity_value(value: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in SEVERITY_EXPORT_SET else "unknown"


def _normalize_rel_path(path: str) -> str:
    return str(path or "").replace("\\", "/").strip()


def _stable_hex(value: str) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8", errors="ignore")).hexdigest()


def _stable_int_id(value: str, modulo: int = 2_147_483_647) -> int:
    digest = _stable_hex(value)
    numeric = int(digest[:15], 16) % modulo
    return numeric if numeric > 0 else 1


def _global_image_id(source_dataset_id: str, image_rel_path: str) -> str:
    rel = _normalize_rel_path(image_rel_path)
    return f"img_{_stable_hex(f'{source_dataset_id}::{rel}')[:16]}"


def _default_source_dataset_id(dataset_path: str) -> str:
    return default_source_dataset_id(dataset_path)


def _build_severity_annotations(
    data: Dict[str, object],
    include_bbox: bool,
    include_segmentation: bool,
) -> Dict[str, object]:
    """
    Build a severity-labeled view of one image annotation entry.

    Only annotations with explicit severity levels (low/medium/high) are kept.
    Semantic class labels are replaced by severity labels.
    """
    src_boxes = list(data.get("boxes", []) or [])
    src_polygons = list(data.get("polygons", []) or [])
    box_severity = list(data.get("box_severity", []) or [])
    polygon_severity = list(data.get("polygon_severity", []) or [])
    src_box_instance_ids = list(data.get("box_instance_ids", []) or [])
    src_polygon_instance_ids = list(data.get("polygon_instance_ids", []) or [])

    out_boxes: List[List[int]] = []
    out_box_labels: List[str] = []
    out_box_instance_ids: List[int] = []
    out_polygons: List[List[Tuple[int, int]]] = []
    out_polygon_labels: List[str] = []
    out_polygon_instance_ids: List[int] = []

    if include_bbox:
        for idx, box in enumerate(src_boxes):
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            sev = _normalize_severity_value(box_severity[idx] if idx < len(box_severity) else "")
            if sev not in SEVERITY_EXPORT_SET:
                continue
            out_boxes.append([int(round(float(v))) for v in box[:4]])
            out_box_labels.append(sev)
            out_box_instance_ids.append(
                int(src_box_instance_ids[idx]) if idx < len(src_box_instance_ids) else 0
            )

    if include_segmentation:
        for idx, polygon in enumerate(src_polygons):
            if not isinstance(polygon, list) or len(polygon) < 3:
                continue
            sev = _normalize_severity_value(polygon_severity[idx] if idx < len(polygon_severity) else "")
            if sev not in SEVERITY_EXPORT_SET:
                continue
            out_polygons.append(polygon)
            out_polygon_labels.append(sev)
            out_polygon_instance_ids.append(
                int(src_polygon_instance_ids[idx]) if idx < len(src_polygon_instance_ids) else 0
            )

    return {
        "boxes": out_boxes,
        "labels": out_box_labels,
        "box_instance_ids": out_box_instance_ids,
        "polygons": out_polygons,
        "polygon_labels": out_polygon_labels,
        "polygon_instance_ids": out_polygon_instance_ids,
    }


def extract_annotation_data(entry) -> Tuple[List[List[int]], List[str], List[List[Tuple[int, int]]], List[str]]:
    """
    Extract both boxes and polygons from an annotation entry.
    
    Args:
        entry: ImageAnnotation object or dict
        
    Returns:
        Tuple of (boxes, box_labels, polygons, polygon_labels)
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            entry.boxes or [],
            entry.labels or [],
            entry.polygons or [],
            entry.polygon_labels or []
        )
    elif isinstance(entry, dict):
        return (
            entry.get("boxes", []),
            entry.get("labels", []),
            entry.get("polygons", []),
            entry.get("polygon_labels", [])
        )
    return [], [], [], []


def extract_annotation_instance_ids(entry) -> Tuple[List[int], List[int]]:
    """
    Extract (box_instance_ids, polygon_instance_ids) from an annotation entry.
    Returns empty lists when instance ids are not present.
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            list(getattr(entry, "box_instance_ids", []) or []),
            list(getattr(entry, "polygon_instance_ids", []) or []),
        )
    if isinstance(entry, dict):
        return (
            list(entry.get("box_instance_ids", []) or []),
            list(entry.get("polygon_instance_ids", []) or []),
        )
    return [], []


def extract_annotation_quality(entry) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    """
    Extract per-annotation quality fields for boxes and polygons.

    Returns:
        (box_severity, box_visibility, box_confidence,
         polygon_severity, polygon_visibility, polygon_confidence)
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            list(getattr(entry, "box_severity", []) or []),
            list(getattr(entry, "box_visibility", []) or []),
            list(getattr(entry, "box_confidence", []) or []),
            list(getattr(entry, "polygon_severity", []) or []),
            list(getattr(entry, "polygon_visibility", []) or []),
            list(getattr(entry, "polygon_confidence", []) or []),
        )
    if isinstance(entry, dict):
        return (
            list(entry.get("box_severity", []) or []),
            list(entry.get("box_visibility", []) or []),
            list(entry.get("box_confidence", []) or []),
            list(entry.get("polygon_severity", []) or []),
            list(entry.get("polygon_visibility", []) or []),
            list(entry.get("polygon_confidence", []) or []),
        )
    return [], [], [], [], [], []


def extract_annotation_review(entry) -> Tuple[List[bool], List[List[str]], List[str], List[bool], List[List[str]], List[str]]:
    """
    Extract per-annotation review fields for boxes and polygons.

    Returns:
        (box_needs_review, box_candidate_classes, box_review_status,
         polygon_needs_review, polygon_candidate_classes, polygon_review_status)
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            [bool(v) for v in list(getattr(entry, "box_needs_review", []) or [])],
            list(getattr(entry, "box_candidate_classes", []) or []),
            list(getattr(entry, "box_review_status", []) or []),
            [bool(v) for v in list(getattr(entry, "polygon_needs_review", []) or [])],
            list(getattr(entry, "polygon_candidate_classes", []) or []),
            list(getattr(entry, "polygon_review_status", []) or []),
        )
    if isinstance(entry, dict):
        return (
            [bool(v) for v in list(entry.get("box_needs_review", []) or [])],
            list(entry.get("box_candidate_classes", []) or []),
            list(entry.get("box_review_status", []) or []),
            [bool(v) for v in list(entry.get("polygon_needs_review", []) or [])],
            list(entry.get("polygon_candidate_classes", []) or []),
            list(entry.get("polygon_review_status", []) or []),
        )
    return [], [], [], [], [], []


def extract_annotation_class_attributes(entry) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Extract class-specific metadata fields for boxes and polygons.

    Returns:
        (box_repair_condition, box_crack_type, polygon_repair_condition, polygon_crack_type)
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            list(getattr(entry, "box_repair_condition", []) or []),
            list(getattr(entry, "box_crack_type", []) or []),
            list(getattr(entry, "polygon_repair_condition", []) or []),
            list(getattr(entry, "polygon_crack_type", []) or []),
        )
    if isinstance(entry, dict):
        return (
            list(entry.get("box_repair_condition", []) or []),
            list(entry.get("box_crack_type", []) or []),
            list(entry.get("polygon_repair_condition", []) or []),
            list(entry.get("polygon_crack_type", []) or []),
        )
    return [], [], [], []


def _yolo_box(box, image_width: int, image_height: int) -> Optional[Tuple[float, float, float, float]]:
    """Normalized (x_center, y_center, width, height) of a box clipped to the
    image, or None when nothing of it lies inside (YOLO rejects values
    outside [0, 1])."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    x1, x2 = sorted((min(max(x1, 0.0), image_width), min(max(x2, 0.0), image_width)))
    y1, y2 = sorted((min(max(y1, 0.0), image_height), min(max(y2, 0.0), image_height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (
        (x1 + x2) / 2.0 / image_width,
        (y1 + y2) / 2.0 / image_height,
        (x2 - x1) / image_width,
        (y2 - y1) / image_height,
    )


def _yolo_polygon_is_empty(normalized_coords: List[float]) -> bool:
    """Whether a clamped YOLO polygon has collapsed onto the image border."""
    xs = normalized_coords[0::2]
    ys = normalized_coords[1::2]
    return len(xs) < 3 or max(xs) <= min(xs) or max(ys) <= min(ys)


def _inherit_polygon_labels(
    polygon_labels: List[str],
    polygon_instance_ids: List[int],
    box_labels: List[str],
    box_instance_ids: List[int],
) -> List[str]:
    """Give unlabeled polygons the label of the box sharing their instance id.

    Only a positive id whose boxes agree on one label is used; any other
    unlabeled polygon stays unlabeled (and is skipped by every exporter).
    """
    labels_by_instance: Dict[int, set] = {}
    for label, instance_id in zip(box_labels, box_instance_ids):
        text = str(label or "").strip()
        try:
            key = int(instance_id or 0)
        except (TypeError, ValueError):
            key = 0
        if key > 0 and text:
            labels_by_instance.setdefault(key, set()).add(text)
    out: List[str] = []
    for index, label in enumerate(polygon_labels):
        if str(label or "").strip():
            out.append(label)
            continue
        try:
            key = int(polygon_instance_ids[index] or 0) if index < len(polygon_instance_ids) else 0
        except (TypeError, ValueError):
            key = 0
        candidates = labels_by_instance.get(key, set())
        out.append(next(iter(candidates)) if len(candidates) == 1 else "")
    return out


def has_boxes(entry) -> bool:
    """Check if entry has any box annotations."""
    boxes, _, _, _ = extract_annotation_data(entry)
    return len(boxes) > 0


def has_polygons(entry) -> bool:
    """Check if entry has any polygon annotations."""
    _, _, polygons, _ = extract_annotation_data(entry)
    return len(polygons) > 0


def export_annotations_to_yolo(annotations: Dict, output_dir: str, image_width: int, 
                              image_height: int, class_labels: List[str],
                              dataset_root: str = None, include_segmentation: bool = True) -> bool:
    """
    Export annotations to YOLO format.
    
    YOLO Bounding Box format: class_id x_center y_center width height (normalized 0-1)
    YOLO Segmentation format: class_id x1 y1 x2 y2 ... xn yn (normalized 0-1)
    
    When both boxes and polygons exist:
    - Boxes are saved to 'labels/' folder (detection dataset)
    - Polygons are saved to 'labels_seg/' folder (segmentation dataset)
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save YOLO files (default/fallback)
        image_width (int): Width of images (for normalization)
        image_height (int): Height of images
        class_labels (list): List of class labels
        dataset_root (str): Optional. If provided, enables split-aware saving (e.g. train/labels)
        include_segmentation (bool): If True and polygons exist, export segmentation to separate folder
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        output_root = output_dir
        os.makedirs(output_root, exist_ok=True)
        
        written_dirs = set()

        for image_path, data in annotations.items():
            boxes, labels, polygons, polygon_labels = extract_annotation_data(data)
            
            base_output = output_root
            dataset_root_str = str(dataset_root) if dataset_root else None
            if dataset_root_str and image_path.startswith(dataset_root_str):
                rel_path = os.path.relpath(image_path, dataset_root_str)
                base_output = resolve_dataset_export_dir(
                    dataset_root_str, rel_path, "output", use_split_dirs=True
                )
            
            image_name = os.path.basename(image_path)
            base_name = os.path.splitext(image_name)[0]
            txt_filename = f"{base_name}.txt"
            
            # Export bounding boxes to 'labels/' folder if they exist
            if boxes and labels and len(boxes) > 0 and len(boxes) == len(labels):
                bbox_dir = os.path.join(base_output, "bbox", "yolo")
                bbox_path = os.path.join(bbox_dir, txt_filename)
                
                lines_to_write = []
                for box, label in zip(boxes, labels):
                    if not label or label not in class_labels:
                        continue
                    
                    class_id = class_labels.index(label)

                    # Convert [x1, y1, x2, y2] to normalized YOLO values,
                    # clipped to the image.
                    yolo_box = _yolo_box(box, image_width, image_height)
                    if yolo_box is None:
                        continue
                    x_center_norm, y_center_norm, width_norm, height_norm = yolo_box

                    # Write YOLO bbox format line
                    lines_to_write.append(f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")

                if lines_to_write:
                    os.makedirs(bbox_dir, exist_ok=True)
                    written_dirs.add(bbox_dir)
                    with open(bbox_path, 'w') as f:
                        f.writelines(lines_to_write)

            # Export segmentation polygons to 'labels_seg/' folder if they exist
            if include_segmentation and polygons and polygon_labels and len(polygons) > 0 and len(polygons) == len(polygon_labels):
                seg_dir = os.path.join(base_output, "mask", "yolo")
                seg_path = os.path.join(seg_dir, txt_filename)
                
                lines_to_write = []
                for polygon, label in zip(polygons, polygon_labels):
                    if not label or label not in class_labels:
                        continue
                    
                    class_id = class_labels.index(label)

                    # YOLO segmentation format: class_id x1 y1 x2 y2 x3 y3 ...
                    normalized_coords = normalize_polygon(polygon, image_width, image_height)
                    if _yolo_polygon_is_empty(normalized_coords):
                        continue
                    coords_str = " ".join([f"{coord:.6f}" for coord in normalized_coords])
                    lines_to_write.append(f"{class_id} {coords_str}\n")
                
                if lines_to_write:
                    os.makedirs(seg_dir, exist_ok=True)
                    written_dirs.add(seg_dir)
                    with open(seg_path, 'w') as f:
                        f.writelines(lines_to_write)
        
        # Create class names file in all used directories
        for d in written_dirs:
            classes_path = os.path.join(d, "classes.txt")
            with open(classes_path, 'w') as f:
                for label in class_labels:
                    f.write(f"{label}\n")
        
        return True
    except Exception as e:
        print(f"Error exporting to YOLO format: {e}")
        return False


def export_annotations_to_yolo_severity(
    annotations: Dict,
    output_dir: str,
    image_width: int,
    image_height: int,
    dataset_root: str = None,
    include_bbox: bool = True,
    include_segmentation: bool = True,
) -> bool:
    """
    Export severity-only YOLO annotations.

    Output layout:
      - output/severity/yolo/bbox/*.txt
      - output/severity/yolo/seg/*.txt

    Only annotations with severity in {low, medium, high} are exported.
    """
    try:
        output_root = output_dir
        os.makedirs(output_root, exist_ok=True)
        severity_to_idx = {name: i for i, name in enumerate(SEVERITY_EXPORT_LEVELS)}
        written_dirs: List[str] = []

        for image_path, data in annotations.items():
            severity_data = _build_severity_annotations(
                data,
                include_bbox=include_bbox,
                include_segmentation=include_segmentation,
            )
            boxes = list(severity_data.get("boxes", []) or [])
            box_labels = list(severity_data.get("labels", []) or [])
            polygons = list(severity_data.get("polygons", []) or [])
            polygon_labels = list(severity_data.get("polygon_labels", []) or [])

            base_output = output_root
            dataset_root_str = str(dataset_root) if dataset_root else None
            if dataset_root_str and image_path.startswith(dataset_root_str):
                rel_path = os.path.relpath(image_path, dataset_root_str)
                base_output = resolve_dataset_export_dir(
                    dataset_root_str, rel_path, "output", use_split_dirs=True
                )

            image_name = os.path.basename(image_path)
            base_name = os.path.splitext(image_name)[0]
            txt_filename = f"{base_name}.txt"

            if include_bbox and boxes and len(boxes) == len(box_labels):
                bbox_dir = os.path.join(base_output, "severity", "yolo", "bbox")
                bbox_path = os.path.join(bbox_dir, txt_filename)
                lines_to_write: List[str] = []
                for box, sev_label in zip(boxes, box_labels):
                    if sev_label not in severity_to_idx:
                        continue
                    yolo_box = _yolo_box(box, image_width, image_height)
                    if yolo_box is None:
                        continue
                    x_center_norm, y_center_norm, width_norm, height_norm = yolo_box
                    class_id = severity_to_idx[sev_label]
                    lines_to_write.append(
                        f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} "
                        f"{width_norm:.6f} {height_norm:.6f}\n"
                    )
                if lines_to_write:
                    os.makedirs(bbox_dir, exist_ok=True)
                    with open(bbox_path, "w", encoding="utf-8") as f:
                        f.writelines(lines_to_write)
                    written_dirs.append(bbox_dir)

            if include_segmentation and polygons and len(polygons) == len(polygon_labels):
                seg_dir = os.path.join(base_output, "severity", "yolo", "seg")
                seg_path = os.path.join(seg_dir, txt_filename)
                lines_to_write = []
                for polygon, sev_label in zip(polygons, polygon_labels):
                    if sev_label not in severity_to_idx:
                        continue
                    class_id = severity_to_idx[sev_label]
                    normalized_coords = normalize_polygon(polygon, image_width, image_height)
                    if _yolo_polygon_is_empty(normalized_coords):
                        continue
                    coords_str = " ".join([f"{coord:.6f}" for coord in normalized_coords])
                    lines_to_write.append(f"{class_id} {coords_str}\n")
                if lines_to_write:
                    os.makedirs(seg_dir, exist_ok=True)
                    with open(seg_path, "w", encoding="utf-8") as f:
                        f.writelines(lines_to_write)
                    written_dirs.append(seg_dir)

        for out_dir in set(written_dirs):
            classes_path = os.path.join(out_dir, "classes.txt")
            with open(classes_path, "w", encoding="utf-8") as f:
                for level in SEVERITY_EXPORT_LEVELS:
                    f.write(f"{level}\n")

        return True
    except Exception as e:
        print(f"Error exporting YOLO severity format: {e}")
        return False


def export_annotations_to_coco(annotations: Dict, output_dir: str, class_labels: List[str], 
                               image_files: List[str], dataset_path: str, include_segmentation: bool = True,
                               source_dataset_id: Optional[str] = None,
                               merge_existing: bool = False) -> bool:
    """
    Export annotations to COCO format.
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save COCO file
        class_labels (list): List of class labels
        image_files (list): List of image filenames
        dataset_path (str): Path to the dataset
        include_segmentation (bool): If True, include polygon segmentation data

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        dataset_root = os.path.normpath(str(dataset_path))

        norm_annotations = {}
        rel_annotations = {}
        basename_annotations = {}
        basename_counts = {}
        for path, entry in annotations.items():
            abs_norm = os.path.normpath(str(path))
            norm_annotations[abs_norm] = entry

            try:
                rel_norm = os.path.normpath(os.path.relpath(abs_norm, dataset_root))
                rel_annotations[rel_norm] = entry
            except Exception:
                pass

            base = os.path.basename(abs_norm)
            basename_counts[base] = basename_counts.get(base, 0) + 1
            basename_annotations[base] = entry

        # Keep only unique basenames to avoid cross-split collisions
        basename_annotations = {
            base: entry
            for base, entry in basename_annotations.items()
            if basename_counts.get(base, 0) == 1
        }

        label_to_category_id = {
            str(label).strip(): i + 1
            for i, label in enumerate(class_labels)
        }

        def _bbox_iou_xywh(box_a, box_b) -> float:
            ax1, ay1, aw, ah = box_a
            bx1, by1, bw, bh = box_b
            ax2, ay2 = ax1 + aw, ay1 + ah
            bx2, by2 = bx1 + bw, by1 + bh

            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)

            inter_w = max(0.0, inter_x2 - inter_x1)
            inter_h = max(0.0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            if inter_area <= 0:
                return 0.0

            area_a = max(0.0, aw) * max(0.0, ah)
            area_b = max(0.0, bw) * max(0.0, bh)
            union = area_a + area_b - inter_area
            if union <= 0:
                return 0.0
            return inter_area / union

        def _bbox_contains_xywh(container, inner, tol: float = 1.0) -> bool:
            cx, cy, cw, ch = container
            ix, iy, iw, ih = inner
            c_right = cx + cw
            c_bottom = cy + ch
            i_right = ix + iw
            i_bottom = iy + ih
            return (
                (ix >= cx - tol)
                and (iy >= cy - tol)
                and (i_right <= c_right + tol)
                and (i_bottom <= c_bottom + tol)
            )

        def _bbox_center_inside_xywh(container, inner) -> bool:
            cx, cy, cw, ch = container
            ix, iy, iw, ih = inner
            center_x = ix + (iw / 2.0)
            center_y = iy + (ih / 2.0)
            return (cx <= center_x <= cx + cw) and (cy <= center_y <= cy + ch)

        def _polygon_area(polygon: List[Tuple[int, int]]) -> float:
            if not polygon or len(polygon) < 3:
                return 0.0
            area2 = 0.0
            n = len(polygon)
            for i in range(n):
                x1, y1 = polygon[i]
                x2, y2 = polygon[(i + 1) % n]
                area2 += (float(x1) * float(y2)) - (float(x2) * float(y1))
            return abs(area2) * 0.5

        def _merge_bboxes_xywh(boxes_xywh: List[List[float]]) -> Optional[List[float]]:
            if not boxes_xywh:
                return None
            x1 = min(float(b[0]) for b in boxes_xywh)
            y1 = min(float(b[1]) for b in boxes_xywh)
            x2 = max(float(b[0]) + float(b[2]) for b in boxes_xywh)
            y2 = max(float(b[1]) + float(b[3]) for b in boxes_xywh)
            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                return None
            return [x1, y1, w, h]

        def _append_unique_box(
            target: List[Dict[str, Any]],
            box_item: Dict[str, Any],
            iou_threshold: float = 0.85,
            edge_tolerance: float = 2.0,
        ) -> bool:
            """Append a detection box unless the same class already has it."""
            category_id = int(box_item["category_id"])
            bbox_xywh = list(box_item["bbox"])
            for existing in target:
                if int(existing["category_id"]) != category_id:
                    continue
                existing_bbox = list(existing["bbox"])
                if _bbox_iou_xywh(bbox_xywh, existing_bbox) >= iou_threshold:
                    return False
                box_edges = (
                    float(bbox_xywh[0]),
                    float(bbox_xywh[1]),
                    float(bbox_xywh[0]) + float(bbox_xywh[2]),
                    float(bbox_xywh[1]) + float(bbox_xywh[3]),
                )
                existing_edges = (
                    float(existing_bbox[0]),
                    float(existing_bbox[1]),
                    float(existing_bbox[0]) + float(existing_bbox[2]),
                    float(existing_bbox[1]) + float(existing_bbox[3]),
                )
                if all(abs(a - b) <= edge_tolerance for a, b in zip(box_edges, existing_edges)):
                    return False
                box_area = max(0.0, float(bbox_xywh[2])) * max(0.0, float(bbox_xywh[3]))
                existing_area = max(0.0, float(existing_bbox[2])) * max(0.0, float(existing_bbox[3]))
                area_ratio = (
                    min(box_area, existing_area) / max(box_area, existing_area)
                    if box_area > 0 and existing_area > 0
                    else 0.0
                )
                if area_ratio >= 0.6 and (
                    _bbox_contains_xywh(existing_bbox, bbox_xywh)
                    or _bbox_contains_xywh(bbox_xywh, existing_bbox)
                ):
                    return False
            target.append(box_item)
            return True
        
        # Initialize COCO format structure
        coco_data = {
            "info": {
                "description": "Annotations generated from segmentation masks",
                "version": "1.0",
                "year": datetime.now().year,
                "contributor": "Image Annotation App",
                "date_created": datetime.now().isoformat()
            },
            "licenses": [
                {
                    "id": 1,
                    "name": "Unknown",
                    "url": ""
                }
            ],
            "images": [],
            "annotations": [],
            "categories": []
        }
        
        for i, label in enumerate(class_labels):
            coco_data["categories"].append({
                "id": i + 1,
                "name": label,
                "supercategory": "object"
            })
        
        dataset_id = str(source_dataset_id or _default_source_dataset_id(dataset_path))
        for image_file in sorted(image_files):
            # image_file is relative path like "train/images/img.jpg" or "images/img.jpg"
            image_path = os.path.join(dataset_path, image_file)
            
            if not os.path.exists(image_path): continue

            width, height, _, _, _ = _exif_corrected_image_geometry(image_path)
            if not width or not height:
                continue
            
            image_rel_display = _normalize_rel_path(str(image_file))
            image_gid = _global_image_id(dataset_id, image_rel_display)
            image_id = _stable_int_id(f"{image_gid}::coco_image")

            coco_data["images"].append({
                "id": image_id,
                "global_image_id": image_gid,
                "file_name": image_rel_display,
                "width": width,
                "height": height,
                "license": 1,
                "date_captured": ""
            })
            
            image_path_norm = os.path.normpath(image_path)
            image_rel_norm = os.path.normpath(str(image_file))
            image_base = os.path.basename(image_file)
            local_annotation_index = 0

            def _next_annotation_ids() -> Tuple[int, str]:
                nonlocal local_annotation_index
                local_annotation_index += 1
                global_annotation_id = f"ann_{_stable_hex(f'{image_gid}::coco_ann::{local_annotation_index}')[:20]}"
                coco_annotation_id = _stable_int_id(f"{global_annotation_id}::int")
                return coco_annotation_id, global_annotation_id

            data = (
                norm_annotations.get(image_path_norm)
                or rel_annotations.get(image_rel_norm)
                or basename_annotations.get(image_base)
            )
            if data is not None:
                boxes, labels, polygons, polygon_labels = extract_annotation_data(data)
                box_instance_ids, polygon_instance_ids = extract_annotation_instance_ids(data)
                boxes = list(boxes or [])
                labels = list(labels or [])
                polygons = list(polygons or [])
                polygon_labels = list(polygon_labels or [])
                box_instance_ids = list(box_instance_ids or [])
                polygon_instance_ids = list(polygon_instance_ids or [])

                if len(labels) < len(boxes):
                    labels.extend(["" for _ in range(len(boxes) - len(labels))])
                elif len(labels) > len(boxes):
                    labels = labels[: len(boxes)]
                if len(box_instance_ids) < len(boxes):
                    box_instance_ids.extend([0 for _ in range(len(boxes) - len(box_instance_ids))])
                elif len(box_instance_ids) > len(boxes):
                    box_instance_ids = box_instance_ids[: len(boxes)]

                if len(polygon_labels) < len(polygons):
                    polygon_labels.extend(["" for _ in range(len(polygons) - len(polygon_labels))])
                elif len(polygon_labels) > len(polygons):
                    polygon_labels = polygon_labels[: len(polygons)]
                if len(polygon_instance_ids) < len(polygons):
                    polygon_instance_ids.extend([0 for _ in range(len(polygons) - len(polygon_instance_ids))])
                elif len(polygon_instance_ids) > len(polygons):
                    polygon_instance_ids = polygon_instance_ids[: len(polygons)]
                # Unlabeled polygons only take the label of their own box.
                polygon_labels = _inherit_polygon_labels(
                    polygon_labels, polygon_instance_ids, labels, box_instance_ids
                )

                valid_boxes: List[Dict[str, Any]] = []
                for box, label, instance_id in zip(boxes, labels, box_instance_ids):
                    label_key = str(label).strip() if label is not None else ""
                    category_id = label_to_category_id.get(label_key)
                    if not category_id:
                        continue
                    if not isinstance(box, (list, tuple)) or len(box) < 4:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box[:4]]
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    if bbox_width <= 0 or bbox_height <= 0:
                        continue
                    valid_boxes.append(
                        {
                            "category_id": category_id,
                            "bbox": [x1, y1, bbox_width, bbox_height],
                            "instance_id": int(instance_id) if isinstance(instance_id, (int, float)) and int(instance_id) > 0 else None,
                        }
                    )

                valid_polygons: List[Dict[str, Any]] = []
                for poly_idx, polygon in enumerate(polygons):
                    label = polygon_labels[poly_idx] if poly_idx < len(polygon_labels) else ""
                    label_key = str(label).strip() if label is not None else ""
                    category_id = label_to_category_id.get(label_key)
                    if not category_id:
                        continue
                    if not polygon or len(polygon) < 3:
                        continue

                    bbox = polygon_to_bbox(polygon)
                    x1, y1, x2, y2 = bbox
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    if bbox_width <= 0 or bbox_height <= 0:
                        continue
                    bbox_xywh = [x1, y1, bbox_width, bbox_height]

                    flat_polygon = []
                    for x, y in polygon:
                        flat_polygon.extend([float(x), float(y)])

                    valid_polygons.append(
                        {
                            "poly_idx": poly_idx,
                            "category_id": category_id,
                            "bbox": bbox_xywh,
                            "segmentation": flat_polygon,
                            "area": _polygon_area(polygon),
                            "instance_id": None,
                        }
                    )
                    if poly_idx < len(polygon_instance_ids):
                        try:
                            parsed_instance_id = int(polygon_instance_ids[poly_idx])
                            if parsed_instance_id > 0:
                                valid_polygons[-1]["instance_id"] = parsed_instance_id
                        except Exception:
                            pass

                if not include_segmentation:
                    detection_boxes: List[Dict[str, Any]] = []
                    # Parts of one instance (same positive instance id and
                    # class) are one object, like in the instance export.
                    part_groups: Dict[Tuple[object, int], List[List[float]]] = {}
                    for poly_item in valid_polygons:
                        instance_id = poly_item.get("instance_id")
                        group_key = (
                            ("instance", int(instance_id)) if instance_id is not None else ("polygon", poly_item["poly_idx"]),
                            int(poly_item["category_id"]),
                        )
                        part_groups.setdefault(group_key, []).append(list(poly_item["bbox"]))
                    for (_, category_id), part_boxes in part_groups.items():
                        group_bbox = part_boxes[0] if len(part_boxes) == 1 else _merge_bboxes_xywh(part_boxes)
                        if group_bbox is None:
                            continue
                        _append_unique_box(
                            detection_boxes,
                            {
                                "category_id": category_id,
                                "bbox": list(group_bbox),
                            },
                        )
                    for box_item in valid_boxes:
                        _append_unique_box(detection_boxes, box_item)

                    for box_item in detection_boxes:
                        category_id = int(box_item["category_id"])
                        bbox_xywh = list(box_item["bbox"])
                        area = float(bbox_xywh[2] * bbox_xywh[3])
                        coco_ann_id, global_ann_id = _next_annotation_ids()
                        coco_data["annotations"].append({
                            "id": coco_ann_id,
                            "global_annotation_id": global_ann_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": bbox_xywh,
                            "area": area,
                            "iscrowd": 0,
                        })
                    continue

                # Process polygon annotations if available and segmentation is enabled
                has_polygon_annotations = bool(include_segmentation and polygons)
                if has_polygon_annotations:
                    assigned_poly_idxs = set()
                    used_box_idxs = set()

                    # Explicit instance-id grouping has priority over geometry matching.
                    explicit_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
                    for poly_item in valid_polygons:
                        inst = poly_item.get("instance_id")
                        if inst is None:
                            continue
                        group_key = (int(inst), int(poly_item["category_id"]))
                        explicit_groups.setdefault(group_key, []).append(poly_item)

                    for (instance_id, category_id), poly_items in explicit_groups.items():
                        if not poly_items:
                            continue
                        for p in poly_items:
                            assigned_poly_idxs.add(p["poly_idx"])

                        candidate_box_idxs = [
                            bi
                            for bi, box_item in enumerate(valid_boxes)
                            if box_item["category_id"] == category_id and box_item.get("instance_id") == instance_id
                        ]
                        box_bbox = None
                        if candidate_box_idxs:
                            picked_idx = candidate_box_idxs[0]
                            used_box_idxs.add(picked_idx)
                            box_bbox = list(valid_boxes[picked_idx]["bbox"])
                        else:
                            box_bbox = _merge_bboxes_xywh([list(p["bbox"]) for p in poly_items])
                        if box_bbox is None:
                            continue

                        segmentation = [p["segmentation"] for p in poly_items if p["segmentation"]]
                        if not segmentation:
                            continue
                        area = sum(float(p["area"]) for p in poly_items)
                        if area <= 0:
                            area = float(box_bbox[2] * box_bbox[3])
                        coco_ann_id, global_ann_id = _next_annotation_ids()
                        coco_data["annotations"].append({
                            "id": coco_ann_id,
                            "global_annotation_id": global_ann_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": list(box_bbox),
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": segmentation,
                        })

                    # Link polygons to user boxes by class and geometry.
                    # Multiple polygons can map to the same box (disconnected instance parts).
                    polys_by_box: Dict[int, List[Dict[str, Any]]] = {}
                    for poly_item in valid_polygons:
                        if poly_item["poly_idx"] in assigned_poly_idxs:
                            continue
                        best_box_idx = None
                        best_score = 0.0
                        for box_idx, box_item in enumerate(valid_boxes):
                            if box_idx in used_box_idxs:
                                continue
                            if box_item["category_id"] != poly_item["category_id"]:
                                continue
                            box_bbox = box_item["bbox"]
                            poly_bbox = poly_item["bbox"]
                            iou = _bbox_iou_xywh(box_bbox, poly_bbox)
                            contains = _bbox_contains_xywh(box_bbox, poly_bbox)
                            center_inside = _bbox_center_inside_xywh(box_bbox, poly_bbox)
                            score = 0.0
                            if contains:
                                score = 2.0 + iou
                            elif center_inside and iou > 0.0:
                                score = 1.0 + iou
                            elif iou > 0.15:
                                score = iou
                            if score > best_score:
                                best_score = score
                                best_box_idx = box_idx

                        if best_box_idx is not None:
                            polys_by_box.setdefault(best_box_idx, []).append(poly_item)
                            assigned_poly_idxs.add(poly_item["poly_idx"])
                            used_box_idxs.add(best_box_idx)

                    # Emit one COCO annotation per matched box (segmentation list-of-lists).
                    for box_idx, poly_items in polys_by_box.items():
                        if not poly_items:
                            continue
                        box_item = valid_boxes[box_idx]
                        category_id = int(box_item["category_id"])
                        segmentation = [p["segmentation"] for p in poly_items if p["segmentation"]]
                        if not segmentation:
                            continue
                        area = sum(float(p["area"]) for p in poly_items)
                        if area <= 0:
                            area = float(box_item["bbox"][2] * box_item["bbox"][3])
                        coco_ann_id, global_ann_id = _next_annotation_ids()
                        coco_data["annotations"].append({
                            "id": coco_ann_id,
                            "global_annotation_id": global_ann_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": list(box_item["bbox"]),
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": segmentation,
                        })

                    # Unmatched polygons: emit as independent instances with auto bbox.
                    for poly_item in valid_polygons:
                        if poly_item["poly_idx"] in assigned_poly_idxs:
                            continue
                        category_id = int(poly_item["category_id"])
                        bbox_xywh = list(poly_item["bbox"])
                        area = float(poly_item["area"])
                        if area <= 0:
                            area = float(bbox_xywh[2] * bbox_xywh[3])
                        coco_ann_id, global_ann_id = _next_annotation_ids()
                        coco_data["annotations"].append({
                            "id": coco_ann_id,
                            "global_annotation_id": global_ann_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": bbox_xywh,
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": [poly_item["segmentation"]],
                        })
        
        coco_path = os.path.join(output_dir, "_annotations.coco.json")
        if merge_existing and os.path.exists(coco_path):
            try:
                with open(coco_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)

                replacement_image_ids = {
                    image.get("id")
                    for image in coco_data["images"]
                    if image.get("id") is not None
                }
                replacement_file_names = {
                    _normalize_rel_path(str(image.get("file_name") or ""))
                    for image in coco_data["images"]
                    if str(image.get("file_name") or "").strip()
                }

                kept_images = []
                removed_image_ids = set(replacement_image_ids)
                for image in existing_data.get("images", []):
                    image_id = image.get("id")
                    file_name = _normalize_rel_path(str(image.get("file_name") or ""))
                    if image_id in replacement_image_ids or file_name in replacement_file_names:
                        if image_id is not None:
                            removed_image_ids.add(image_id)
                        continue
                    kept_images.append(image)

                kept_annotations = [
                    annotation
                    for annotation in existing_data.get("annotations", [])
                    if annotation.get("image_id") not in removed_image_ids
                ]
                coco_data["images"] = kept_images + coco_data["images"]
                coco_data["annotations"] = kept_annotations + coco_data["annotations"]
            except Exception as exc:
                print(f"Could not merge existing COCO file {coco_path}: {exc}")

        with open(coco_path, 'w') as f:
            dump_indented(coco_data, f, indent=4)
        
        return True
    except Exception as e:
        print(f"Error exporting to COCO format: {e}")
        return False


def export_annotations_to_voc(
    annotations: Dict,
    output_dir: str,
    class_labels: List[str],
    dataset_path: str,
    include_segmentation: bool = True,
    variant_prefix: Optional[str] = None,
) -> bool:
    """
    Export annotations to Pascal VOC format.
    
        - Bounding boxes are saved as XML files under output/bbox/voc/
        - Segmentation masks (from polygons) are saved as PNG images under
            output/mask/voc/SegmentationClass/ and output/mask/voc/SegmentationObject/
    - The <segmented> tag indicates whether a mask exists
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save VOC XML files (default/fallback)
        class_labels (list): List of class labels
        dataset_path (str): Path to the dataset (enables split-aware saving)
        include_segmentation (bool): If True, export polygon masks as images
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        import xml.etree.ElementTree as ET
        from xml.dom import minidom
        import cv2
        
        os.makedirs(output_dir, exist_ok=True)
        output_root = os.path.dirname(os.path.dirname(output_dir))
        
        for image_path, data in annotations.items():
            base_output = output_root
            dataset_path_str = str(dataset_path) if dataset_path else None
            if dataset_path_str and image_path.startswith(dataset_path_str):
                rel_path = os.path.relpath(image_path, dataset_path_str)
                base_output = resolve_dataset_export_dir(
                    dataset_path_str, rel_path, "output", use_split_dirs=True
                )

            if variant_prefix:
                xml_target_dir = os.path.join(base_output, variant_prefix, "bbox", "voc")
                seg_class_target_dir = os.path.join(base_output, variant_prefix, "mask", "voc", "SegmentationClass")
                seg_object_target_dir = os.path.join(base_output, variant_prefix, "mask", "voc", "SegmentationObject")
            else:
                xml_target_dir = os.path.join(base_output, "bbox", "voc")
                seg_class_target_dir = os.path.join(base_output, "mask", "voc", "SegmentationClass")
                seg_object_target_dir = os.path.join(base_output, "mask", "voc", "SegmentationObject")
            
            os.makedirs(xml_target_dir, exist_ok=True)

            if not os.path.exists(image_path):
                continue
            
            img_width, img_height, _, _, img_depth = _exif_corrected_image_geometry(image_path)
            if not img_width or not img_height:
                continue
            
            root = ET.Element('annotation')
            
            if dataset_path_str and image_path.startswith(dataset_path_str):
                rel_path = os.path.relpath(image_path, dataset_path_str)
                folder_name = os.path.dirname(rel_path).split(os.sep)[0] if os.sep in os.path.dirname(rel_path) else "images"
            else:
                folder_name = os.path.basename(os.path.dirname(image_path))
            ET.SubElement(root, 'folder').text = folder_name
            
            filename = os.path.basename(image_path)
            base_name = os.path.splitext(filename)[0]
            ET.SubElement(root, 'filename').text = filename
            
            ET.SubElement(root, 'path').text = image_path
            
            source = ET.SubElement(root, 'source')
            ET.SubElement(source, 'database').text = 'Unknown'
            
            size = ET.SubElement(root, 'size')
            ET.SubElement(size, 'width').text = str(img_width)
            ET.SubElement(size, 'height').text = str(img_height)
            ET.SubElement(size, 'depth').text = str(img_depth)
            
            boxes, labels, polygons, polygon_labels = extract_annotation_data(data)

            valid_seg_items: List[Tuple[List[Tuple[int, int]], str]] = []
            valid_seg_indices: List[int] = []
            if include_segmentation and polygons:
                for polygon_index, (polygon, label) in enumerate(zip(polygons, polygon_labels)):
                    if not label or label not in class_labels:
                        continue
                    if not polygon or len(polygon) < 3:
                        continue
                    valid_seg_items.append((polygon, label))
                    valid_seg_indices.append(polygon_index)

            has_segmentation = len(valid_seg_items) > 0
            has_boxes = boxes and len(boxes) > 0
            box_instance_ids, polygon_instance_ids = extract_annotation_instance_ids(data)

            # Parts of one instance (same positive instance id and label) form
            # one VOC object and one SegmentationObject id.
            seg_objects: List[Tuple[str, List[List[Tuple[int, int]]]]] = []
            seg_object_index: Dict[object, int] = {}
            for polygon_index, (polygon, label) in zip(valid_seg_indices, valid_seg_items):
                try:
                    part_instance_id = int(polygon_instance_ids[polygon_index] or 0) if polygon_index < len(polygon_instance_ids) else 0
                except (TypeError, ValueError):
                    part_instance_id = 0
                object_key = ("instance", part_instance_id, label) if part_instance_id > 0 else ("polygon", polygon_index)
                if object_key not in seg_object_index:
                    seg_object_index[object_key] = len(seg_objects)
                    seg_objects.append((label, []))
                seg_objects[seg_object_index[object_key]][1].append(polygon)
            
            ET.SubElement(root, 'segmented').text = '1' if has_segmentation else '0'
            
            if has_segmentation:
                # Keep XML object order aligned with SegmentationObject ids.
                xml_boxes = []
                for _, parts in seg_objects:
                    part_boxes = [polygon_to_bbox(part) for part in parts]
                    xml_boxes.append([
                        min(b[0] for b in part_boxes),
                        min(b[1] for b in part_boxes),
                        max(b[2] for b in part_boxes),
                        max(b[3] for b in part_boxes),
                    ])
                xml_labels = [label for label, _ in seg_objects]
                # Boxes not tied to an exported polygon follow the segmented
                # objects, so object i still maps to SegmentationObject id i.
                linked_instance_ids = {
                    int(polygon_instance_ids[i])
                    for i in valid_seg_indices
                    if i < len(polygon_instance_ids) and int(polygon_instance_ids[i] or 0) > 0
                }
                segment_bounds = [(_int_box(box), label) for box, label in zip(xml_boxes, xml_labels)]
                for box_index, (box, label) in enumerate(zip(boxes or [], labels or [])):
                    instance_id = int(box_instance_ids[box_index] or 0) if box_index < len(box_instance_ids) else 0
                    if instance_id > 0 and instance_id in linked_instance_ids:
                        continue
                    if not isinstance(box, (list, tuple)) or len(box) < 4:
                        continue
                    bounds = _int_box(box)
                    if any(
                        (not label or label == segment_label) and _boxes_match(bounds, segment_box)
                        for segment_box, segment_label in segment_bounds
                    ):
                        continue
                    xml_boxes.append(box)
                    xml_labels.append(label)
            elif has_boxes:
                xml_boxes = boxes
                xml_labels = labels
            else:
                xml_boxes = []
                xml_labels = []
            
            for box, label in zip(xml_boxes, xml_labels):
                if not label or label not in class_labels:
                    continue

                x1 = max(0, min(img_width - 1, int(round(float(box[0])))))
                y1 = max(0, min(img_height - 1, int(round(float(box[1])))))
                x2 = max(0, min(img_width - 1, int(round(float(box[2])))))
                y2 = max(0, min(img_height - 1, int(round(float(box[3])))))
                if x2 <= x1 or y2 <= y1:
                    continue
                
                obj = ET.SubElement(root, 'object')
                ET.SubElement(obj, 'name').text = label
                ET.SubElement(obj, 'pose').text = 'Unspecified'
                ET.SubElement(obj, 'truncated').text = '0'
                ET.SubElement(obj, 'difficult').text = '0'
                
                bndbox = ET.SubElement(obj, 'bndbox')
                ET.SubElement(bndbox, 'xmin').text = str(x1)
                ET.SubElement(bndbox, 'ymin').text = str(y1)
                ET.SubElement(bndbox, 'xmax').text = str(x2)
                ET.SubElement(bndbox, 'ymax').text = str(y2)
            
            if has_segmentation:
                os.makedirs(seg_class_target_dir, exist_ok=True)
                os.makedirs(seg_object_target_dir, exist_ok=True)

                class_mask = np.zeros((img_height, img_width), dtype=np.uint8)
                object_mask = np.zeros((img_height, img_width), dtype=np.uint8)

                for instance_id, (label, parts) in enumerate(seg_objects, start=1):
                    # Standard VOC: class value = index in the dataset class
                    # list + 1, matching the palette below and the multiclass
                    # mask (255 stays reserved for void/overlap).
                    class_idx = min(class_labels.index(label) + 1, 254)
                    object_idx = instance_id if instance_id <= 254 else 254
                    filled = np.zeros((img_height, img_width), dtype=np.uint8)
                    for polygon in parts:
                        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.fillPoly(filled, [pts], 1)
                    region = filled > 0

                    class_overlap = region & (class_mask > 0) & (class_mask != class_idx) & (class_mask != 255)
                    class_mask[(class_mask == 0) & region] = class_idx
                    class_mask[class_overlap] = 255

                    object_overlap = region & (object_mask > 0) & (object_mask != object_idx) & (object_mask != 255)
                    object_mask[(object_mask == 0) & region] = object_idx
                    object_mask[object_overlap] = 255

                class_mask_pil = Image.fromarray(class_mask, mode='P')
                palette = [0, 0, 0]
                colors = [
                    (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128),
                    (128, 0, 128), (0, 128, 128), (128, 128, 128), (64, 0, 0),
                ]
                for i in range(len(class_labels)):
                    color = colors[i % len(colors)]
                    palette.extend(color)
                palette.extend([0] * (256 * 3 - len(palette)))
                class_mask_pil.putpalette(palette)
                
                class_mask_path = os.path.join(seg_class_target_dir, f"{base_name}.png")
                class_mask_pil.save(class_mask_path)

                object_mask_path = os.path.join(seg_object_target_dir, f"{base_name}.png")
                Image.fromarray(object_mask, mode='L').save(object_mask_path)
            
            xml_str = ET.tostring(root, encoding='unicode')
            dom = minidom.parseString(xml_str)
            pretty_xml = dom.toprettyxml(indent='  ')
            
            pretty_xml = '\n'.join([line for line in pretty_xml.split('\n') if line.strip()])
            
            xml_path = os.path.join(xml_target_dir, f"{base_name}.xml")
            
            with open(xml_path, 'w', encoding='utf-8') as f:
                f.write(pretty_xml)
        
        return True
    except Exception as e:
        print(f"Error exporting to Pascal VOC format: {e}")
        import traceback
        traceback.print_exc()
        return False


def export_mask_from_polygons(
    polygons: List[List[Tuple[int, int]]],
    polygon_labels: List[str],
    class_labels: List[str],
    image_width: int,
    image_height: int,
    output_path: str,
    mask_type: str = "multiclass",
    instance_ids: Optional[List[int]] = None,
) -> bool:
    """
    Export a mask image from polygons.
    
    Args:
        polygons: List of polygons
        polygon_labels: Labels for each polygon
        class_labels: Master list of class names
        image_width: Width of output mask
        image_height: Height of output mask
        output_path: Path to save the mask PNG
        mask_type: One of "binary", "multiclass", "instance", "instance_rgb"
        
    Returns:
        bool: True if successful
    """
    from PIL import Image
    
    try:
        if mask_type == "binary":
            mask_array = polygons_to_binary_mask(polygons, image_width, image_height, output_value=255)
            mode = "L"
        elif mask_type == "multiclass":
            mask_array = polygons_to_multiclass_mask(
                polygons, polygon_labels, class_labels, image_width, image_height
            )
            mode = "I;16" if mask_array.dtype == np.uint16 else "L"
        elif mask_type == "instance":
            mask_array = polygons_to_instance_mask(polygons, image_width, image_height, instance_ids)
            mode = "I;16"
        elif mask_type == "instance_rgb":
            mask_array = polygons_to_instance_rgb(polygons, image_width, image_height, instance_ids)
            mode = "RGB"
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(mask_array, mode=mode).save(output_path)
        return True
        
    except Exception as e:
        print(f"Error exporting mask: {e}")
        return False


def export_annotations_to_metadata_json(
    dataset_path: str,
    images_by_split: Dict[str, List[str]],
    collected_by_split: Dict[str, Dict[str, Dict[str, object]]],
    output_path: str,
    source_dataset_id: Optional[str] = None,
    mapping_version: str = DEFAULT_MAPPING_VERSION,
    taxonomy_version: str = DEFAULT_TAXONOMY_VERSION,
    protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    annotation_release_version: str = DEFAULT_ANNOTATION_RELEASE_VERSION,
    merge_existing: bool = False,
    existing_metadata_path: Optional[str] = None,
) -> bool:
    """
    Export per-annotation metadata as a single JSON file.

    The file contains one unified annotation record per box/polygon with
    label, geometry, instance id, and quality attributes.
    """
    try:
        dataset_root = os.path.normpath(str(dataset_path))
        dataset_id = str(source_dataset_id or _default_source_dataset_id(dataset_root))
        processed_image_ids: set[str] = set()
        images_payload: List[Dict[str, object]] = []
        annotations_payload: List[Dict[str, object]] = []

        mapping_v = str(mapping_version or DEFAULT_MAPPING_VERSION).strip() or DEFAULT_MAPPING_VERSION
        taxonomy_v = str(taxonomy_version or DEFAULT_TAXONOMY_VERSION).strip() or DEFAULT_TAXONOMY_VERSION
        protocol_v = str(protocol_version or DEFAULT_PROTOCOL_VERSION).strip() or DEFAULT_PROTOCOL_VERSION
        release_v = (
            str(annotation_release_version or DEFAULT_ANNOTATION_RELEASE_VERSION).strip()
            or DEFAULT_ANNOTATION_RELEASE_VERSION
        )

        def _norm_attr(values: List[str], idx: int) -> str:
            if idx < len(values):
                value = str(values[idx] or "").strip()
                if value:
                    return value
            return "unknown"

        for split, split_images in images_by_split.items():
            split_name = split if split else "root"
            split_annotations = collected_by_split.get(split, {})
            for fname in split_images:
                image_id = fname.replace("\\", "/")
                if image_id in processed_image_ids:
                    continue
                processed_image_ids.add(image_id)

                images_payload.append(
                    {
                        "dataset_id": dataset_id,
                        "image_id": image_id,
                        "global_image_id": _global_image_id(dataset_id, image_id),
                        "file_name": os.path.basename(image_id),
                        "split": split_name,
                    }
                )

                image_path = os.path.normpath(os.path.join(dataset_root, fname))
                data = split_annotations.get(image_path)
                if not data:
                    continue

                boxes = list(data.get("boxes", []) or [])
                labels = list(data.get("labels", []) or [])
                box_ids = list(data.get("box_instance_ids", []) or [])
                box_sev = list(data.get("box_severity", []) or [])
                box_vis = list(data.get("box_visibility", []) or [])
                box_conf = list(data.get("box_confidence", []) or [])
                box_repair_condition = list(data.get("box_repair_condition", []) or [])
                box_crack_type = list(data.get("box_crack_type", []) or [])
                box_needs_review = [bool(v) for v in list(data.get("box_needs_review", []) or [])]
                box_candidate_classes = list(data.get("box_candidate_classes", []) or [])
                box_review_status = list(data.get("box_review_status", []) or [])
                box_original_labels = list(data.get("box_original_labels", []) or [])
                box_original_formats = list(data.get("box_original_formats", []) or [])
                box_provenance = list(data.get("box_provenance", []) or [])

                polygons = list(data.get("polygons", []) or [])
                polygon_labels = list(data.get("polygon_labels", []) or [])
                polygon_ids = list(data.get("polygon_instance_ids", []) or [])
                polygon_sev = list(data.get("polygon_severity", []) or [])
                polygon_vis = list(data.get("polygon_visibility", []) or [])
                polygon_conf = list(data.get("polygon_confidence", []) or [])
                polygon_repair_condition = list(data.get("polygon_repair_condition", []) or [])
                polygon_crack_type = list(data.get("polygon_crack_type", []) or [])
                polygon_needs_review = [bool(v) for v in list(data.get("polygon_needs_review", []) or [])]
                polygon_candidate_classes = list(data.get("polygon_candidate_classes", []) or [])
                polygon_review_status = list(data.get("polygon_review_status", []) or [])
                polygon_original_labels = list(data.get("polygon_original_labels", []) or [])
                polygon_original_formats = list(data.get("polygon_original_formats", []) or [])
                polygon_provenance = list(data.get("polygon_provenance", []) or [])

                def _norm_candidates(values: List[List[str]], idx: int) -> List[str]:
                    if idx >= len(values):
                        return []
                    raw = values[idx]
                    if not isinstance(raw, (list, tuple)):
                        return []
                    cleaned: List[str] = []
                    seen = set()
                    for item in raw:
                        text = str(item or "").strip()
                        if not text or text in seen:
                            continue
                        seen.add(text)
                        cleaned.append(text)
                    return cleaned

                def _norm_review_status(values: List[str], idx: int) -> str:
                    if idx < len(values):
                        status = str(values[idx] or "").strip().lower()
                        if status == "reviewed":
                            return "reviewed"
                    return "not_reviewed"

                def _optional_provenance(values: List[object], idx: int) -> Optional[dict]:
                    if idx >= len(values) or values[idx] is None:
                        return None
                    value = provenance_from_value(values[idx])
                    return value.to_dict() if value.origin != "unknown" or value.ai_assisted or value.model_id or value.initial_score is not None else None

                for idx, box in enumerate(boxes):
                    if not isinstance(box, (list, tuple)) or len(box) < 4:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box[:4]]
                    label = str(labels[idx]).strip() if idx < len(labels) else ""
                    inst = int(box_ids[idx]) if idx < len(box_ids) and int(box_ids[idx]) > 0 else 0
                    image_gid = _global_image_id(dataset_id, image_id)
                    geometry_payload = {"bbox_xyxy": [x1, y1, x2, y2]}
                    global_annotation_id = metadata_annotation_id(
                        dataset_id, image_id, "bbox", idx, label, inst, geometry_payload
                    )
                    original_label = str(box_original_labels[idx]).strip() if idx < len(box_original_labels) else label
                    original_format = str(box_original_formats[idx]).strip() if idx < len(box_original_formats) else "unknown"
                    annotations_payload.append(
                        {
                            "dataset_id": dataset_id,
                            "image_id": image_id,
                            "global_image_id": image_gid,
                            "annotation_id": global_annotation_id,
                            "annotation_format": "bbox",
                            "canonical_label": label,
                            "original_label": original_label,
                            "original_format": original_format,
                            "instance_id": inst,
                            "geometry": geometry_payload,
                            "severity": _norm_attr(box_sev, idx),
                            "visibility": _norm_attr(box_vis, idx),
                            "confidence": _norm_attr(box_conf, idx),
                            "repair_condition": _norm_attr(box_repair_condition, idx),
                            "crack_type": _norm_attr(box_crack_type, idx),
                            "needs_review": bool(box_needs_review[idx]) if idx < len(box_needs_review) else False,
                            "candidate_classes": _norm_candidates(box_candidate_classes, idx),
                            "review_status": _norm_review_status(box_review_status, idx),
                            "source_dataset_id": dataset_id,
                            "mapping_version": mapping_v,
                            "taxonomy_version": taxonomy_v,
                            "protocol_version": protocol_v,
                            "annotation_release_version": release_v,
                            **({"provenance": _optional_provenance(box_provenance, idx)} if _optional_provenance(box_provenance, idx) else {}),
                        }
                    )

                for idx, polygon in enumerate(polygons):
                    if not isinstance(polygon, list) or len(polygon) < 3:
                        continue
                    label = str(polygon_labels[idx]).strip() if idx < len(polygon_labels) else ""
                    inst = int(polygon_ids[idx]) if idx < len(polygon_ids) and int(polygon_ids[idx]) > 0 else 0
                    polygon_points = []
                    for pt in polygon:
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            polygon_points.append([float(pt[0]), float(pt[1])])
                    if len(polygon_points) < 3:
                        continue
                    bbox = polygon_to_bbox([(float(pt[0]), float(pt[1])) for pt in polygon_points])
                    image_gid = _global_image_id(dataset_id, image_id)
                    geometry_payload = {
                        "polygon": polygon_points,
                        "bbox_xyxy": [float(v) for v in bbox],
                    }
                    global_annotation_id = metadata_annotation_id(
                        dataset_id, image_id, "polygon", idx, label, inst, geometry_payload
                    )
                    original_label = str(polygon_original_labels[idx]).strip() if idx < len(polygon_original_labels) else label
                    original_format = str(polygon_original_formats[idx]).strip() if idx < len(polygon_original_formats) else "unknown"
                    annotations_payload.append(
                        {
                            "dataset_id": dataset_id,
                            "image_id": image_id,
                            "global_image_id": image_gid,
                            "annotation_id": global_annotation_id,
                            "annotation_format": "instance_mask",
                            "canonical_label": label,
                            "original_label": original_label,
                            "original_format": original_format,
                            "instance_id": inst,
                            "geometry": geometry_payload,
                            "severity": _norm_attr(polygon_sev, idx),
                            "visibility": _norm_attr(polygon_vis, idx),
                            "confidence": _norm_attr(polygon_conf, idx),
                            "repair_condition": _norm_attr(polygon_repair_condition, idx),
                            "crack_type": _norm_attr(polygon_crack_type, idx),
                            "needs_review": bool(polygon_needs_review[idx]) if idx < len(polygon_needs_review) else False,
                            "candidate_classes": _norm_candidates(polygon_candidate_classes, idx),
                            "review_status": _norm_review_status(polygon_review_status, idx),
                            "source_dataset_id": dataset_id,
                            "mapping_version": mapping_v,
                            "taxonomy_version": taxonomy_v,
                            "protocol_version": protocol_v,
                            "annotation_release_version": release_v,
                            **({"provenance": _optional_provenance(polygon_provenance, idx)} if _optional_provenance(polygon_provenance, idx) else {}),
                        }
                    )

        if merge_existing:
            merge_source = existing_metadata_path or output_path
            if os.path.exists(merge_source):
                with open(merge_source, "r", encoding="utf-8") as f:
                    existing_payload = json.load(f)
                if (
                    not isinstance(existing_payload, dict)
                    or not isinstance(existing_payload.get("images"), list)
                    or not isinstance(existing_payload.get("annotations"), list)
                    or any(not isinstance(image, dict) for image in existing_payload["images"])
                    or any(
                        not isinstance(annotation, dict)
                        for annotation in existing_payload["annotations"]
                    )
                ):
                    raise ValueError(
                        f"Existing metadata file has an invalid structure: {merge_source}"
                    )

                replacement_image_ids = {
                    str(image.get("image_id") or "").replace("\\", "/")
                    for image in images_payload
                    if str(image.get("image_id") or "").strip()
                }
                kept_images = [
                    image
                    for image in existing_payload["images"]
                    if str(image.get("image_id") or "").replace("\\", "/")
                    not in replacement_image_ids
                ]
                kept_annotations = [
                    annotation
                    for annotation in existing_payload["annotations"]
                    if str(annotation.get("image_id") or "").replace("\\", "/")
                    not in replacement_image_ids
                ]
                images_payload = kept_images + images_payload
                annotations_payload = kept_annotations + annotations_payload

        metadata_payload = {
            "version": "1.0.0",
            "generated_at": datetime.now().isoformat(),
            "dataset_id": dataset_id,
            "source_dataset_id": dataset_id,
            "mapping_version": mapping_v,
            "taxonomy_version": taxonomy_v,
            "protocol_version": protocol_v,
            "annotation_release_version": release_v,
            "provenance": {
                "source_dataset_id": dataset_id,
                "mapping_version": mapping_v,
                "taxonomy_version": taxonomy_v,
                "protocol_version": protocol_v,
                "annotation_release_version": release_v,
            },
            "image_count": len(images_payload),
            "annotation_count": len(annotations_payload),
            "images": images_payload,
            "annotations": annotations_payload,
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            dump_indented(metadata_payload, f, indent=2)
        return True
    except Exception as e:
        print(f"Error exporting metadata JSON: {e}")
        return False


def export_split_manifests(
    dataset_path: str,
    images_by_split: Dict[str, List[str]],
    collected_by_split: Dict[str, Dict[str, Dict[str, object]]],
    output_dir: str,
    source_dataset_id: Optional[str] = None,
    mapping_version: str = DEFAULT_MAPPING_VERSION,
    taxonomy_version: str = DEFAULT_TAXONOMY_VERSION,
    protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    annotation_release_version: str = DEFAULT_ANNOTATION_RELEASE_VERSION,
) -> bool:
    """
    Write split manifests and release-level leakage checks.

    Output:
      - output/manifests/<split>_manifest.json
      - output/manifests/release_manifest.json
    """
    try:
        dataset_root = os.path.normpath(str(dataset_path))
        dataset_id = str(source_dataset_id or _default_source_dataset_id(dataset_root))
        mapping_v = str(mapping_version or DEFAULT_MAPPING_VERSION).strip() or DEFAULT_MAPPING_VERSION
        taxonomy_v = str(taxonomy_version or DEFAULT_TAXONOMY_VERSION).strip() or DEFAULT_TAXONOMY_VERSION
        protocol_v = str(protocol_version or DEFAULT_PROTOCOL_VERSION).strip() or DEFAULT_PROTOCOL_VERSION
        release_v = (
            str(annotation_release_version or DEFAULT_ANNOTATION_RELEASE_VERSION).strip()
            or DEFAULT_ANNOTATION_RELEASE_VERSION
        )

        manifest_dir = os.path.join(output_dir, "manifests")
        os.makedirs(manifest_dir, exist_ok=True)

        release_payload: Dict[str, object] = {
            "version": "1.0.0",
            "generated_at": datetime.now().isoformat(),
            "source_dataset_id": dataset_id,
            "mapping_version": mapping_v,
            "taxonomy_version": taxonomy_v,
            "protocol_version": protocol_v,
            "annotation_release_version": release_v,
            "splits": {},
            "leakage_checks": {},
        }

        image_id_to_splits: Dict[str, set] = {}
        content_hash_to_refs: Dict[str, List[Dict[str, str]]] = {}

        for split in sorted(images_by_split.keys()):
            split_images = sorted(images_by_split.get(split, []) or [])
            split_name = split if split else "root"
            split_annotations = collected_by_split.get(split, {})
            split_records: List[Dict[str, object]] = []
            total_boxes = 0
            total_polygons = 0

            for rel_path in split_images:
                rel_norm = _normalize_rel_path(rel_path)
                image_path = os.path.normpath(os.path.join(dataset_root, rel_path))
                image_gid = _global_image_id(dataset_id, rel_norm)
                image_id_to_splits.setdefault(image_gid, set()).add(split_name)

                content_hash = ""
                if os.path.exists(image_path):
                    try:
                        h = hashlib.sha1()
                        with open(image_path, "rb") as f:
                            while True:
                                chunk = f.read(1024 * 1024)
                                if not chunk:
                                    break
                                h.update(chunk)
                        content_hash = h.hexdigest()
                        content_hash_to_refs.setdefault(content_hash, []).append(
                            {"split": split_name, "image_id": image_gid, "rel_path": rel_norm}
                        )
                    except Exception:
                        content_hash = ""

                data = split_annotations.get(os.path.normpath(image_path), {})
                box_count = len(list(data.get("boxes", []) or []))
                polygon_count = len(list(data.get("polygons", []) or []))
                total_boxes += box_count
                total_polygons += polygon_count
                split_records.append(
                    {
                        "global_image_id": image_gid,
                        "rel_path": rel_norm,
                        "file_name": os.path.basename(rel_norm),
                        "split": split_name,
                        "annotation_counts": {
                            "boxes": box_count,
                            "polygons": polygon_count,
                        },
                        "content_sha1": content_hash,
                    }
                )

            split_payload = {
                "version": "1.0.0",
                "generated_at": datetime.now().isoformat(),
                "source_dataset_id": dataset_id,
                "split": split_name,
                "mapping_version": mapping_v,
                "taxonomy_version": taxonomy_v,
                "protocol_version": protocol_v,
                "annotation_release_version": release_v,
                "image_count": len(split_records),
                "annotation_counts": {
                    "boxes": total_boxes,
                    "polygons": total_polygons,
                },
                "images": split_records,
            }
            split_manifest_path = os.path.join(manifest_dir, f"{split_name}_manifest.json")
            with open(split_manifest_path, "w", encoding="utf-8") as f:
                json.dump(split_payload, f, indent=2)

            release_payload["splits"][split_name] = {
                "manifest_path": os.path.relpath(split_manifest_path, output_dir).replace("\\", "/"),
                "image_count": len(split_records),
                "annotation_counts": {
                    "boxes": total_boxes,
                    "polygons": total_polygons,
                },
            }

        split_leaks = [
            {"global_image_id": gid, "splits": sorted(list(splits))}
            for gid, splits in image_id_to_splits.items()
            if len(splits) > 1
        ]
        content_leaks = []
        for content_hash, refs in content_hash_to_refs.items():
            splits = sorted({ref["split"] for ref in refs})
            if len(splits) <= 1:
                continue
            content_leaks.append(
                {
                    "content_sha1": content_hash,
                    "splits": splits,
                    "examples": refs[:10],
                }
            )

        leakage_checks = {
            "split_id_overlap_count": len(split_leaks),
            "content_overlap_count": len(content_leaks),
            "split_id_overlaps": split_leaks,
            "content_overlaps": content_leaks,
            "passed": (len(split_leaks) == 0 and len(content_leaks) == 0),
        }
        release_payload["leakage_checks"] = leakage_checks

        release_manifest_path = os.path.join(manifest_dir, "release_manifest.json")
        with open(release_manifest_path, "w", encoding="utf-8") as f:
            json.dump(release_payload, f, indent=2)
        return True
    except Exception as e:
        print(f"Error exporting split manifests: {e}")
        return False


def _int_box(box) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(float(v)) for v in box[:4])
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _boxes_match(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    """Whether two integer boxes describe the same object.

    Uses the reopen reconciliation rule (edges within 2px, IoU or mutual
    coverage >= 0.85) plus the COCO bbox exporter's de-duplication rule: one
    box containing the other (1px tolerance) with an area ratio >= 0.6, as for
    a prompt box drawn slightly around its segmented crack.
    """
    if all(abs(p - q) <= 2 for p, q in zip(a, b)):
        return True
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return False
    inter = float(inter_w * inter_h)
    area_a = float((a[2] - a[0]) * (a[3] - a[1]))
    area_b = float((b[2] - b[0]) * (b[3] - b[1]))
    if area_a <= 0 or area_b <= 0:
        return False
    iou = inter / max(1.0, area_a + area_b - inter)
    if iou >= 0.85 or (inter / max(1.0, area_a) >= 0.85 and inter / max(1.0, area_b) >= 0.85):
        return True

    def _contains(outer, inner) -> bool:
        return (
            inner[0] >= outer[0] - 1
            and inner[1] >= outer[1] - 1
            and inner[2] <= outer[2] + 1
            and inner[3] <= outer[3] + 1
        )

    return min(area_a, area_b) / max(area_a, area_b) >= 0.6 and (_contains(a, b) or _contains(b, a))


def _load_file_boxes(
    ann_files: Dict[str, Tuple[str, str]],
    fname: str,
    image_width: Optional[int],
    image_height: Optional[int],
    class_labels: List[str],
    labels_from_dataset: Any,
) -> Tuple[List[List[float]], List[str], str]:
    """Load box annotations with the same priority as reopening an image."""
    loaders: List[Tuple[str, Callable[[], Tuple[List, List[str]]]]] = []
    if "COCO_SEG" in ann_files and "COCO" in ann_files:
        # COCO instance boxes stay paired with their segmentation geometry.
        loaders.append(("coco", lambda: load_coco_annotations(
            ann_files["COCO"][0], fname, include_segmentation_bboxes=True
        )[:2]))
    if "YOLO_BBOX" in ann_files and image_width and image_height:
        loaders.append(("yolo_bbox", lambda: load_yolo_annotations(
            ann_files["YOLO_BBOX"][0], image_width, image_height, class_labels, labels_from_dataset
        )[:2]))
    if "VOC" in ann_files:
        loaders.append(("voc", lambda: load_voc_annotations(ann_files["VOC"][0])[:2]))
    if "COCO" in ann_files:
        loaders.append(("coco", lambda: load_coco_annotations(
            ann_files["COCO"][0], fname, include_segmentation_bboxes=True
        )[:2]))
    for source_format, load in loaders:
        try:
            boxes, labels = load()
        except Exception as exc:
            logger.warning("Could not load %s boxes for '%s': %s", source_format, fname, exc)
            continue
        if boxes:
            labels = list(labels or [])
            labels.extend("" for _ in range(len(boxes) - len(labels)))
            return [list(box) for box in boxes], [str(v or "") for v in labels[: len(boxes)]], source_format
    return [], [], "unknown"


def _reconcile_file_and_polygon_boxes(
    file_boxes: List[List[float]],
    file_labels: List[str],
    file_format: str,
    polygons: List[List[Tuple[int, int]]],
    polygon_labels: List[str],
    polygon_format: str,
    file_box_ids: Optional[List[int]] = None,
    polygon_ids: Optional[List[int]] = None,
) -> Tuple[List[List[float]], List[str], List[str], List[int], List[int]]:
    """Combine loaded boxes with polygon-derived boxes like reopening does.

    Polygons sharing a positive instance id (restored from the sidecar) form
    one object whose bounds span all parts. A file box with the same id, or
    one that geometrically matches the object (compatible label, see
    ``_boxes_match``), is that object's box and keeps its saved geometry;
    objects without a box get one derived from their bounds, and unmatched
    file boxes are kept as standalone boxes.

    Returns boxes, labels, per-box source formats and box/polygon instance
    ids (all 0 when no ids were supplied, as before).
    """
    box_ids_in = [int(v or 0) for v in (file_box_ids or [])]
    polygon_ids_in = [int(v or 0) for v in (polygon_ids or [])]
    have_ids = any(box_ids_in) or any(polygon_ids_in)
    next_id = max(box_ids_in + polygon_ids_in + [0]) + 1

    boxes = [list(box) for box in file_boxes]
    labels = [str(v or "").strip() for v in file_labels]
    formats = [file_format for _ in boxes]
    box_ids = [box_ids_in[j] if j < len(box_ids_in) else 0 for j in range(len(boxes))]
    out_polygon_ids = [0 for _ in polygons]
    file_bounds = [_int_box(box) for box in file_boxes]
    used: set = set()

    objects: Dict[object, List[int]] = {}
    for index in range(len(polygons)):
        instance_id = polygon_ids_in[index] if index < len(polygon_ids_in) else 0
        objects.setdefault(("instance", instance_id) if instance_id > 0 else ("polygon", index), []).append(index)

    for key, members in objects.items():
        part_boxes = [polygon_to_bbox(polygons[i]) for i in members]
        object_box = [
            min(b[0] for b in part_boxes),
            min(b[1] for b in part_boxes),
            max(b[2] for b in part_boxes),
            max(b[3] for b in part_boxes),
        ] if len(part_boxes) > 1 else part_boxes[0]
        object_bounds = _int_box(object_box)
        label = next((str(polygon_labels[i] or "").strip() for i in members if str(polygon_labels[i] or "").strip()), "")
        instance_id = key[1] if key[0] == "instance" else 0
        match = None
        if instance_id > 0:
            match = next((j for j in range(len(boxes)) if j not in used and j < len(file_bounds) and box_ids[j] == instance_id), None)
        if match is None:
            match = next(
                (
                    j
                    for j, bounds in enumerate(file_bounds)
                    if j not in used
                    and (not label or not labels[j] or label == labels[j])
                    and _boxes_match(object_bounds, bounds)
                ),
                None,
            )
        if have_ids and instance_id <= 0:
            instance_id = box_ids[match] if match is not None and box_ids[match] > 0 else next_id
            if instance_id == next_id:
                next_id += 1
        for i in members:
            out_polygon_ids[i] = instance_id
        if match is None:
            boxes.append(object_box)
            labels.append(label)
            formats.append(polygon_format)
            box_ids.append(instance_id)
            continue
        # The file box is the box that was saved (e.g. a prompt box drawn
        # around the crack); keep its geometry rather than the polygon bounds.
        used.add(match)
        labels[match] = labels[match] or label
        box_ids[match] = instance_id
    if have_ids:
        for j in range(len(box_ids)):
            if box_ids[j] <= 0:
                box_ids[j] = next_id
                next_id += 1
    return boxes, labels, formats, box_ids, out_polygon_ids


def sync_dataset_exports(*args: Any, **kwargs: Any) -> List[Tuple[str, bool, Optional[Exception]]]:
    """Sync selected exports for all dataset images (see ``_sync_dataset_exports``).

    Each COCO file read while collecting annotations is parsed once for the
    whole run instead of once per image.
    """
    dataset_path = kwargs.get("dataset_path") if kwargs else (args[0] if args else None)
    image_files = kwargs.get("image_files") if kwargs else (args[1] if len(args) > 1 else None)
    class_labels = kwargs.get("class_labels") if kwargs else (args[2] if len(args) > 2 else None)
    if not dataset_path or image_files is None or class_labels is None:
        with coco_annotation_cache():
            return _sync_dataset_exports(*args, **kwargs)

    from core.trainer.readiness import dataset_lifecycle_lock, synchronize_produced_app_output

    with dataset_lifecycle_lock(dataset_path):
        with coco_annotation_cache():
            results = _sync_dataset_exports(*args, **kwargs)
        if results and all(ok for _name, ok, _error in results):
            for rel_path in image_files:
                try:
                    synchronize_produced_app_output(dataset_path, rel_path, class_labels)
                except Exception as exc:
                    logger.warning(
                        "Trainer lifecycle sync was skipped for '%s': %s",
                        rel_path,
                        getattr(exc, "code", "metadata_error"),
                    )
        return results


def _sync_dataset_exports(
    dataset_path: str,
    image_files: List[str],
    class_labels: List[str],
    labels_from_dataset: Any,
    in_memory_annotations: Dict[str, Any],
    export_yolo: bool,
    export_coco: bool,
    export_voc: bool,
    export_mask_binary: bool,
    export_mask_multiclass: bool,
    export_mask_instance: bool,
    export_mask_instance_rgb: bool,
    export_severity_annotations: bool = False,
    export_metadata_json: bool = False,
    export_block_on_unresolved_review: bool = False,
    generate_split_manifests: bool = False,
    source_dataset_id: Optional[str] = None,
    mapping_version: str = DEFAULT_MAPPING_VERSION,
    taxonomy_version: str = DEFAULT_TAXONOMY_VERSION,
    protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    annotation_release_version: str = DEFAULT_ANNOTATION_RELEASE_VERSION,
    export_yolo_bbox: Optional[bool] = None,
    export_yolo_seg: Optional[bool] = None,
    export_voc_bbox: Optional[bool] = None,
    export_voc_seg: Optional[bool] = None,
    min_area: int = 0,
    simplify_factor: float = 0.0007,
    incremental_shared_exports: bool = False,
    on_image_progress: Optional[Callable[[int, int], None]] = None,
    on_split_stage: Optional[Callable[[str, str], None]] = None,
    metadata_merge_source_path: Optional[str] = None,
) -> List[Tuple[str, bool, Optional[Exception]]]:
    """Sync selected exports for all dataset images.

    Collects annotations per image/split (segmentation-first), overlays in-memory edits,
    then runs selected exporters (YOLO/COCO/VOC/masks) split-by-split.
    """

    def _split_key(fname: str) -> str:
        return image_output_group(fname)

    def _normalize_review_status(values: List[str], count: int) -> List[str]:
        out = []
        for raw in list(values or []):
            status = str(raw or "").strip().lower()
            out.append("reviewed" if status == "reviewed" else "not_reviewed")
        if len(out) < count:
            out.extend(["not_reviewed" for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out

    def _normalize_candidate_classes(values: List[List[str]], count: int) -> List[List[str]]:
        out: List[List[str]] = []
        for raw in list(values or []):
            if isinstance(raw, (list, tuple)):
                cleaned: List[str] = []
                seen = set()
                for item in raw:
                    text = str(item or "").strip()
                    if not text or text in seen:
                        continue
                    seen.add(text)
                    cleaned.append(text)
                out.append(cleaned)
            else:
                out.append([])
        if len(out) < count:
            out.extend([[] for _ in range(count - len(out))])
        elif len(out) > count:
            out = out[:count]
        return out

    metadata_payload_cache: Dict[str, Optional[Dict[str, List[dict]]]] = {}

    def _existing_metadata_records(relative_image_path: str) -> List[dict]:
        image_key = _normalize_rel_path(relative_image_path)
        read_dirs = resolve_dataset_export_read_dirs(
            dataset_path, relative_image_path, "output", use_split_dirs=True
        )
        read_dirs.append(os.path.join(dataset_path, "output"))
        seen_paths = set()
        for output_dir in read_dirs:
            metadata_path = os.path.normpath(os.path.join(output_dir, "METADATA.json"))
            if metadata_path in seen_paths:
                continue
            seen_paths.add(metadata_path)
            if metadata_path not in metadata_payload_cache:
                if not os.path.exists(metadata_path):
                    metadata_payload_cache[metadata_path] = None
                else:
                    try:
                        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                            payload = json.load(metadata_file)
                        records_by_image: Dict[str, List[dict]] = {}
                        records = payload.get("annotations", []) if isinstance(payload, dict) else []
                        if isinstance(records, list):
                            for record in records:
                                if not isinstance(record, dict):
                                    continue
                                record_image = _normalize_rel_path(record.get("image_id", ""))
                                if record_image:
                                    records_by_image.setdefault(record_image, []).append(record)
                        metadata_payload_cache[metadata_path] = records_by_image
                    except Exception as exc:
                        logger.warning("Failed to read metadata overlay '%s': %s", metadata_path, exc)
                        metadata_payload_cache[metadata_path] = None
            records_by_image = metadata_payload_cache[metadata_path]
            if not isinstance(records_by_image, dict):
                continue
            matching = records_by_image.get(image_key, [])
            if matching:
                return matching
        return []

    def _restore_instance_ids(
        relative_image_path: str,
        file_boxes: List[List[float]],
        file_box_labels: List[str],
        polygons: List[List[Tuple[int, int]]],
        polygon_labels: List[str],
        raster_geometry: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Recorded instance ids for disk shapes (disk formats drop them)."""
        records = _existing_metadata_records(relative_image_path)

        def _record_id(record: dict) -> int:
            try:
                value = int(record.get("instance_id") or 0)
            except (TypeError, ValueError):
                return 0
            return value if value > 0 else 0

        if not any(_record_id(r) for r in records):
            return [], []
        image_key = _normalize_rel_path(relative_image_path)

        def _ids(kind: str, geometries: List, geometry_labels: List[str]) -> List[int]:
            kind_records = [
                r for r in records
                if (str(r.get("annotation_format", "")).strip().lower() == "bbox") == (kind == "bbox")
                and str(r.get("annotation_format", "")).strip().lower() in {"bbox", "instance_mask", "polygon"}
            ]
            if not geometries or not kind_records:
                return [0 for _ in geometries]
            result = match_review_metadata(
                kind=kind,
                geometries=list(geometries),
                labels=list(geometry_labels),
                instance_ids=[],
                records=kind_records,
                source_dataset_id=resolved_source_dataset_id,
                image_id=image_key,
            )
            matches = dict(result.matches)
            if raster_geometry and kind == "polygon":
                matches.update(
                    match_raster_metadata(
                        kind=kind,
                        geometries=list(geometries),
                        labels=list(geometry_labels),
                        records=kind_records,
                        result=result,
                    )
                )
            return [_record_id(kind_records[matches[i]]) if i in matches else 0 for i in range(len(geometries))]

        return _ids("bbox", file_boxes, file_box_labels), _ids("polygon", polygons, polygon_labels)

    def _overlay_existing_metadata(
        data: Dict[str, object],
        relative_image_path: str,
        raster_geometry: bool = False,
    ) -> None:
        records = _existing_metadata_records(relative_image_path)
        if not records:
            return
        box_records: List[dict] = []
        polygon_records: List[dict] = []
        for record in records:
            annotation_format = str(record.get("annotation_format", "")).strip().lower()
            if annotation_format == "bbox":
                box_records.append(record)
            elif annotation_format in {"instance_mask", "polygon"}:
                polygon_records.append(record)

        image_key = _normalize_rel_path(relative_image_path)
        box_result = match_review_metadata(
            kind="bbox",
            geometries=list(data.get("boxes", []) or []),
            labels=list(data.get("labels", []) or []),
            instance_ids=list(data.get("box_instance_ids", []) or []),
            records=box_records,
            source_dataset_id=resolved_source_dataset_id,
            image_id=image_key,
        )
        polygon_result = match_review_metadata(
            kind="polygon",
            geometries=list(data.get("polygons", []) or []),
            labels=list(data.get("polygon_labels", []) or []),
            instance_ids=list(data.get("polygon_instance_ids", []) or []),
            records=polygon_records,
            source_dataset_id=resolved_source_dataset_id,
            image_id=image_key,
        )

        def _overlay_matches(prefix: str, result, kind_records: List[dict]) -> None:
            matches = dict(result.matches)
            if raster_geometry:
                # Traced outlines never reproduce saved vertices; pair the
                # leftovers conservatively by bounds instead.
                matches.update(
                    match_raster_metadata(
                        kind="bbox" if prefix == "box" else "polygon",
                        geometries=list(data.get("boxes" if prefix == "box" else "polygons", []) or []),
                        labels=list(data.get("labels" if prefix == "box" else "polygon_labels", []) or []),
                        records=kind_records,
                        result=result,
                    )
                )
            # Shapes traced from binary/instance masks carry no class; the
            # matched record supplies it. Existing labels are kept.
            shape_labels = data.get("labels" if prefix == "box" else "polygon_labels")
            for target_index, record_index in matches.items():
                if (
                    isinstance(shape_labels, list)
                    and target_index < len(shape_labels)
                    and not str(shape_labels[target_index] or "").strip()
                ):
                    shape_labels[target_index] = str(kind_records[record_index].get("canonical_label") or "").strip()
            for target_index, record_index in matches.items():
                record = kind_records[record_index]
                for field in (
                    "severity",
                    "visibility",
                    "confidence",
                    "repair_condition",
                    "crack_type",
                ):
                    values = data.get(f"{prefix}_{field}")
                    if isinstance(values, list) and target_index < len(values):
                        value = str(record.get(field, values[target_index]) or "").strip().lower()
                        values[target_index] = value or "unknown"
                needs_review = data.get(f"{prefix}_needs_review")
                if isinstance(needs_review, list) and target_index < len(needs_review) and "needs_review" in record:
                    needs_review[target_index] = bool(record.get("needs_review"))
                review_status = data.get(f"{prefix}_review_status")
                if isinstance(review_status, list) and target_index < len(review_status) and "review_status" in record:
                    status = str(record.get("review_status") or "").strip().lower()
                    review_status[target_index] = "reviewed" if status == "reviewed" else "not_reviewed"
                candidate_classes = data.get(f"{prefix}_candidate_classes")
                if isinstance(candidate_classes, list) and target_index < len(candidate_classes) and "candidate_classes" in record:
                    candidate_classes[target_index] = _normalize_candidate_classes(
                        [record.get("candidate_classes")], 1
                    )[0]
                provenance_values = data.get(f"{prefix}_provenance")
                provenance = record.get("provenance")
                if isinstance(provenance_values, list) and target_index < len(provenance_values) and isinstance(provenance, dict):
                    provenance_values[target_index] = provenance_from_value(provenance)

        _overlay_matches("box", box_result, box_records)
        _overlay_matches("polygon", polygon_result, polygon_records)

    resolved_source_dataset_id = str(
        source_dataset_id or _default_source_dataset_id(dataset_path)
    )
    resolved_mapping_version = str(mapping_version or DEFAULT_MAPPING_VERSION).strip() or DEFAULT_MAPPING_VERSION
    resolved_taxonomy_version = str(taxonomy_version or DEFAULT_TAXONOMY_VERSION).strip() or DEFAULT_TAXONOMY_VERSION
    resolved_protocol_version = str(protocol_version or DEFAULT_PROTOCOL_VERSION).strip() or DEFAULT_PROTOCOL_VERSION
    resolved_annotation_release_version = (
        str(annotation_release_version or DEFAULT_ANNOTATION_RELEASE_VERSION).strip()
        or DEFAULT_ANNOTATION_RELEASE_VERSION
    )

    target_images = list(image_files)
    total_images = len(target_images)
    target_image_by_key = {
        _normalize_rel_path(fname): fname for fname in target_images
    }
    target_image_keys = set(target_image_by_key)
    in_memory_image_keys: set[str] = set()
    for image_path in in_memory_annotations:
        try:
            rel_path = os.path.relpath(str(image_path), dataset_path).replace("\\", "/")
        except Exception:
            continue
        normalized_rel_path = _normalize_rel_path(rel_path)
        if normalized_rel_path in target_image_keys:
            in_memory_image_keys.add(normalized_rel_path)

    collected_by_split: Dict[str, Dict[str, Dict[str, object]]] = {}
    images_by_split: Dict[str, List[str]] = {}
    for fname in target_images:
        split = _split_key(fname)
        images_by_split.setdefault(split, []).append(fname)
        collected_by_split.setdefault(split, {})

    for idx, fname in enumerate(target_images, 1):
        image_key = _normalize_rel_path(fname)
        has_in_memory_entry = image_key in in_memory_image_keys
        ann_files = (
            {}
            if has_in_memory_entry
            else find_editable_annotation_files(fname, dataset_path)
        )
        boxes: List[List[int]] = []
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
        box_original_labels: List[str] = []
        box_original_formats: List[str] = []
        box_provenance: List[object] = []
        polygons: List[List[Tuple[int, int]]] = []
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
        polygon_original_labels: List[str] = []
        polygon_original_formats: List[str] = []
        polygon_provenance: List[object] = []
        box_source_format = "unknown"
        polygon_source_format = "unknown"

        img_path = os.path.join(dataset_path, fname)
        iw = ih = None
        orientation = 1
        raw_size = None
        if not has_in_memory_entry and os.path.exists(img_path):
            try:
                iw, ih, orientation, raw_size, _ = _exif_corrected_image_geometry(img_path)
            except Exception:
                iw = ih = None
                orientation = 1
                raw_size = None

        def _load_coco_polygons() -> Tuple[List, List[str], str]:
            try:
                coco_polygons, coco_labels = load_coco_annotations(ann_files["COCO_SEG"][0], fname)[2:]
                return coco_polygons, coco_labels, "coco_seg" if coco_polygons else polygon_source_format
            except Exception:
                return [], [], polygon_source_format

        # App COCO output keeps exact coordinates (YOLO rounds them), so it is
        # read first, as when reopening; a source COCO never overrides app
        # YOLO output.
        def _is_output(key: str) -> bool:
            return str(ann_files.get(key, ("", ""))[1] or "").replace("\\", "/").startswith("output/")

        coco_first = "COCO_SEG" in ann_files and (_is_output("COCO_SEG") or not _is_output("YOLO_SEG"))
        if coco_first:
            polygons, polygon_labels, polygon_source_format = _load_coco_polygons()

        if not polygons and "YOLO_SEG" in ann_files and iw and ih:
            try:
                file_path = ann_files["YOLO_SEG"][0]
                _, _, polygons, polygon_labels = load_yolo_annotations(
                    file_path,
                    iw,
                    ih,
                    class_labels,
                    labels_from_dataset,
                )
                if polygons:
                    polygon_source_format = "yolo_seg"
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "VOC_SEG" in ann_files:
            try:
                xml_path = ann_files.get("VOC", ("", ""))[0]
                mask_path = ann_files["VOC_SEG"][0]
                _, _, polygons, polygon_labels = load_voc_annotations(xml_path, mask_path, class_labels)
                if polygons:
                    polygon_source_format = "voc_seg"
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "COCO_SEG" in ann_files and not coco_first:
            polygons, polygon_labels, polygon_source_format = _load_coco_polygons()

        if not polygons and "IMAGE_MASK" in ann_files:
            try:
                mask_path = ann_files["IMAGE_MASK"][0]
                mask_image = load_and_binarize_mask(
                    mask_path,
                    orientation,
                    target_size=(iw, ih) if iw and ih else None,
                    raw_size=raw_size,
                    image_path=img_path,
                    dataset_root=dataset_path,
                )
                if mask_image:
                    if iw and ih and mask_image.size != (iw, ih):
                        mask_image = mask_image.resize((iw, ih), Image.Resampling.NEAREST)
                    mask_array = np.array(mask_image)
                    polygons = polygons_from_mask(
                        mask_array=mask_array,
                        min_area=min_area,
                        simplify_factor=simplify_factor,
                    )
                    if polygons:
                        polygons = normalize_polygons(polygons)
                        polygon_labels = ["" for _ in polygons]
                        polygon_source_format = "image_mask"
                        # Binary/instance masks carry no class; the app's
                        # multiclass mask stores class index + 1 per pixel.
                        mask_source = str(ann_files["IMAGE_MASK"][1] or "").replace("\\", "/")
                        class_mask_path = (
                            find_output_class_mask(fname, dataset_path)
                            if mask_source.startswith("output/")
                            else None
                        )
                        class_values = (
                            load_mask_class_values(
                                class_mask_path,
                                orientation,
                                target_size=(iw, ih) if iw and ih else None,
                                raw_size=raw_size,
                                image_path=img_path,
                                dataset_root=dataset_path,
                            )
                            if class_mask_path
                            else None
                        )
                        if class_values is not None:
                            polygon_labels = class_labels_for_polygons(polygons, class_values, class_labels)
            except Exception:
                polygons, polygon_labels = [], []

        if polygons:
            if len(polygon_labels) < len(polygons):
                polygon_labels.extend(["" for _ in range(len(polygons) - len(polygon_labels))])
            elif len(polygon_labels) > len(polygons):
                polygon_labels = polygon_labels[: len(polygons)]
            if len(polygon_instance_ids) < len(polygons):
                polygon_instance_ids.extend([0 for _ in range(len(polygons) - len(polygon_instance_ids))])
            elif len(polygon_instance_ids) > len(polygons):
                polygon_instance_ids = polygon_instance_ids[: len(polygons)]
            if len(polygon_severity) < len(polygons):
                polygon_severity.extend(["unknown" for _ in range(len(polygons) - len(polygon_severity))])
            elif len(polygon_severity) > len(polygons):
                polygon_severity = polygon_severity[: len(polygons)]
            if len(polygon_visibility) < len(polygons):
                polygon_visibility.extend(["unknown" for _ in range(len(polygons) - len(polygon_visibility))])
            elif len(polygon_visibility) > len(polygons):
                polygon_visibility = polygon_visibility[: len(polygons)]
            if len(polygon_confidence) < len(polygons):
                polygon_confidence.extend(["unknown" for _ in range(len(polygons) - len(polygon_confidence))])
            elif len(polygon_confidence) > len(polygons):
                polygon_confidence = polygon_confidence[: len(polygons)]
            if len(polygon_repair_condition) < len(polygons):
                polygon_repair_condition.extend(["unknown" for _ in range(len(polygons) - len(polygon_repair_condition))])
            elif len(polygon_repair_condition) > len(polygons):
                polygon_repair_condition = polygon_repair_condition[: len(polygons)]
            if len(polygon_crack_type) < len(polygons):
                polygon_crack_type.extend(["unknown" for _ in range(len(polygons) - len(polygon_crack_type))])
            elif len(polygon_crack_type) > len(polygons):
                polygon_crack_type = polygon_crack_type[: len(polygons)]
            if len(polygon_needs_review) < len(polygons):
                polygon_needs_review.extend([False for _ in range(len(polygons) - len(polygon_needs_review))])
            elif len(polygon_needs_review) > len(polygons):
                polygon_needs_review = polygon_needs_review[: len(polygons)]
            polygon_candidate_classes = _normalize_candidate_classes(polygon_candidate_classes, len(polygons))
            polygon_review_status = _normalize_review_status(polygon_review_status, len(polygons))

        file_boxes, file_box_labels, file_box_format = (
            _load_file_boxes(ann_files, fname, iw, ih, class_labels, labels_from_dataset)
            if ann_files
            else ([], [], "unknown")
        )
        restored_box_ids, restored_polygon_ids = (
            _restore_instance_ids(
                fname,
                file_boxes,
                file_box_labels,
                polygons,
                polygon_labels,
                raster_geometry=polygon_source_format in {"voc_seg", "image_mask"},
            )
            if (polygons or file_boxes) and not has_in_memory_entry
            else ([], [])
        )
        if polygons or file_boxes:
            (
                boxes,
                labels,
                box_original_formats,
                box_instance_ids,
                polygon_instance_ids,
            ) = _reconcile_file_and_polygon_boxes(
                file_boxes,
                file_box_labels,
                file_box_format,
                polygons,
                polygon_labels,
                polygon_source_format,
                file_box_ids=restored_box_ids,
                polygon_ids=restored_polygon_ids,
            )
            box_source_format = file_box_format if file_boxes else polygon_source_format

        if len(labels) < len(boxes):
            labels.extend(["" for _ in range(len(boxes) - len(labels))])
        elif len(labels) > len(boxes):
            labels = labels[: len(boxes)]
        if len(box_instance_ids) < len(boxes):
            box_instance_ids.extend([0 for _ in range(len(boxes) - len(box_instance_ids))])
        elif len(box_instance_ids) > len(boxes):
            box_instance_ids = box_instance_ids[: len(boxes)]
        if len(box_severity) < len(boxes):
            box_severity.extend(["unknown" for _ in range(len(boxes) - len(box_severity))])
        elif len(box_severity) > len(boxes):
            box_severity = box_severity[: len(boxes)]
        if len(box_visibility) < len(boxes):
            box_visibility.extend(["unknown" for _ in range(len(boxes) - len(box_visibility))])
        elif len(box_visibility) > len(boxes):
            box_visibility = box_visibility[: len(boxes)]
        if len(box_confidence) < len(boxes):
            box_confidence.extend(["unknown" for _ in range(len(boxes) - len(box_confidence))])
        elif len(box_confidence) > len(boxes):
            box_confidence = box_confidence[: len(boxes)]
        if len(box_repair_condition) < len(boxes):
            box_repair_condition.extend(["unknown" for _ in range(len(boxes) - len(box_repair_condition))])
        elif len(box_repair_condition) > len(boxes):
            box_repair_condition = box_repair_condition[: len(boxes)]
        if len(box_crack_type) < len(boxes):
            box_crack_type.extend(["unknown" for _ in range(len(boxes) - len(box_crack_type))])
        elif len(box_crack_type) > len(boxes):
            box_crack_type = box_crack_type[: len(boxes)]
        if len(box_needs_review) < len(boxes):
            box_needs_review.extend([False for _ in range(len(boxes) - len(box_needs_review))])
        elif len(box_needs_review) > len(boxes):
            box_needs_review = box_needs_review[: len(boxes)]
        box_candidate_classes = _normalize_candidate_classes(box_candidate_classes, len(boxes))
        box_review_status = _normalize_review_status(box_review_status, len(boxes))
        box_original_labels = list(labels)
        polygon_original_labels = list(polygon_labels)
        if len(box_original_formats) < len(boxes):
            box_original_formats.extend([box_source_format for _ in range(len(boxes) - len(box_original_formats))])
        box_original_formats = box_original_formats[: len(boxes)]
        box_provenance = [provenance_from_value(None, default_origin="imported") for _ in boxes]
        if len(polygon_original_formats) < len(polygons):
            polygon_original_formats.extend([polygon_source_format for _ in range(len(polygons) - len(polygon_original_formats))])
        polygon_original_formats = polygon_original_formats[: len(polygons)]
        polygon_provenance = [provenance_from_value(None, default_origin="imported") for _ in polygons]

        if boxes or polygons:
            # A matching in-memory entry replaces this disk-derived entry
            # below, so reading a potentially large sidecar here is redundant.
            if _normalize_rel_path(fname) not in in_memory_image_keys:
                _overlay_existing_metadata(
                    {
                        "boxes": boxes,
                        "labels": labels,
                        "box_instance_ids": box_instance_ids,
                        "box_severity": box_severity,
                        "box_visibility": box_visibility,
                        "box_confidence": box_confidence,
                        "box_repair_condition": box_repair_condition,
                        "box_crack_type": box_crack_type,
                        "box_needs_review": box_needs_review,
                        "box_candidate_classes": box_candidate_classes,
                        "box_review_status": box_review_status,
                        "box_provenance": box_provenance,
                        "polygons": polygons,
                        "polygon_labels": polygon_labels,
                        "polygon_instance_ids": polygon_instance_ids,
                        "polygon_severity": polygon_severity,
                        "polygon_visibility": polygon_visibility,
                        "polygon_confidence": polygon_confidence,
                        "polygon_repair_condition": polygon_repair_condition,
                        "polygon_crack_type": polygon_crack_type,
                        "polygon_needs_review": polygon_needs_review,
                        "polygon_candidate_classes": polygon_candidate_classes,
                        "polygon_review_status": polygon_review_status,
                        "polygon_provenance": polygon_provenance,
                    },
                    fname,
                    # Boxes here are always derived from the loaded polygons.
                    raster_geometry=polygon_source_format in {"voc_seg", "image_mask"},
                )
            split = _split_key(fname)
            collected_by_split.setdefault(split, {})[os.path.normpath(img_path)] = {
                "boxes": boxes,
                "labels": labels,
                "box_instance_ids": box_instance_ids,
                "box_severity": box_severity,
                "box_visibility": box_visibility,
                "box_confidence": box_confidence,
                "box_repair_condition": box_repair_condition,
                "box_crack_type": box_crack_type,
                "box_needs_review": box_needs_review,
                "box_candidate_classes": box_candidate_classes,
                "box_review_status": box_review_status,
                "box_original_labels": box_original_labels,
                "box_original_formats": box_original_formats,
                "box_provenance": box_provenance,
                "polygons": polygons,
                "polygon_labels": polygon_labels,
                "polygon_instance_ids": polygon_instance_ids,
                "polygon_severity": polygon_severity,
                "polygon_visibility": polygon_visibility,
                "polygon_confidence": polygon_confidence,
                "polygon_repair_condition": polygon_repair_condition,
                "polygon_crack_type": polygon_crack_type,
                "polygon_needs_review": polygon_needs_review,
                "polygon_candidate_classes": polygon_candidate_classes,
                "polygon_review_status": polygon_review_status,
                "polygon_original_labels": polygon_original_labels,
                "polygon_original_formats": polygon_original_formats,
                "polygon_provenance": polygon_provenance,
            }

        if on_image_progress is not None:
            on_image_progress(idx, total_images)

    for image_path, entry in in_memory_annotations.items():
        try:
            rel = os.path.relpath(str(image_path), dataset_path).replace("\\", "/")
        except Exception:
            rel = ""
        target_rel = target_image_by_key.get(_normalize_rel_path(rel))
        if target_rel is None:
            continue

        split = _split_key(target_rel)
        entry_boxes, entry_labels, entry_polygons, entry_polygon_labels = extract_annotation_data(entry)
        entry_box_instance_ids, entry_polygon_instance_ids = extract_annotation_instance_ids(entry)
        (
            entry_box_severity,
            entry_box_visibility,
            entry_box_confidence,
            entry_polygon_severity,
            entry_polygon_visibility,
            entry_polygon_confidence,
        ) = extract_annotation_quality(entry)
        (
            entry_box_needs_review,
            entry_box_candidate_classes,
            entry_box_review_status,
            entry_polygon_needs_review,
            entry_polygon_candidate_classes,
            entry_polygon_review_status,
        ) = extract_annotation_review(entry)
        (
            entry_box_repair_condition,
            entry_box_crack_type,
            entry_polygon_repair_condition,
            entry_polygon_crack_type,
        ) = extract_annotation_class_attributes(entry)
        entry_boxes = list(entry_boxes or [])
        entry_labels = list(entry_labels or [])
        entry_box_instance_ids = list(entry_box_instance_ids or [])
        entry_box_severity = list(entry_box_severity or [])
        entry_box_visibility = list(entry_box_visibility or [])
        entry_box_confidence = list(entry_box_confidence or [])
        entry_box_repair_condition = list(entry_box_repair_condition or [])
        entry_box_crack_type = list(entry_box_crack_type or [])
        entry_box_needs_review = [bool(v) for v in list(entry_box_needs_review or [])]
        entry_box_candidate_classes = list(entry_box_candidate_classes or [])
        entry_box_review_status = list(entry_box_review_status or [])
        entry_polygons = list(entry_polygons or [])
        entry_polygon_labels = list(entry_polygon_labels or [])
        entry_polygon_instance_ids = list(entry_polygon_instance_ids or [])
        entry_polygon_severity = list(entry_polygon_severity or [])
        entry_polygon_visibility = list(entry_polygon_visibility or [])
        entry_polygon_confidence = list(entry_polygon_confidence or [])
        entry_polygon_repair_condition = list(entry_polygon_repair_condition or [])
        entry_polygon_crack_type = list(entry_polygon_crack_type or [])
        entry_polygon_needs_review = [bool(v) for v in list(entry_polygon_needs_review or [])]
        entry_polygon_candidate_classes = list(entry_polygon_candidate_classes or [])
        entry_polygon_review_status = list(entry_polygon_review_status or [])

        if entry_polygons:
            if len(entry_polygon_labels) < len(entry_polygons):
                entry_polygon_labels.extend(["" for _ in range(len(entry_polygons) - len(entry_polygon_labels))])
            elif len(entry_polygon_labels) > len(entry_polygons):
                entry_polygon_labels = entry_polygon_labels[: len(entry_polygons)]
            if len(entry_polygon_instance_ids) < len(entry_polygons):
                entry_polygon_instance_ids.extend([0 for _ in range(len(entry_polygons) - len(entry_polygon_instance_ids))])
            elif len(entry_polygon_instance_ids) > len(entry_polygons):
                entry_polygon_instance_ids = entry_polygon_instance_ids[: len(entry_polygons)]
            if len(entry_polygon_severity) < len(entry_polygons):
                entry_polygon_severity.extend(["unknown" for _ in range(len(entry_polygons) - len(entry_polygon_severity))])
            elif len(entry_polygon_severity) > len(entry_polygons):
                entry_polygon_severity = entry_polygon_severity[: len(entry_polygons)]
            if len(entry_polygon_visibility) < len(entry_polygons):
                entry_polygon_visibility.extend(["unknown" for _ in range(len(entry_polygons) - len(entry_polygon_visibility))])
            elif len(entry_polygon_visibility) > len(entry_polygons):
                entry_polygon_visibility = entry_polygon_visibility[: len(entry_polygons)]
            if len(entry_polygon_confidence) < len(entry_polygons):
                entry_polygon_confidence.extend(["unknown" for _ in range(len(entry_polygons) - len(entry_polygon_confidence))])
            elif len(entry_polygon_confidence) > len(entry_polygons):
                entry_polygon_confidence = entry_polygon_confidence[: len(entry_polygons)]
            if len(entry_polygon_repair_condition) < len(entry_polygons):
                entry_polygon_repair_condition.extend(["unknown" for _ in range(len(entry_polygons) - len(entry_polygon_repair_condition))])
            elif len(entry_polygon_repair_condition) > len(entry_polygons):
                entry_polygon_repair_condition = entry_polygon_repair_condition[: len(entry_polygons)]
            if len(entry_polygon_crack_type) < len(entry_polygons):
                entry_polygon_crack_type.extend(["unknown" for _ in range(len(entry_polygons) - len(entry_polygon_crack_type))])
            elif len(entry_polygon_crack_type) > len(entry_polygons):
                entry_polygon_crack_type = entry_polygon_crack_type[: len(entry_polygons)]
            if len(entry_polygon_needs_review) < len(entry_polygons):
                entry_polygon_needs_review.extend([False for _ in range(len(entry_polygons) - len(entry_polygon_needs_review))])
            elif len(entry_polygon_needs_review) > len(entry_polygons):
                entry_polygon_needs_review = entry_polygon_needs_review[: len(entry_polygons)]
            entry_polygon_candidate_classes = _normalize_candidate_classes(entry_polygon_candidate_classes, len(entry_polygons))
            entry_polygon_review_status = _normalize_review_status(entry_polygon_review_status, len(entry_polygons))
            if not entry_boxes:
                entry_boxes = [polygon_to_bbox(polygon) for polygon in entry_polygons]
            if not entry_labels:
                entry_labels = list(entry_polygon_labels)

        if len(entry_labels) < len(entry_boxes):
            entry_labels.extend(["" for _ in range(len(entry_boxes) - len(entry_labels))])
        elif len(entry_labels) > len(entry_boxes):
            entry_labels = entry_labels[: len(entry_boxes)]
        if len(entry_box_instance_ids) < len(entry_boxes):
            entry_box_instance_ids.extend([0 for _ in range(len(entry_boxes) - len(entry_box_instance_ids))])
        elif len(entry_box_instance_ids) > len(entry_boxes):
            entry_box_instance_ids = entry_box_instance_ids[: len(entry_boxes)]
        if len(entry_box_severity) < len(entry_boxes):
            entry_box_severity.extend(["unknown" for _ in range(len(entry_boxes) - len(entry_box_severity))])
        elif len(entry_box_severity) > len(entry_boxes):
            entry_box_severity = entry_box_severity[: len(entry_boxes)]
        if len(entry_box_visibility) < len(entry_boxes):
            entry_box_visibility.extend(["unknown" for _ in range(len(entry_boxes) - len(entry_box_visibility))])
        elif len(entry_box_visibility) > len(entry_boxes):
            entry_box_visibility = entry_box_visibility[: len(entry_boxes)]
        if len(entry_box_confidence) < len(entry_boxes):
            entry_box_confidence.extend(["unknown" for _ in range(len(entry_boxes) - len(entry_box_confidence))])
        elif len(entry_box_confidence) > len(entry_boxes):
            entry_box_confidence = entry_box_confidence[: len(entry_boxes)]
        if len(entry_box_repair_condition) < len(entry_boxes):
            entry_box_repair_condition.extend(["unknown" for _ in range(len(entry_boxes) - len(entry_box_repair_condition))])
        elif len(entry_box_repair_condition) > len(entry_boxes):
            entry_box_repair_condition = entry_box_repair_condition[: len(entry_boxes)]
        if len(entry_box_crack_type) < len(entry_boxes):
            entry_box_crack_type.extend(["unknown" for _ in range(len(entry_boxes) - len(entry_box_crack_type))])
        elif len(entry_box_crack_type) > len(entry_boxes):
            entry_box_crack_type = entry_box_crack_type[: len(entry_boxes)]
        if len(entry_box_needs_review) < len(entry_boxes):
            entry_box_needs_review.extend([False for _ in range(len(entry_boxes) - len(entry_box_needs_review))])
        elif len(entry_box_needs_review) > len(entry_boxes):
            entry_box_needs_review = entry_box_needs_review[: len(entry_boxes)]
        entry_box_candidate_classes = _normalize_candidate_classes(entry_box_candidate_classes, len(entry_boxes))
        entry_box_review_status = _normalize_review_status(entry_box_review_status, len(entry_boxes))
        entry_box_original_labels = list(entry_labels)
        entry_box_original_formats = ["in_memory" for _ in entry_boxes]
        entry_box_provenance = list(getattr(entry, "box_provenance", []) or [])
        entry_polygon_original_labels = list(entry_polygon_labels)
        entry_polygon_original_formats = ["in_memory" for _ in entry_polygons]
        entry_polygon_provenance = list(getattr(entry, "polygon_provenance", []) or [])

        target_image_path = os.path.normpath(os.path.join(dataset_path, target_rel))
        collected_by_split.setdefault(split, {})[target_image_path] = {
            "boxes": entry_boxes,
            "labels": entry_labels,
            "box_instance_ids": entry_box_instance_ids,
            "box_severity": entry_box_severity,
            "box_visibility": entry_box_visibility,
            "box_confidence": entry_box_confidence,
            "box_repair_condition": entry_box_repair_condition,
            "box_crack_type": entry_box_crack_type,
            "box_needs_review": entry_box_needs_review,
            "box_candidate_classes": entry_box_candidate_classes,
            "box_review_status": entry_box_review_status,
            "box_original_labels": entry_box_original_labels,
            "box_original_formats": entry_box_original_formats,
            "box_provenance": entry_box_provenance,
            "polygons": entry_polygons,
            "polygon_labels": entry_polygon_labels,
            "polygon_instance_ids": entry_polygon_instance_ids,
            "polygon_severity": entry_polygon_severity,
            "polygon_visibility": entry_polygon_visibility,
            "polygon_confidence": entry_polygon_confidence,
            "polygon_repair_condition": entry_polygon_repair_condition,
            "polygon_crack_type": entry_polygon_crack_type,
            "polygon_needs_review": entry_polygon_needs_review,
            "polygon_candidate_classes": entry_polygon_candidate_classes,
            "polygon_review_status": entry_polygon_review_status,
            "polygon_original_labels": entry_polygon_original_labels,
            "polygon_original_formats": entry_polygon_original_formats,
            "polygon_provenance": entry_polygon_provenance,
        }

    # One labeling rule for every format: an unlabeled polygon takes its own
    # instance box's label, otherwise it stays unlabeled and is not exported.
    for split_annotations in collected_by_split.values():
        for data in split_annotations.values():
            data["polygon_labels"] = _inherit_polygon_labels(
                list(data.get("polygon_labels", []) or []),
                list(data.get("polygon_instance_ids", []) or []),
                list(data.get("labels", []) or []),
                list(data.get("box_instance_ids", []) or []),
            )

    results: List[Tuple[str, bool, Optional[Exception]]] = []
    yolo_bbox_enabled = export_yolo if export_yolo_bbox is None else bool(export_yolo_bbox)
    yolo_seg_enabled = export_yolo if export_yolo_seg is None else bool(export_yolo_seg)
    export_yolo_any = yolo_bbox_enabled or yolo_seg_enabled
    voc_bbox_enabled = export_voc if export_voc_bbox is None else bool(export_voc_bbox)
    voc_seg_enabled = export_voc if export_voc_seg is None else bool(export_voc_seg)
    export_voc_any = voc_bbox_enabled or voc_seg_enabled
    export_mask = any([
        export_mask_binary,
        export_mask_multiclass,
        export_mask_instance,
        export_mask_instance_rgb,
    ])

    if export_block_on_unresolved_review:
        unresolved_total = 0
        unresolved_images: List[str] = []
        for split_images in collected_by_split.values():
            for image_path, data in split_images.items():
                box_needs = [bool(v) for v in list(data.get("box_needs_review", []) or [])]
                box_status = _normalize_review_status(list(data.get("box_review_status", []) or []), len(box_needs))
                poly_needs = [bool(v) for v in list(data.get("polygon_needs_review", []) or [])]
                poly_status = _normalize_review_status(list(data.get("polygon_review_status", []) or []), len(poly_needs))

                image_unresolved = 0
                for i, needs in enumerate(box_needs):
                    status = box_status[i] if i < len(box_status) else "not_reviewed"
                    if needs and status != "reviewed":
                        unresolved_total += 1
                        image_unresolved += 1
                for i, needs in enumerate(poly_needs):
                    status = poly_status[i] if i < len(poly_status) else "not_reviewed"
                    if needs and status != "reviewed":
                        unresolved_total += 1
                        image_unresolved += 1

                if image_unresolved > 0:
                    try:
                        rel = os.path.relpath(str(image_path), str(dataset_path)).replace("\\", "/")
                    except Exception:
                        rel = str(image_path)
                    unresolved_images.append(rel)

        if unresolved_total > 0:
            sample = ", ".join(unresolved_images[:5])
            if len(unresolved_images) > 5:
                sample += ", ..."
            raise ValueError(
                f"Export blocked: {unresolved_total} unresolved review annotation(s) across "
                f"{len(unresolved_images)} image(s). Resolve review_status first. "
                f"Example images: {sample}"
            )

    for split, split_images in images_by_split.items():
        if not split_images:
            continue

        split_name = split if split else "root"
        relative_sample = split_images[0]
        output_root = resolve_dataset_export_dir(
            dataset_path,
            relative_sample,
            "output",
            use_split_dirs=True,
        )
        split_annotations = collected_by_split.get(split, {})

        if export_yolo_any:
            if on_split_stage is not None:
                on_split_stage("YOLO", split_name)
            yolo_ok = True
            yolo_severity_ok = True
            for fname in split_images:
                image_path = os.path.normpath(os.path.join(dataset_path, fname))
                data = split_annotations.get(image_path)
                if not data:
                    continue
                yolo_data = {
                    "boxes": list(data.get("boxes", [])) if yolo_bbox_enabled else [],
                    "labels": list(data.get("labels", [])) if yolo_bbox_enabled else [],
                    "polygons": list(data.get("polygons", [])) if yolo_seg_enabled else [],
                    "polygon_labels": list(data.get("polygon_labels", [])) if yolo_seg_enabled else [],
                }
                iw = ih = None
                try:
                    iw, ih, _, _, _ = _exif_corrected_image_geometry(image_path)
                except Exception:
                    iw = ih = None
                if not iw or not ih:
                    continue
                ok_one = export_annotations_to_yolo(
                    {image_path: yolo_data},
                    output_root,
                    iw,
                    ih,
                    class_labels,
                    dataset_root=dataset_path,
                    include_segmentation=yolo_seg_enabled,
                )
                yolo_ok = yolo_ok and ok_one
                if export_severity_annotations:
                    severity_source_data = {
                        "boxes": list(data.get("boxes", [])) if yolo_bbox_enabled else [],
                        "polygons": list(data.get("polygons", [])) if yolo_seg_enabled else [],
                        "box_instance_ids": list(data.get("box_instance_ids", [])),
                        "polygon_instance_ids": list(data.get("polygon_instance_ids", [])),
                        "box_severity": list(data.get("box_severity", [])),
                        "polygon_severity": list(data.get("polygon_severity", [])),
                    }
                    yolo_severity_ok = yolo_severity_ok and export_annotations_to_yolo_severity(
                        {image_path: severity_source_data},
                        output_root,
                        iw,
                        ih,
                        dataset_root=dataset_path,
                        include_bbox=yolo_bbox_enabled,
                        include_segmentation=yolo_seg_enabled,
                    )
            results.append((f"YOLO ({split_name})", yolo_ok, None if yolo_ok else Exception("YOLO export failed")))
            if export_severity_annotations:
                results.append(
                    (
                        f"YOLO Severity ({split_name})",
                        yolo_severity_ok,
                        None if yolo_severity_ok else Exception("YOLO severity export failed"),
                    )
                )

        if export_coco:
            if on_split_stage is not None:
                on_split_stage("COCO", split_name)
            has_any_polygons = any(bool(entry.get("polygons")) for entry in split_annotations.values())
            bbox_coco_output_dir = os.path.join(output_root, "bbox", "coco")
            bbox_coco_ok = export_annotations_to_coco(
                split_annotations,
                bbox_coco_output_dir,
                class_labels,
                split_images,
                dataset_path,
                include_segmentation=False,
                source_dataset_id=resolved_source_dataset_id,
                merge_existing=incremental_shared_exports,
            )
            results.append(
                (
                    f"COCO Bbox ({split_name})",
                    bbox_coco_ok,
                    None if bbox_coco_ok else Exception("COCO bbox export failed"),
                )
            )
            if has_any_polygons or incremental_shared_exports:
                instance_coco_output_dir = os.path.join(output_root, "instance", "coco")
                instance_coco_ok = export_annotations_to_coco(
                    split_annotations,
                    instance_coco_output_dir,
                    class_labels,
                    split_images,
                    dataset_path,
                    include_segmentation=True,
                    source_dataset_id=resolved_source_dataset_id,
                    merge_existing=incremental_shared_exports,
                )
                results.append(
                    (
                        f"COCO Instance ({split_name})",
                        instance_coco_ok,
                        None if instance_coco_ok else Exception("COCO instance export failed"),
                    )
                )
            if export_severity_annotations:
                severity_split_annotations: Dict[str, Dict[str, object]] = {}
                for image_path, data in split_annotations.items():
                    severity_data = _build_severity_annotations(
                        data,
                        include_bbox=True,
                        include_segmentation=True,
                    )
                    if severity_data.get("boxes") or severity_data.get("polygons"):
                        severity_split_annotations[image_path] = severity_data

                severity_has_polygons = any(
                    bool(entry.get("polygons")) for entry in severity_split_annotations.values()
                )
                severity_bbox_coco_output_dir = os.path.join(output_root, "severity", "coco", "bbox")
                coco_severity_bbox_ok = export_annotations_to_coco(
                    severity_split_annotations,
                    severity_bbox_coco_output_dir,
                    SEVERITY_EXPORT_LEVELS,
                    split_images,
                    dataset_path,
                    include_segmentation=False,
                    source_dataset_id=resolved_source_dataset_id,
                    merge_existing=incremental_shared_exports,
                )
                results.append(
                    (
                        f"COCO Severity Bbox ({split_name})",
                        coco_severity_bbox_ok,
                        None if coco_severity_bbox_ok else Exception("COCO severity bbox export failed"),
                    )
                )
                if severity_has_polygons or incremental_shared_exports:
                    severity_instance_coco_output_dir = os.path.join(output_root, "severity", "coco", "instance")
                    coco_severity_instance_ok = export_annotations_to_coco(
                        severity_split_annotations,
                        severity_instance_coco_output_dir,
                        SEVERITY_EXPORT_LEVELS,
                        split_images,
                        dataset_path,
                        include_segmentation=True,
                        source_dataset_id=resolved_source_dataset_id,
                        merge_existing=incremental_shared_exports,
                    )
                    results.append(
                        (
                            f"COCO Severity Instance ({split_name})",
                            coco_severity_instance_ok,
                            None if coco_severity_instance_ok else Exception("COCO severity instance export failed"),
                        )
                    )

        if export_voc_any:
            if on_split_stage is not None:
                if voc_bbox_enabled and voc_seg_enabled:
                    on_split_stage("VOC", split_name)
                elif voc_bbox_enabled:
                    on_split_stage("VOC Bbox", split_name)
                else:
                    on_split_stage("VOC Seg", split_name)

            voc_annotations: Dict[str, Dict[str, object]] = {}
            for fname in split_images:
                image_path = os.path.normpath(os.path.join(dataset_path, fname))
                data = split_annotations.get(image_path)
                if not data:
                    continue

                voc_data = {
                    "boxes": list(data.get("boxes", [])) if voc_bbox_enabled else [],
                    "labels": list(data.get("labels", [])) if voc_bbox_enabled else [],
                    "box_instance_ids": list(data.get("box_instance_ids", [])) if voc_bbox_enabled else [],
                    "polygons": list(data.get("polygons", [])) if voc_seg_enabled else [],
                    "polygon_labels": list(data.get("polygon_labels", [])) if voc_seg_enabled else [],
                    "polygon_instance_ids": list(data.get("polygon_instance_ids", [])) if voc_seg_enabled else [],
                }
                if voc_data["boxes"] or voc_data["polygons"]:
                    voc_annotations[image_path] = voc_data

            voc_output_dir = os.path.join(output_root, "bbox", "voc")
            voc_ok = export_annotations_to_voc(
                voc_annotations,
                voc_output_dir,
                class_labels,
                dataset_path,
                include_segmentation=voc_seg_enabled,
            )
            if voc_bbox_enabled and voc_seg_enabled:
                voc_part_name = "VOC"
            elif voc_bbox_enabled:
                voc_part_name = "VOC Bbox"
            else:
                voc_part_name = "VOC Seg"
            results.append((f"{voc_part_name} ({split_name})", voc_ok, None if voc_ok else Exception("VOC export failed")))
            if export_severity_annotations:
                voc_severity_annotations: Dict[str, Dict[str, object]] = {}
                for fname in split_images:
                    image_path = os.path.normpath(os.path.join(dataset_path, fname))
                    data = split_annotations.get(image_path)
                    if not data:
                        continue
                    severity_data = _build_severity_annotations(
                        data,
                        include_bbox=voc_bbox_enabled,
                        include_segmentation=voc_seg_enabled,
                    )
                    if severity_data.get("boxes") or severity_data.get("polygons"):
                        voc_severity_annotations[image_path] = severity_data

                voc_severity_output_dir = os.path.join(output_root, "severity", "voc", "bbox", "voc")
                voc_severity_ok = export_annotations_to_voc(
                    voc_severity_annotations,
                    voc_severity_output_dir,
                    SEVERITY_EXPORT_LEVELS,
                    dataset_path,
                    include_segmentation=voc_seg_enabled,
                    variant_prefix=os.path.join("severity", "voc"),
                )
                results.append(
                    (
                        f"{voc_part_name} Severity ({split_name})",
                        voc_severity_ok,
                        None if voc_severity_ok else Exception("VOC severity export failed"),
                    )
                )

        if export_mask:
            if on_split_stage is not None:
                on_split_stage("Masks", split_name)
            mask_ok = True
            for fname in split_images:
                image_path = os.path.normpath(os.path.join(dataset_path, fname))
                data = split_annotations.get(image_path)
                if not data:
                    continue
                polygons = list(data.get("polygons", []))
                if not polygons:
                    continue
                polygon_labels = list(data.get("polygon_labels", []))
                if len(polygon_labels) < len(polygons):
                    polygon_labels.extend(["" for _ in range(len(polygons) - len(polygon_labels))])
                polygon_severity = list(data.get("polygon_severity", []))

                image_width, image_height, _, _, _ = _exif_corrected_image_geometry(image_path)
                if not image_width or not image_height:
                    continue

                base_name = os.path.splitext(os.path.basename(fname))[0]
                if export_mask_binary:
                    out_path = os.path.join(output_root, "mask", "binary_mask", f"{base_name}.png")
                    mask_ok = mask_ok and export_mask_from_polygons(
                        polygons,
                        polygon_labels,
                        class_labels,
                        image_width,
                        image_height,
                        out_path,
                        mask_type="binary",
                    )
                if export_mask_multiclass:
                    out_path = os.path.join(output_root, "mask", "multiclass_mask", f"{base_name}.png")
                    mask_ok = mask_ok and export_mask_from_polygons(
                        polygons,
                        polygon_labels,
                        class_labels,
                        image_width,
                        image_height,
                        out_path,
                        mask_type="multiclass",
                    )
                if export_mask_instance:
                    out_path = os.path.join(output_root, "mask", "instance_mask", f"{base_name}.png")
                    mask_ok = mask_ok and export_mask_from_polygons(
                        polygons,
                        polygon_labels,
                        class_labels,
                        image_width,
                        image_height,
                        out_path,
                        mask_type="instance",
                        instance_ids=list(data.get("polygon_instance_ids", []) or []),
                    )
                if export_mask_instance_rgb:
                    out_path = os.path.join(output_root, "mask", "instance_rgb_mask", f"{base_name}.png")
                    mask_ok = mask_ok and export_mask_from_polygons(
                        polygons,
                        polygon_labels,
                        class_labels,
                        image_width,
                        image_height,
                        out_path,
                        mask_type="instance_rgb",
                        instance_ids=list(data.get("polygon_instance_ids", []) or []),
                    )
                if export_severity_annotations and export_mask_multiclass:
                    severity_polygons: List[List[Tuple[int, int]]] = []
                    severity_labels: List[str] = []
                    for idx, polygon in enumerate(polygons):
                        sev = _normalize_severity_value(polygon_severity[idx] if idx < len(polygon_severity) else "")
                        if sev not in SEVERITY_EXPORT_SET:
                            continue
                        severity_polygons.append(polygon)
                        severity_labels.append(sev)
                    out_path = os.path.join(output_root, "severity", "mask", "multiclass_mask", f"{base_name}.png")
                    mask_ok = mask_ok and export_mask_from_polygons(
                        severity_polygons,
                        severity_labels,
                        SEVERITY_EXPORT_LEVELS,
                        image_width,
                        image_height,
                        out_path,
                        mask_type="multiclass",
                    )

            results.append((f"Masks ({split_name})", mask_ok, None if mask_ok else Exception("Mask export failed")))

    if export_metadata_json:
        metadata_all_ok = True
        manifests_root = os.path.join(dataset_path, "output")
        for split, split_images in images_by_split.items():
            if not split_images:
                continue
            split_name = split if split else "root"
            if on_split_stage is not None:
                on_split_stage("Metadata", split_name)
            relative_sample = split_images[0]
            split_output_root = resolve_dataset_export_dir(
                dataset_path,
                relative_sample,
                "output",
                use_split_dirs=True,
            )
            metadata_output_path = os.path.join(split_output_root, "METADATA.json")
            metadata_ok = export_annotations_to_metadata_json(
                dataset_path=dataset_path,
                images_by_split={split: split_images},
                collected_by_split={split: collected_by_split.get(split, {})},
                output_path=metadata_output_path,
                source_dataset_id=resolved_source_dataset_id,
                mapping_version=resolved_mapping_version,
                taxonomy_version=resolved_taxonomy_version,
                protocol_version=resolved_protocol_version,
                annotation_release_version=resolved_annotation_release_version,
                merge_existing=incremental_shared_exports,
                existing_metadata_path=metadata_merge_source_path,
            )
            metadata_all_ok = metadata_all_ok and metadata_ok
            results.append(
                (
                    f"Metadata JSON ({split_name})",
                    metadata_ok,
                    None if metadata_ok else Exception("Metadata JSON export failed"),
                )
            )
        if generate_split_manifests:
            manifest_ok = export_split_manifests(
                dataset_path=dataset_path,
                images_by_split=images_by_split,
                collected_by_split=collected_by_split,
                output_dir=manifests_root,
                source_dataset_id=resolved_source_dataset_id,
                mapping_version=resolved_mapping_version,
                taxonomy_version=resolved_taxonomy_version,
                protocol_version=resolved_protocol_version,
                annotation_release_version=resolved_annotation_release_version,
            )
            results.append(
                (
                    "Split Manifests",
                    manifest_ok,
                    None if manifest_ok else Exception("Split manifest export failed"),
                )
            )
        if not images_by_split:
            results.append(("Metadata JSON", True, None))

    return results

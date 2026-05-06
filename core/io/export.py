"""
Unified export utilities for handling both box and polygon annotations.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import os
import json
import numpy as np
from datetime import datetime

from core.state.app import ImageAnnotation
from core.services.polygon import normalize_polygon
from core.services.polygon import normalize_polygons
from core.services.mask import load_and_binarize_mask, polygons_from_mask
from core.io.data_loader import (
    find_annotation_files,
    load_voc_annotations,
    load_yolo_annotations,
    load_coco_annotations,
)
from core.io.utils import (
    polygons_to_binary_mask, 
    polygons_to_multiclass_mask,
    polygons_to_instance_mask, 
    polygons_to_instance_rgb,
    polygon_to_bbox,
    resolve_dataset_export_dir,
)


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
                parts = rel_path.replace("\\", "/").split("/")
                
                # Check if it matches split structure: split_name/images/file.ext
                if len(parts) > 1 and parts[-2] == "images":
                    split_dir = os.path.dirname(os.path.dirname(rel_path))  # e.g. "train"
                    base_output = os.path.join(dataset_root_str, split_dir, "output")
                else:
                    base_output = os.path.join(dataset_root_str, "output")
            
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
                    
                    # Convert from [x1, y1, x2, y2] to YOLO bbox format
                    x1, y1, x2, y2 = box
                    
                    # Calculate center and dimensions
                    x_center = (x1 + x2) / 2.0
                    y_center = (y1 + y2) / 2.0
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Normalize to 0-1 range
                    x_center_norm = x_center / image_width
                    y_center_norm = y_center / image_height
                    width_norm = width / image_width
                    height_norm = height / image_height
                    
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


def export_annotations_to_coco(annotations: Dict, output_dir: str, class_labels: List[str], 
                              image_files: List[str], dataset_path: str, include_segmentation: bool = True) -> bool:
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
        
        annotation_id = 1
        for image_id, image_file in enumerate(image_files, 1):
            # image_file is relative path like "train/images/img.jpg" or "images/img.jpg"
            image_path = os.path.join(dataset_path, image_file)
            
            if not os.path.exists(image_path): continue

            from PIL import Image
            with Image.open(image_path) as img:
                width, height = img.size
            
            coco_data["images"].append({
                "id": image_id,
                "file_name": os.path.basename(image_file),
                "width": width,
                "height": height,
                "license": 1,
                "date_captured": ""
            })
            
            image_path_norm = os.path.normpath(image_path)
            image_rel_norm = os.path.normpath(str(image_file))
            image_base = os.path.basename(image_file)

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

                valid_box_labels = [
                    str(lbl).strip()
                    for lbl in (labels or [])
                    if str(lbl).strip() in label_to_category_id
                ]
                fallback_polygon_label = valid_box_labels[0] if valid_box_labels else ""
                if len(polygon_labels) < len(polygons):
                    polygon_labels.extend([fallback_polygon_label for _ in range(len(polygons) - len(polygon_labels))])
                elif len(polygon_labels) > len(polygons):
                    polygon_labels = polygon_labels[: len(polygons)]
                if len(polygon_instance_ids) < len(polygons):
                    polygon_instance_ids.extend([0 for _ in range(len(polygons) - len(polygon_instance_ids))])
                elif len(polygon_instance_ids) > len(polygons):
                    polygon_instance_ids = polygon_instance_ids[: len(polygons)]

                seg_bboxes_by_category: Dict[int, List[List[float]]] = {}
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

                # Process polygon annotations if available and segmentation is enabled
                has_polygon_annotations = bool(include_segmentation and polygons)
                if has_polygon_annotations:
                    valid_polygons: List[Dict[str, Any]] = []
                    for poly_idx, polygon in enumerate(polygons):
                        label = polygon_labels[poly_idx] if poly_idx < len(polygon_labels) else ""
                        label_key = str(label).strip() if label is not None else ""
                        if not label_key:
                            label_key = fallback_polygon_label
                        category_id = label_to_category_id.get(label_key)
                        if not category_id:
                            continue
                        if not polygon or len(polygon) < 3:
                            continue
                        
                        # Get bounding box from polygon
                        bbox = polygon_to_bbox(polygon)
                        x1, y1, x2, y2 = bbox
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        if bbox_width <= 0 or bbox_height <= 0:
                            continue
                        bbox_xywh = [x1, y1, bbox_width, bbox_height]
                        
                        # Flatten polygon to COCO segmentation format [[x1, y1, x2, y2, ...]]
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
                        seg_bboxes_by_category.setdefault(category_id, []).append(list(box_bbox))
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": list(box_bbox),
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": segmentation,
                        })
                        annotation_id += 1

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
                        seg_bboxes_by_category.setdefault(category_id, []).append(list(box_item["bbox"]))
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": list(box_item["bbox"]),
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": segmentation,
                        })
                        annotation_id += 1

                    # Unmatched polygons: emit as independent instances with auto bbox.
                    for poly_item in valid_polygons:
                        if poly_item["poly_idx"] in assigned_poly_idxs:
                            continue
                        category_id = int(poly_item["category_id"])
                        bbox_xywh = list(poly_item["bbox"])
                        area = float(poly_item["area"])
                        if area <= 0:
                            area = float(bbox_xywh[2] * bbox_xywh[3])
                        seg_bboxes_by_category.setdefault(category_id, []).append(bbox_xywh)
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": bbox_xywh,
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": [poly_item["segmentation"]],
                        })
                        annotation_id += 1
                
                # Process box annotations only when there are no polygon annotations
                # for this image. This keeps COCO export segmentation-first and avoids
                # duplicated box-only rows sourced from bbox annotation files.
                if boxes and not has_polygon_annotations:
                    seg_category_ids = set(seg_bboxes_by_category.keys())
                    for box_item in valid_boxes:
                        category_id = int(box_item["category_id"])

                        # If segmentation annotations already exist for this class in this image,
                        # do not add extra box-only rows for the same class.
                        if category_id in seg_category_ids:
                            continue
                        
                        bbox_xywh = list(box_item["bbox"])
                        area = float(bbox_xywh[2] * bbox_xywh[3])

                        # Avoid duplicate box-only entries when a segmentation annotation
                        # already represents the same object for this class.
                        duplicate_of_seg = False
                        for seg_bbox in seg_bboxes_by_category.get(category_id, []):
                            if _bbox_iou_xywh(bbox_xywh, seg_bbox) >= 0.9:
                                duplicate_of_seg = True
                                break
                        if duplicate_of_seg:
                            continue
                        
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": bbox_xywh,
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": []
                        })
                        
                        annotation_id += 1
        
        coco_path = os.path.join(output_dir, "_annotations.coco.json")
        with open(coco_path, 'w') as f:
            json.dump(coco_data, f, indent=4)
        
        return True
    except Exception as e:
        print(f"Error exporting to COCO format: {e}")
        return False


def export_annotations_to_voc(annotations: Dict, output_dir: str, class_labels: List[str],
                              dataset_path: str, include_segmentation: bool = True) -> bool:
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
                parts = rel_path.replace("\\", "/").split("/")
                
                if len(parts) > 1 and parts[-2] == "images":
                    split_dir = os.path.dirname(os.path.dirname(rel_path))
                    base_output = os.path.join(dataset_path_str, split_dir, "output")
                else:
                    base_output = os.path.join(dataset_path_str, "output")

            xml_target_dir = os.path.join(base_output, "bbox", "voc")
            seg_class_target_dir = os.path.join(base_output, "mask", "voc", "SegmentationClass")
            seg_object_target_dir = os.path.join(base_output, "mask", "voc", "SegmentationObject")
            
            os.makedirs(xml_target_dir, exist_ok=True)

            if not os.path.exists(image_path):
                continue
            
            from PIL import Image
            with Image.open(image_path) as img:
                img_width, img_height = img.size
                img_depth = 3 if img.mode == 'RGB' else 1
            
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
            if include_segmentation and polygons:
                for polygon, label in zip(polygons, polygon_labels):
                    if not label or label not in class_labels:
                        continue
                    if not polygon or len(polygon) < 3:
                        continue
                    valid_seg_items.append((polygon, label))

            has_segmentation = len(valid_seg_items) > 0
            has_boxes = boxes and len(boxes) > 0
            
            ET.SubElement(root, 'segmented').text = '1' if has_segmentation else '0'
            
            if has_segmentation:
                # Keep XML object order aligned with SegmentationObject ids.
                xml_boxes = [polygon_to_bbox(polygon) for polygon, _ in valid_seg_items]
                xml_labels = [label for _, label in valid_seg_items]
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

                class_id_map: Dict[str, int] = {}
                next_class_id = 1

                for instance_id, (polygon, label) in enumerate(valid_seg_items, start=1):
                    if label not in class_id_map:
                        if next_class_id <= 254:
                            class_id_map[label] = next_class_id
                            next_class_id += 1
                        else:
                            class_id_map[label] = 254

                    class_idx = class_id_map[label]
                    object_idx = instance_id if instance_id <= 254 else 254
                    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))

                    filled = np.zeros((img_height, img_width), dtype=np.uint8)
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
    mask_type: str = "multiclass"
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
            mask_array = polygons_to_instance_mask(polygons, image_width, image_height)
            mode = "I;16"
        elif mask_type == "instance_rgb":
            mask_array = polygons_to_instance_rgb(polygons, image_width, image_height)
            mode = "RGB"
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(mask_array, mode=mode).save(output_path)
        return True
        
    except Exception as e:
        print(f"Error exporting mask: {e}")
        return False


def sync_dataset_exports(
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
    export_yolo_bbox: Optional[bool] = None,
    export_yolo_seg: Optional[bool] = None,
    export_voc_bbox: Optional[bool] = None,
    export_voc_seg: Optional[bool] = None,
    min_area: int = 0,
    simplify_factor: float = 0.0007,
    on_image_progress: Optional[Callable[[int, int], None]] = None,
    on_split_stage: Optional[Callable[[str, str], None]] = None,
) -> List[Tuple[str, bool, Optional[Exception]]]:
    """Sync selected exports for all dataset images.

    Collects annotations per image/split (segmentation-first), overlays in-memory edits,
    then runs selected exporters (YOLO/COCO/VOC/masks) split-by-split.
    """

    def _split_key(fname: str) -> str:
        norm = fname.replace("\\", "/")
        parts = norm.split("/") if norm else []
        if len(parts) > 1 and parts[-2].lower() == "images":
            return os.path.dirname(os.path.dirname(norm)).replace("\\", "/")
        return ""

    target_images = list(image_files)
    total_images = len(target_images)

    collected_by_split: Dict[str, Dict[str, Dict[str, object]]] = {}
    images_by_split: Dict[str, List[str]] = {}
    for fname in target_images:
        split = _split_key(fname)
        images_by_split.setdefault(split, []).append(fname)
        collected_by_split.setdefault(split, {})

    for idx, fname in enumerate(target_images, 1):
        ann_files = find_annotation_files(fname, dataset_path)
        boxes: List[List[int]] = []
        labels: List[str] = []
        box_instance_ids: List[int] = []
        polygons: List[List[Tuple[int, int]]] = []
        polygon_labels: List[str] = []
        polygon_instance_ids: List[int] = []

        img_path = os.path.join(dataset_path, fname)
        iw = ih = None
        if os.path.exists(img_path):
            try:
                from PIL import Image
                with Image.open(img_path) as img:
                    iw, ih = img.size
            except Exception:
                iw = ih = None

        if "YOLO_SEG" in ann_files and iw and ih:
            try:
                file_path = ann_files["YOLO_SEG"][0]
                _, _, polygons, polygon_labels = load_yolo_annotations(
                    file_path,
                    iw,
                    ih,
                    class_labels,
                    labels_from_dataset,
                )
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "VOC_SEG" in ann_files:
            try:
                xml_path = ann_files.get("VOC", ("", ""))[0]
                mask_path = ann_files["VOC_SEG"][0]
                _, _, polygons, polygon_labels = load_voc_annotations(xml_path, mask_path)
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "COCO_SEG" in ann_files:
            try:
                file_path = ann_files["COCO_SEG"][0]
                _, _, polygons, polygon_labels = load_coco_annotations(file_path, fname)
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "IMAGE_MASK" in ann_files:
            try:
                mask_path = ann_files["IMAGE_MASK"][0]
                mask_image = load_and_binarize_mask(
                    mask_path,
                    1,
                    target_size=(iw, ih) if iw and ih else None,
                    raw_size=(iw, ih) if iw and ih else None,
                )
                if mask_image:
                    mask_array = np.array(mask_image)
                    polygons = polygons_from_mask(
                        mask_array=mask_array,
                        min_area=min_area,
                        simplify_factor=simplify_factor,
                    )
                    if polygons:
                        polygons = normalize_polygons(polygons)
                        polygon_labels = ["" for _ in polygons]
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

            if not boxes:
                boxes = [polygon_to_bbox(polygon) for polygon in polygons]
            if not labels:
                labels = list(polygon_labels)

        if len(labels) < len(boxes):
            labels.extend(["" for _ in range(len(boxes) - len(labels))])
        elif len(labels) > len(boxes):
            labels = labels[: len(boxes)]
        if len(box_instance_ids) < len(boxes):
            box_instance_ids.extend([0 for _ in range(len(boxes) - len(box_instance_ids))])
        elif len(box_instance_ids) > len(boxes):
            box_instance_ids = box_instance_ids[: len(boxes)]

        if boxes or polygons:
            split = _split_key(fname)
            collected_by_split.setdefault(split, {})[os.path.normpath(img_path)] = {
                "boxes": boxes,
                "labels": labels,
                "box_instance_ids": box_instance_ids,
                "polygons": polygons,
                "polygon_labels": polygon_labels,
                "polygon_instance_ids": polygon_instance_ids,
            }

        if on_image_progress is not None:
            on_image_progress(idx, total_images)

    image_set = set(target_images)
    for image_path, entry in in_memory_annotations.items():
        try:
            rel = os.path.relpath(str(image_path), dataset_path).replace("\\", "/")
        except Exception:
            rel = ""
        if rel not in image_set:
            continue

        split = _split_key(rel)
        entry_boxes, entry_labels, entry_polygons, entry_polygon_labels = extract_annotation_data(entry)
        entry_box_instance_ids, entry_polygon_instance_ids = extract_annotation_instance_ids(entry)
        entry_boxes = list(entry_boxes or [])
        entry_labels = list(entry_labels or [])
        entry_box_instance_ids = list(entry_box_instance_ids or [])
        entry_polygons = list(entry_polygons or [])
        entry_polygon_labels = list(entry_polygon_labels or [])
        entry_polygon_instance_ids = list(entry_polygon_instance_ids or [])

        if entry_polygons:
            if len(entry_polygon_labels) < len(entry_polygons):
                entry_polygon_labels.extend(["" for _ in range(len(entry_polygons) - len(entry_polygon_labels))])
            elif len(entry_polygon_labels) > len(entry_polygons):
                entry_polygon_labels = entry_polygon_labels[: len(entry_polygons)]
            if len(entry_polygon_instance_ids) < len(entry_polygons):
                entry_polygon_instance_ids.extend([0 for _ in range(len(entry_polygons) - len(entry_polygon_instance_ids))])
            elif len(entry_polygon_instance_ids) > len(entry_polygons):
                entry_polygon_instance_ids = entry_polygon_instance_ids[: len(entry_polygons)]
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

        collected_by_split.setdefault(split, {})[os.path.normpath(str(image_path))] = {
            "boxes": entry_boxes,
            "labels": entry_labels,
            "box_instance_ids": entry_box_instance_ids,
            "polygons": entry_polygons,
            "polygon_labels": entry_polygon_labels,
            "polygon_instance_ids": entry_polygon_instance_ids,
        }

    results: List[Tuple[str, bool, Optional[Exception]]] = []
    yolo_bbox_enabled = export_yolo if export_yolo_bbox is None else bool(export_yolo_bbox)
    yolo_seg_enabled = export_yolo if export_yolo_seg is None else bool(export_yolo_seg)
    export_yolo_any = yolo_bbox_enabled or yolo_seg_enabled
    voc_bbox_enabled = export_voc if export_voc_bbox is None else bool(export_voc_bbox)
    voc_seg_enabled = export_voc if export_voc_seg is None else bool(export_voc_seg)
    export_voc_any = voc_bbox_enabled or voc_seg_enabled
    export_mask = any([export_mask_binary, export_mask_multiclass, export_mask_instance, export_mask_instance_rgb])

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
                    from PIL import Image
                    with Image.open(image_path) as img:
                        iw, ih = img.size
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
            results.append((f"YOLO ({split_name})", yolo_ok, None if yolo_ok else Exception("YOLO export failed")))

        if export_coco:
            if on_split_stage is not None:
                on_split_stage("COCO", split_name)
            has_any_polygons = any(bool(entry.get("polygons")) for entry in split_annotations.values())
            coco_kind_dir = "instance" if has_any_polygons else "bbox"
            coco_output_dir = os.path.join(output_root, coco_kind_dir, "coco")
            coco_ok = export_annotations_to_coco(
                split_annotations,
                coco_output_dir,
                class_labels,
                split_images,
                dataset_path,
            )
            results.append((f"COCO ({split_name})", coco_ok, None if coco_ok else Exception("COCO export failed")))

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
                    "polygons": list(data.get("polygons", [])) if voc_seg_enabled else [],
                    "polygon_labels": list(data.get("polygon_labels", [])) if voc_seg_enabled else [],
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

                try:
                    from PIL import Image
                    with Image.open(image_path) as img:
                        image_width, image_height = img.size
                except Exception:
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
                    )

            results.append((f"Masks ({split_name})", mask_ok, None if mask_ok else Exception("Mask export failed")))

    return results

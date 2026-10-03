from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Callable

import os
import json

from core.io.utils import image_mask_patterns

INDEX_VERSION = 9
CACHE_FILENAME = ".crack_to_label_index.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".pgm"}
SPLITS = ["train", "val", "valid", "validation", "test"]


@dataclass
class DatasetIndex:
    dataset_path: str
    images: List[str]
    image_extensions: List[str]
    mask_files: Dict[str, List[str]]
    label_files: Dict[str, List[str]]
    voc_files: Dict[str, List[str]]
    coco_files: List[str]
    dir_mtimes: Dict[str, int]
    annotation_stats: Optional[AnnotationStats] = None
    version: int = INDEX_VERSION


@dataclass
class AnnotationStats:
    """Cached annotation statistics."""
    bbox_files: int = 0
    total_boxes: int = 0
    polygon_files: int = 0
    total_polygons: int = 0
    mask_files: int = 0
    formats: Dict[str, Dict[str, int]] = None
    annotation_types: List[str] = None
    
    def __post_init__(self):
        if self.formats is None:
            self.formats = {
                "YOLO_BBOX": {"count": 0, "boxes": 0},
                "YOLO_SEG": {"count": 0, "polygons": 0},
                "VOC": {"count": 0, "boxes": 0, "polygons": 0},
                "COCO": {"count": 0, "boxes": 0, "polygons": 0},
                "IMAGE_MASK": {"count": 0}
            }
        if self.annotation_types is None:
            self.annotation_types = []
    
    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AnnotationStats":
        if isinstance(data, cls):
            return data
        if not data:
            return cls()

        stats = cls()
        stats.bbox_files = int(data.get("bbox_files", 0))
        stats.total_boxes = int(data.get("total_boxes", 0))
        stats.polygon_files = int(data.get("polygon_files", 0))
        stats.total_polygons = int(data.get("total_polygons", 0))
        stats.mask_files = int(data.get("mask_files", 0))
        stats.formats = data.get("formats", stats.formats)
        stats.annotation_types = data.get("annotation_types", stats.annotation_types)
        return stats


def _norm_rel(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def _iter_image_files(root: str, dataset_path: str):
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir():
                        stack.append(entry.path)
                    elif entry.is_file():
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext in IMAGE_EXTENSIONS:
                            yield _norm_rel(entry.path, dataset_path)
        except FileNotFoundError:
            continue


def _count_image_files(root: str) -> int:
    count = 0
    for cur, _, files in os.walk(root):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                count += 1
    return count


def _list_files(dir_path: str) -> List[str]:
    names: List[str] = []
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                if entry.is_file():
                    names.append(entry.name)
    except FileNotFoundError:
        pass
    return names


def _existing_dirs(dataset_path: str) -> List[str]:
    dirs: List[str] = []

    def add(p: str):
        if not os.path.isdir(p):
            return
        for current, subdirs, _ in os.walk(p):
            dirs.append(current)
            subdirs.sort()

    add(os.path.join(dataset_path, "images"))
    add(os.path.join(dataset_path, "masks"))
    add(os.path.join(dataset_path, "mask"))
    add(os.path.join(dataset_path, "labels"))
    add(os.path.join(dataset_path, "annotations"))
    add(os.path.join(dataset_path, "Annotations"))

    for split in SPLITS:
        add(os.path.join(dataset_path, split, "images"))
        add(os.path.join(dataset_path, split, "masks"))
        add(os.path.join(dataset_path, split, "mask"))
        add(os.path.join(dataset_path, split, "labels"))
        add(os.path.join(dataset_path, split, "annotations"))
        add(os.path.join(dataset_path, split, "Annotations"))

    return dirs


def _dir_mtimes(dataset_path: str) -> Dict[str, int]:
    mtimes: Dict[str, int] = {}
    for d in _existing_dirs(dataset_path):
        rel = _norm_rel(d, dataset_path)
        try:
            mtimes[rel] = os.stat(d).st_mtime_ns
        except FileNotFoundError:
            continue
    return mtimes


def _is_probable_packed_yolo_bbox(values: List[float]) -> bool:
    """Heuristic for custom YOLO rows packed as class + (x,y,w,h)*N."""
    if len(values) < 8 or len(values) % 4 != 0:
        return False

    for i in range(0, len(values), 4):
        x, y, w, h = values[i : i + 4]
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return False
    return True


def _parse_yolo_line_counts(line: str) -> tuple[int, int]:
    """Return (bbox_count, polygon_count) for one YOLO txt row."""
    payload = line.split("#", 1)[0].strip()
    if not payload:
        return 0, 0

    parts = payload.split()
    if len(parts) < 5:
        return 0, 0

    try:
        int(parts[0])  # class id
        values = [float(v) for v in parts[1:]]
    except Exception:
        return 0, 0

    if len(parts) == 5:
        return 1, 0

    coord_count = len(values)
    if coord_count >= 6 and coord_count % 2 == 0:
        return 0, 1
    if coord_count >= 8 and coord_count % 4 == 0 and _is_probable_packed_yolo_bbox(values):
        return coord_count // 4, 0
    return 0, 0


def _count_yolo_boxes(txt_path: str) -> int:
    """Count YOLO bbox rows in a txt file."""
    count = 0
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                b, _p = _parse_yolo_line_counts(line)
                count += b
    except Exception:
        pass
    return count


def _count_yolo_polygons(txt_path: str) -> int:
    """Count YOLO segmentation rows in a txt file."""
    count = 0
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                _b, p = _parse_yolo_line_counts(line)
                count += p
    except Exception:
        pass
    return count


def _count_voc_annotations(xml_path: str) -> tuple:
    """Count boxes and polygons in a VOC XML file."""
    import xml.etree.ElementTree as ET
    boxes = 0
    polygons = 0
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for obj in root.findall('object'):
            if obj.find('bndbox') is not None:
                boxes += 1
            if obj.find('polygon') is not None:
                polygons += 1
    except Exception:
        pass
    return boxes, polygons


def _parse_coco_stats(json_path: str) -> dict:
    """Parse COCO JSON and return total stats."""
    stats = {
        "total_boxes": 0,
        "total_polygons": 0,
        "image_count": 0,
        "bbox_image_count": 0,
        "polygon_image_count": 0,
    }
    try:
        with open(json_path, 'r') as f:
            coco_data = json.load(f)
        
        stats["image_count"] = len(coco_data.get("images", []))
        bbox_image_ids = set()
        polygon_image_ids = set()
        
        for ann in coco_data.get("annotations", []):
            seg = ann.get("segmentation")
            has_segmentation = (isinstance(seg, list) and len(seg) > 0) or (
                isinstance(seg, dict) and bool(seg)
            )

            if "bbox" in ann and ann["bbox"]:
                stats["total_boxes"] += 1
                if ann.get("image_id") is not None:
                    bbox_image_ids.add(int(ann["image_id"]))

            if has_segmentation and isinstance(seg, list):
                stats["total_polygons"] += len(seg)
                if ann.get("image_id") is not None:
                    polygon_image_ids.add(int(ann["image_id"]))

        stats["bbox_image_count"] = len(bbox_image_ids)
        stats["polygon_image_count"] = len(polygon_image_ids)
    except Exception:
        pass
    return stats


def _scan_annotation_stats(dataset_path: str, index: 'DatasetIndex') -> Dict:
    """Scan annotation files and compute statistics."""
    stats = {
        "bbox_files": 0,
        "total_boxes": 0,
        "polygon_files": 0,
        "total_polygons": 0,
        "mask_files": 0,
        "formats": {
            "YOLO_BBOX": {"count": 0, "boxes": 0},
            "YOLO_SEG": {"count": 0, "polygons": 0},
            "VOC": {"count": 0, "boxes": 0, "polygons": 0},
            "COCO": {"count": 0, "boxes": 0, "polygons": 0},
            "IMAGE_MASK": {"count": 0}
        },
        "annotation_types": []
    }
    
    # Process YOLO labels
    for dir_rel, files in index.label_files.items():
        for fname in files:
            if fname.endswith('.txt'):
                fpath = os.path.join(dataset_path, dir_rel, fname)
                # Check for bboxes (5 values per line)
                box_count = _count_yolo_boxes(fpath)
                if box_count > 0:
                    stats["formats"]["YOLO_BBOX"]["count"] += 1
                    stats["formats"]["YOLO_BBOX"]["boxes"] += box_count
                    stats["bbox_files"] += 1
                    stats["total_boxes"] += box_count
                # Check for polygons (>5 values per line)
                poly_count = _count_yolo_polygons(fpath)
                if poly_count > 0:
                    stats["formats"]["YOLO_SEG"]["count"] += 1
                    stats["formats"]["YOLO_SEG"]["polygons"] += poly_count
                    stats["polygon_files"] += 1
                    stats["total_polygons"] += poly_count
    
    # Process image masks in masks/ folder
    for dir_rel, files in index.mask_files.items():
        for fname in files:
            base_name = os.path.splitext(fname)[0]
            if fname in image_mask_patterns(base_name):
                stats["formats"]["IMAGE_MASK"]["count"] += 1
                stats["mask_files"] += 1
    
    # Process VOC files
    for dir_rel, files in index.voc_files.items():
        for fname in files:
            if fname.endswith('.xml'):
                fpath = os.path.join(dataset_path, dir_rel, fname)
                boxes, polys = _count_voc_annotations(fpath)
                if boxes > 0 or polys > 0:
                    stats["formats"]["VOC"]["count"] += 1
                    stats["formats"]["VOC"]["boxes"] += boxes
                    stats["formats"]["VOC"]["polygons"] += polys
                    if boxes > 0:
                        stats["bbox_files"] += 1
                        stats["total_boxes"] += boxes
                    if polys > 0:
                        stats["polygon_files"] += 1
                        stats["total_polygons"] += polys
    
    # Process COCO files
    for coco_rel in index.coco_files:
        fpath = os.path.join(dataset_path, coco_rel)
        coco_stats = _parse_coco_stats(fpath)
        if coco_stats["image_count"] > 0:
            stats["formats"]["COCO"]["count"] += coco_stats["image_count"]
            stats["formats"]["COCO"]["boxes"] += coco_stats["total_boxes"]
            stats["formats"]["COCO"]["polygons"] += coco_stats["total_polygons"]
            if coco_stats["total_boxes"] > 0:
                stats["bbox_files"] += int(coco_stats.get("bbox_image_count", 0))
                stats["total_boxes"] += coco_stats["total_boxes"]
            if coco_stats["total_polygons"] > 0:
                stats["polygon_files"] += int(coco_stats.get("polygon_image_count", 0))
                stats["total_polygons"] += coco_stats["total_polygons"]
    
    # Build annotation types summary
    annotation_types = []
    if stats["formats"]["YOLO_BBOX"]["count"] > 0:
        annotation_types.append("YOLO Box")
    if stats["formats"]["YOLO_SEG"]["count"] > 0:
        annotation_types.append("YOLO Seg")
    if stats["formats"]["VOC"]["count"] > 0:
        annotation_types.append("Pascal VOC")
    if stats["formats"]["COCO"]["count"] > 0:
        annotation_types.append("COCO")
    if stats["formats"]["IMAGE_MASK"]["count"] > 0:
        annotation_types.append("Image Mask")
    
    stats["annotation_types"] = annotation_types
    
    return stats


def build_index(
    dataset_path: str,
    progress_cb: Optional[Callable[[int, str], None]] = None
) -> DatasetIndex:
    def emit(percent: int, message: str):
        if progress_cb:
            progress_cb(percent, message)

    emit(10, "Scanning image files...")
    images: List[str] = []
    image_roots: List[str] = []

    root_images = os.path.join(dataset_path, "images")
    if os.path.isdir(root_images):
        image_roots.append(root_images)

    for split in SPLITS:
        split_images = os.path.join(dataset_path, split, "images")
        if os.path.isdir(split_images):
            image_roots.append(split_images)

    total_images = 0
    for root in image_roots:
        total_images += _count_image_files(root)

    scanned_images = 0
    emit_every = max(1, total_images // 100)

    for root in image_roots:
        for rel_path in _iter_image_files(root, dataset_path):
            images.append(rel_path)
            scanned_images += 1
            if total_images and (scanned_images % emit_every == 0 or scanned_images == total_images):
                percent = 10 + int((scanned_images / total_images) * 40)
                emit(percent, f"Scanning images... {scanned_images}/{total_images}")

    images = sorted(set(images))
    image_extensions = sorted({os.path.splitext(p)[1].lower() for p in images})
    
    emit(55, "Scanning labels and masks...")
    mask_files: Dict[str, List[str]] = {}
    label_files: Dict[str, List[str]] = {}
    voc_files: Dict[str, List[str]] = {}

    def add_files(dir_path: str, target: Dict[str, List[str]]):
        if not os.path.isdir(dir_path):
            return
        for current, subdirs, _ in os.walk(dir_path):
            rel = _norm_rel(current, dataset_path)
            target[rel] = _list_files(current)
            subdirs.sort()
    
    add_files(os.path.join(dataset_path, "masks"), mask_files)
    add_files(os.path.join(dataset_path, "mask"), mask_files)
    add_files(os.path.join(dataset_path, "labels"), label_files)
    annotations_lower = os.path.join(dataset_path, "annotations")
    annotations_upper = os.path.join(dataset_path, "Annotations")
    if os.path.isdir(annotations_lower):
        add_files(annotations_lower, voc_files)
    elif os.path.isdir(annotations_upper):
        add_files(annotations_upper, voc_files)

    for split in SPLITS:
        add_files(os.path.join(dataset_path, split, "masks"), mask_files)
        add_files(os.path.join(dataset_path, split, "mask"), mask_files)
        add_files(os.path.join(dataset_path, split, "labels"), label_files)
        split_ann_lower = os.path.join(dataset_path, split, "annotations")
        split_ann_upper = os.path.join(dataset_path, split, "Annotations")
        if os.path.isdir(split_ann_lower):
            add_files(split_ann_lower, voc_files)
        elif os.path.isdir(split_ann_upper):
            add_files(split_ann_upper, voc_files)
    
    emit(70, "Scanning COCO files...")
    coco_files: List[str] = []
    for root, _, files in os.walk(dataset_path):
        if "annotation" not in root.lower():
            continue
        for f in files:
            if f.lower().endswith(".json"):
                coco_files.append(_norm_rel(os.path.join(root, f), dataset_path))
    coco_files = sorted(set(coco_files))

    index = DatasetIndex(
        dataset_path=dataset_path,
        images=images,
        image_extensions=image_extensions,
        mask_files=mask_files,
        label_files=label_files,
        voc_files=voc_files,
        coco_files=coco_files,
        dir_mtimes=_dir_mtimes(dataset_path),
        annotation_stats=None,
    )

    emit(85, "Computing annotation stats...")
    index.annotation_stats = AnnotationStats.from_dict(_scan_annotation_stats(dataset_path, index))
    
    emit(90, "Finalizing index...")
    return index


def load_or_build_index(
    dataset_path: str,
    cache_filename: str = CACHE_FILENAME,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    *,
    write_cache: bool = True,
) -> DatasetIndex:
    """Load a valid cached index or build a replacement."""
    cache_path = os.path.join(dataset_path, cache_filename)
    dir_mtimes = _dir_mtimes(dataset_path)
    previous_label_aliases: Dict[str, str] = {}

    if progress_cb:
        progress_cb(0, "Checking index cache...")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_aliases = data.get("label_aliases")
            if isinstance(raw_aliases, dict):
                for raw_k, raw_v in raw_aliases.items():
                    src = str(raw_k or "").strip()
                    dst = str(raw_v or "").strip()
                    if not src or not dst or src == dst:
                        continue
                    previous_label_aliases[src] = dst
            if data.get("version") == INDEX_VERSION and data.get("dir_mtimes") == dir_mtimes:
                # Reconstruct DatasetIndex from cached data
                if progress_cb:
                    progress_cb(100, "Index loaded from cache.")
                return DatasetIndex(
                    dataset_path=data["dataset_path"],
                    images=data["images"],
                    image_extensions=data["image_extensions"],
                    mask_files=data["mask_files"],
                    label_files=data["label_files"],
                    voc_files=data["voc_files"],
                    coco_files=data["coco_files"],
                    dir_mtimes=data["dir_mtimes"],
                    annotation_stats=AnnotationStats.from_dict(data.get("annotation_stats")),
                    version=data["version"]
                )
        except Exception:
            pass

    index = build_index(dataset_path, progress_cb=progress_cb)
    if not write_cache:
        if progress_cb:
            progress_cb(100, "Index ready.")
        return index
    write_index_cache(index, cache_filename=cache_filename, progress_cb=progress_cb)
    if progress_cb:
        progress_cb(100, "Index ready.")
    return index


def write_index_cache(
    index: DatasetIndex,
    cache_filename: str = CACHE_FILENAME,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> None:
    """Persist a rebuilt index when its directory snapshot is still current."""
    try:
        dataset_path = index.dataset_path
        if not os.path.isdir(dataset_path) or _dir_mtimes(dataset_path) != index.dir_mtimes:
            return

        cache_path = os.path.join(dataset_path, cache_filename)
        previous_label_aliases: Dict[str, str] = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    raw_aliases = data.get("label_aliases")
                    if isinstance(raw_aliases, dict):
                        for raw_k, raw_v in raw_aliases.items():
                            src = str(raw_k or "").strip()
                            dst = str(raw_v or "").strip()
                            if src and dst and src != dst:
                                previous_label_aliases[src] = dst
                    required = {
                        "dataset_path", "images", "image_extensions", "mask_files",
                        "label_files", "voc_files", "coco_files", "dir_mtimes",
                        "annotation_stats", "version",
                    }
                    if (
                        data.get("version") == index.version
                        and data.get("dir_mtimes") == index.dir_mtimes
                        and required.issubset(data)
                    ):
                        return
            except Exception:
                pass

        if _dir_mtimes(dataset_path) != index.dir_mtimes:
            return
        if progress_cb:
            progress_cb(95, "Writing index cache...")
        payload: Dict[str, Any] = asdict(index)
        if previous_label_aliases:
            payload["label_aliases"] = previous_label_aliases
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)
    except Exception:
        pass

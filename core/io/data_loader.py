"""
Functions to load dataset images and corresponding segmentation masks.

This module provides:
- find_mask_file: Find the corresponding mask file for an image
- load_images: Load all images from a dataset directory
- load_image_and_mask_pil: Load a single image and its corresponding mask
- validate_dataset_structure: Validate that the dataset has the correct structure
- find_source_annotation_files: Find dataset-native annotations across supported formats
- find_output_annotation_files: Find Crack to Label app output only
- extract_dataset_labels: Extract unique class labels from the dataset
- load_yolo_annotations: Load annotations from YOLO format txt file
- load_coco_annotations: Load annotations from COCO format JSON file
- load_voc_annotations: Load annotations from Pascal VOC format xml file
"""
from __future__ import annotations

from typing import Tuple, Optional, List, Dict, Callable, Iterator, Set

import os
import threading
import cv2
import numpy as np
import json
from PIL import Image
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from functools import lru_cache

from core.io.image import exif_transpose
from core.io.dataset_idx import DatasetIndex, load_or_build_index
from core.services.mask import collapse_mask_channels, normalize_mask_values, load_and_binarize_mask
from core.io.utils import (
    image_annotation_dir,
    image_mask_patterns,
    image_path_context,
    resolve_dataset_export_read_dirs,
)


def _directory_file_names(
    directory: str,
    cache: Optional[Dict[str, frozenset[str]]] = None,
) -> frozenset[str]:
    """Return directory entries, optionally reusing one request-local inventory."""
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    normalized = os.path.normcase(os.path.normpath(directory)) if context is not None else os.path.normpath(directory)
    if cache is not None and normalized in cache:
        return cache[normalized]
    if context is not None:
        context.operation_counts["directory_scans"] += 1
        context.assert_safe_directory(normalized)
    try:
        with os.scandir(normalized) as entries:
            names = frozenset(
                (os.path.normcase(entry.name) if context is not None else entry.name)
                for entry in entries
                if entry.is_file()
            )
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        names = frozenset()
    if cache is not None:
        cache[normalized] = names
    return names


def _file_exists(
    path: str,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> bool:
    if directory_cache is None:
        return os.path.isfile(path)
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    basename = os.path.basename(path)
    if context is not None:
        basename = os.path.normcase(basename)
    return basename in _directory_file_names(
        os.path.dirname(path), directory_cache
    )


def find_mask_file(
    image_filename: str,
    annotations_dir: str,
    *,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> Optional[str]:
    """
    Find the corresponding mask file for an image.
    
    Args:
        image_filename (str): Name of the image file (can be relative path)
        annotations_dir (str): Directory containing mask files (e.g. dataset/masks)
        
    Returns:
        str or None: Name of the corresponding mask file, or None if not found
    """
    if not os.path.exists(annotations_dir):
        pass
        
    base_name = os.path.splitext(os.path.basename(image_filename))[0]
    mask_patterns = image_mask_patterns(base_name)
    
    names = _directory_file_names(annotations_dir, directory_cache)
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    for pattern in mask_patterns:
        lookup = os.path.normcase(pattern) if context is not None else pattern
        if lookup in names:
            return pattern
    
    return None


def find_output_class_mask(image_filename: str, dataset_path: str) -> Optional[str]:
    """Return the app's multiclass mask (pixel = class index + 1) for an image."""
    for output_root in resolve_dataset_export_read_dirs(
        dataset_path, image_filename, "output", use_split_dirs=True
    ):
        mask_dir = os.path.join(output_root, "mask", "multiclass_mask")
        mask_file = find_mask_file(os.path.basename(image_filename), mask_dir)
        if mask_file:
            return os.path.join(mask_dir, mask_file)
    return None


def find_image_mask_path(image_filename: str, dataset_path: str) -> Optional[str]:
    """Resolve the source mask paired with an image without flattening its path."""
    for source_dir in ("masks", "mask"):
        mask_dir = image_annotation_dir(dataset_path, image_filename, source_dir)
        mask_file = find_mask_file(os.path.basename(image_filename), mask_dir)
        if mask_file:
            return os.path.join(mask_dir, mask_file)
    return None


def load_images(
    dataset_path: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    *,
    write_cache: bool = True,
) -> List[str]:
    """
    Load all image files from the dataset directory (recursively if splits exist).
    
    Args:
        dataset_path (str): Path to the dataset directory
        progress_cb (callable, optional): Progress callback receiving (percent, message)
        
    Returns:
        list: List of image filenames (relative to dataset_path)
    """
    index = load_or_build_index(dataset_path, progress_cb=progress_cb, write_cache=write_cache)
    return index.images


def load_image_and_mask_pil(
    image_path: str,
    mask_path: str,
    *,
    orientation_cache_dir: Optional[str] = None,
) -> Tuple[Optional[Image.Image], Optional[np.ndarray]]:
    """
    Load image (PIL) and its corresponding mask (numpy), using one image open.
    """
    try:
        from core.io.image import get_exif_orientation

        image_pil = Image.open(image_path)
        orientation = get_exif_orientation(image_pil)
        image_transposed = exif_transpose(image_pil)

        if not os.path.exists(mask_path):
            return image_transposed, None

        mask_pil = load_and_binarize_mask(
            mask_path,
            orientation=orientation,
            target_size=image_transposed.size,
            raw_size=image_pil.size,
            corrected_image=image_transposed,
            image_path=image_path,
            dataset_root=os.path.commonpath([os.path.dirname(image_path), os.path.dirname(mask_path)]),
            orientation_cache_dir=orientation_cache_dir,
        )
        if mask_pil is None:
            return image_transposed, None
        mask = np.array(mask_pil)

        if (image_transposed.height, image_transposed.width) != mask.shape[:2]:
            mask = cv2.resize(
                mask,
                (image_transposed.width, image_transposed.height),
                interpolation=cv2.INTER_NEAREST,
            )

        return image_transposed, mask
    except Exception as e:
        print(f"Error loading image or mask: {e}")
        return image_pil if "image_pil" in locals() else None, None


def _file_mtime_ns(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except FileNotFoundError:
        return 0


@lru_cache(maxsize=16)
def _load_image_and_mask_cached(
    image_path: str,
    mask_path: str,
    image_mtime_ns: int,
    mask_mtime_ns: int,
) -> Tuple[Optional[Image.Image], Optional[np.ndarray]]:
    return load_image_and_mask_pil(image_path, mask_path)


def load_image_and_mask_cached(image_path: str, mask_path: str) -> Tuple[Optional[Image.Image], Optional[np.ndarray]]:
    return _load_image_and_mask_cached(
        image_path,
        mask_path,
        _file_mtime_ns(image_path),
        _file_mtime_ns(mask_path),
    )


def load_image_payload(
    dataset_path: str,
    fname: str,
    *,
    orientation_cache_dir: Optional[str] = None,
) -> dict:
    path = os.path.join(dataset_path, fname)
    with Image.open(path) as img_raw:
        raw_size = img_raw.size
        image_format = img_raw.format
        try:
            from core.io.image import get_exif_orientation
            orientation = get_exif_orientation(img_raw)
        except Exception:
            orientation = 1
        image = exif_transpose(img_raw).copy()
        image.format = image_format

    mask_path = find_image_mask_path(fname, dataset_path)

    mask = None
    if mask_path:
        mask = load_and_binarize_mask(
            mask_path,
            orientation,
            target_size=image.size if image else None,
            raw_size=raw_size,
            corrected_image=image,
            image_path=path,
            dataset_root=dataset_path,
            orientation_cache_dir=orientation_cache_dir,
        )
        if mask and image and mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)

    return {
        "image": image,
        "raw_size": raw_size,
        "orientation": orientation,
        "mask": mask,
        "mask_path": mask_path,
    }


def validate_dataset_structure(
    dataset_path: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    *,
    write_cache: bool = True,
) -> Tuple[bool, str, Optional[DatasetIndex]]:
    """
    Validate that the dataset has the correct structure.
    """
    if not os.path.exists(dataset_path):
        return False, f"Dataset path does not exist: {dataset_path}", None
    
    if not os.path.isdir(dataset_path):
        return False, f"Dataset path is not a directory: {dataset_path}", None
    
    # Build/reuse index once and validate images
    index = load_or_build_index(dataset_path, progress_cb=progress_cb, write_cache=write_cache)
    if not index.images:
        return False, "No image files found in images/ directory or train/test/valid splits.", index
    
    return True, f"Dataset structure is valid. Found {len(index.images)} images.", index


def get_dataset_info(
    dataset_path: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    *,
    write_cache: bool = True,
) -> dict:
    """Get comprehensive dataset information from cached index."""
    info = {
        "path": dataset_path,
        "valid": False,
        "num_images": 0,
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
        "annotation_types": [],
        "error": None
    }
    
    try:
        is_valid, message, index = validate_dataset_structure(
            dataset_path, progress_cb=progress_cb, write_cache=write_cache
        )
        info["valid"] = is_valid
        
        if not is_valid:
            info["error"] = message
            return info
        
        info["num_images"] = len(index.images)
        if index.annotation_stats:
            stats = index.annotation_stats
            info["bbox_files"] = stats.bbox_files
            info["total_boxes"] = stats.total_boxes
            info["polygon_files"] = stats.polygon_files
            info["total_polygons"] = stats.total_polygons
            info["mask_files"] = stats.mask_files
            info["formats"] = stats.formats or info["formats"]
            info["annotation_types"] = stats.annotation_types or []
        
    except Exception as e:
        info["error"] = str(e)
        import traceback
        traceback.print_exc()
    
    return info


def _is_probable_packed_yolo_bbox(values: List[float]) -> bool:
    """Heuristic for custom YOLO rows packed as class + (x,y,w,h)*N."""
    if len(values) < 8 or len(values) % 4 != 0:
        return False

    for i in range(0, len(values), 4):
        x, y, w, h = values[i : i + 4]
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            return False
    return True


def _parse_yolo_line(line: str) -> tuple[str, Optional[int], List[float]]:
    """
    Parse one YOLO line and classify it.

    Returns:
        (kind, class_id, values)
        kind in {"bbox", "bbox_packed", "seg", ""}
    """
    payload = line.split("#", 1)[0].strip()
    if not payload:
        return "", None, []

    parts = payload.split()
    if len(parts) < 5:
        return "", None, []

    try:
        class_id = int(parts[0])
        values = [float(v) for v in parts[1:]]
    except Exception:
        return "", None, []

    if len(parts) == 5:
        return "bbox", class_id, values

    coord_count = len(values)
    if coord_count >= 6 and coord_count % 2 == 0:
        return "seg", class_id, values
    if coord_count >= 8 and coord_count % 4 == 0 and _is_probable_packed_yolo_bbox(values):
        return "bbox_packed", class_id, values
    return "", None, []


_ANNOTATION_READ_SCOPE = threading.local()


@contextmanager
def annotation_read_context(read_context) -> Iterator[None]:
    """Share validated annotation parses during one read-only inventory."""
    previous = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    _ANNOTATION_READ_SCOPE.context = read_context
    try:
        yield
    finally:
        _ANNOTATION_READ_SCOPE.context = previous


def _load_mask_array(mask_path: str, read_context=None) -> np.ndarray:
    def decode(source, *, readonly: bool) -> np.ndarray:
        with Image.open(source) as mask_image:
            mask_image.load()
            mask_array = np.array(mask_image)
        if readonly:
            mask_array.setflags(write=False)
        return mask_array

    if read_context is None:
        return decode(mask_path, readonly=False)

    from io import BytesIO

    return read_context.cached_annotation_parse(
        mask_path,
        "mask",
        lambda: decode(
            BytesIO(read_context.read_bytes(mask_path, read_context.dataset_root)),
            readonly=True,
        ),
    )


def _parsed_yolo_rows(txt_path: str):
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)

    def parse():
        if context is None:
            with open(txt_path, "r", encoding="utf-8", errors="ignore") as handle:
                text = handle.read()
        else:
            text = context.read_bytes(txt_path, context.dataset_root).decode("utf-8")
        return tuple(
            (*_parse_yolo_line(line), bool(line.split("#", 1)[0].strip()))
            for line in text.splitlines()
        )

    if context is None:
        return parse()
    return context.cached_annotation_parse(txt_path, "yolo", parse)


def extract_dataset_labels(dataset_path: str) -> List[str]:
    """
    Extract unique class labels from the dataset.
    
    Args:
        dataset_path (str): Path to the dataset directory
        
    Returns:
        list: List of unique class labels found
    """
    labels = set()

    def _is_generated_output_path(path: str) -> bool:
        """
        Ignore app-generated export folders (*/output/*), including split-aware
        paths such as train/output or val/output.
        """
        try:
            rel = os.path.relpath(path, dataset_path)
        except Exception:
            rel = path
        parts = [p.strip().lower() for p in rel.replace("\\", "/").split("/") if p.strip()]
        return "output" in parts
    
    # 0. Check data.yaml (YOLO standard)
    yaml_path = os.path.join(dataset_path, "data.yaml")
    if os.path.exists(yaml_path):
        # Prefer real YAML parsing when available.
        try:
            import yaml  # type: ignore

            with open(yaml_path, "r", encoding="utf-8", errors="ignore") as f:
                y = yaml.safe_load(f) or {}
            names = y.get("names")
            parsed: List[str] = []
            if isinstance(names, list):
                parsed = [str(v).strip() for v in names if str(v).strip()]
            elif isinstance(names, dict):
                def _key_rank(k):
                    s = str(k).strip()
                    return (0, int(s)) if s.isdigit() else (1, s)
                parsed = [str(v).strip() for _, v in sorted(names.items(), key=lambda kv: _key_rank(kv[0])) if str(v).strip()]
            if parsed:
                return parsed
        except Exception:
            pass

        # Fallback lightweight parser.
        try:
            with open(yaml_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                in_names = False

                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("names:"):
                        if "[" in stripped and "]" in stripped:
                            content = stripped.split("[", 1)[1].split("]", 1)[0]
                            for item in content.split(","):
                                lbl = item.strip().strip("'").strip('"')
                                if lbl:
                                    labels.add(lbl)
                        else:
                            in_names = True
                    elif in_names:
                        if not line.startswith((" ", "\t")) and ":" in line:
                            in_names = False  # New section
                        elif stripped.startswith("- "):
                            lbl = stripped[2:].strip()
                            if lbl:
                                labels.add(lbl)
                        elif ":" in stripped:
                            val = stripped.split(":", 1)[1].strip().strip("'").strip('"')
                            if val:
                                labels.add(val)
            if labels:
                return sorted(list(labels))
        except Exception as e:
            print(f"Error parsing data.yaml: {e}")

    # 1. Check YOLO (labels/classes.txt)
    classes_txt_paths = []
    for root, _, files in os.walk(dataset_path):
        if _is_generated_output_path(root):
            continue
        if "classes.txt" in files:
            classes_txt_paths.append(os.path.join(root, "classes.txt"))
    
    for p in classes_txt_paths:
        try:
            with open(p, 'r') as f:
                for line in f:
                    label = line.strip()
                    if label:
                        labels.add(label)
        except Exception:
            pass
            
    if labels:
        return sorted(list(labels))

    # 2. Check Pascal VOC (Annotations/*.xml)
    xml_count = 0
    for root, _, files in os.walk(dataset_path):
        if _is_generated_output_path(root):
            continue
        if xml_count >= 50: break
        for file in files:
            if file.lower().endswith('.xml'):
                try:
                    tree = ET.parse(os.path.join(root, file))
                    et_root = tree.getroot()
                    for obj in et_root.findall('object'):
                        name = obj.find('name')
                        if name is not None and name.text:
                            labels.add(name.text)
                    xml_count += 1
                    if xml_count >= 50: break
                except Exception:
                    continue
    
    # 3. Check COCO (annotations/*.json)
    for root, _, files in os.walk(dataset_path):
        if _is_generated_output_path(root):
            continue
        for file in files:
            if file.lower().endswith('.json'):
                if file.upper() == "METADATA.JSON":
                    continue
                try:
                    with open(os.path.join(root, file), 'r') as f:
                        data = json.load(f)
                        if "categories" in data:
                            for cat in data["categories"]:
                                if "name" in cat:
                                    labels.add(cat["name"])
                except Exception:
                    pass

    if labels:
        return sorted(list(labels))

    # 4. Fallback for YOLO datasets without classes.txt/data.yaml names:
    # infer observed class ids from label files.
    class_ids: Set[int] = set()
    label_roots = [
        os.path.join(dataset_path, "labels"),
        os.path.join(dataset_path, "train", "labels"),
        os.path.join(dataset_path, "val", "labels"),
        os.path.join(dataset_path, "valid", "labels"),
        os.path.join(dataset_path, "test", "labels"),
    ]
    for root in label_roots:
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            if not name.lower().endswith(".txt"):
                continue
            txt_path = os.path.join(root, name)
            try:
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        _, class_id, _ = _parse_yolo_line(line)
                        if class_id is not None:
                            class_ids.add(class_id)
            except Exception:
                continue

    if class_ids:
        return [str(i) for i in sorted(class_ids)]

    return []


@lru_cache(maxsize=8192)
def _cached_yolo_annotation_counts(
    txt_path: str,
    mtime_ns: int,
) -> tuple[int, int]:
    """Count YOLO rows once per file version for discovery and statistics."""
    del mtime_ns  # used only as part of the cache key
    boxes = 0
    polygons = 0
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                kind, _class_id, values = _parse_yolo_line(line)
                if kind == "bbox":
                    boxes += 1
                elif kind == "bbox_packed":
                    boxes += max(1, len(values) // 4)
                elif kind == "seg":
                    polygons += 1
    except Exception:
        pass
    return boxes, polygons


def count_yolo_annotations(txt_path: str) -> tuple[int, int]:
    """Return ``(boxes, polygons)`` with mtime-based cache invalidation."""
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    if context is not None:
        boxes = polygons = 0
        for kind, _class_id, values, _has_payload in _parsed_yolo_rows(txt_path):
            if kind == "bbox":
                boxes += 1
            elif kind == "bbox_packed":
                boxes += max(1, len(values) // 4)
            elif kind == "seg":
                polygons += 1
        return boxes, polygons
    try:
        mtime_ns = os.stat(txt_path).st_mtime_ns
    except OSError:
        return 0, 0
    return _cached_yolo_annotation_counts(txt_path, mtime_ns)


def _detect_yolo_format(txt_path: str) -> tuple[bool, bool]:
    """
    Peek into a YOLO txt file to detect if it contains bboxes and/or polygons.
    
    Returns:
        (has_bboxes, has_polygons): True if the file contains that annotation type
    """
    boxes, polygons = count_yolo_annotations(txt_path)
    return boxes > 0, polygons > 0


def _build_coco_image_annotation_presence(coco_json_path: str) -> tuple[frozenset[str], frozenset[str]]:
    """
    Build cached lookup sets for images that have COCO bbox and segmentation entries.

    Args:
        coco_json_path (str): COCO JSON path
        mtime_ns (int): File mtime to invalidate cache on updates

    Returns:
        (bbox_keys, seg_keys): frozensets of image basenames/stems with annotations
    """
    bbox_keys: set[str] = set()
    seg_keys: set[str] = set()

    try:
        context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
        if context is not None:
            image_id_to_filename, _categories, _by_name, _by_base, annotations_by_image = _coco_index(coco_json_path)
            image_keys_by_id = {}
            for image_id, filename in image_id_to_filename.items():
                file_norm = str(filename).strip().replace("\\", "/")
                base = os.path.basename(file_norm)
                image_keys_by_id[image_id] = (file_norm, base, os.path.splitext(base)[0])
            for image_id, annotations in annotations_by_image.items():
                if image_id not in image_keys_by_id:
                    continue
                file_norm, base, stem = image_keys_by_id[image_id]
                for ann in annotations:
                    bbox = ann.get("bbox")
                    seg = ann.get("segmentation")
                    has_seg = (isinstance(seg, list) and len(seg) > 0) or (isinstance(seg, dict) and bool(seg))
                    if isinstance(bbox, list) and len(bbox) >= 4:
                        bbox_keys.update((file_norm, base, stem))
                    if has_seg:
                        seg_keys.update((file_norm, base, stem))
            return frozenset(bbox_keys), frozenset(seg_keys)

        with open(coco_json_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        image_keys_by_id: dict[int, tuple[str, str]] = {}
        for image in coco_data.get("images", []):
            image_id = image.get("id")
            if image_id is None:
                continue
            file_name = str(image.get("file_name", "")).strip()
            if not file_name:
                continue
            file_norm = file_name.replace("\\", "/")
            base = os.path.basename(file_norm)
            stem = os.path.splitext(base)[0]
            image_keys_by_id[image_id] = (file_norm, base, stem)

        for ann in coco_data.get("annotations", []):
            image_id = ann.get("image_id")
            if image_id not in image_keys_by_id:
                continue
            file_norm, base, stem = image_keys_by_id[image_id]

            bbox = ann.get("bbox")
            seg = ann.get("segmentation")
            has_seg = (isinstance(seg, list) and len(seg) > 0) or (
                isinstance(seg, dict) and bool(seg)
            )

            # COCO instance annotations commonly carry both segmentation and bbox.
            # Treat bbox as a valid box source even when segmentation exists.
            if isinstance(bbox, list) and len(bbox) >= 4:
                bbox_keys.add(file_norm)
                bbox_keys.add(base)
                bbox_keys.add(stem)

            if has_seg:
                seg_keys.add(file_norm)
                seg_keys.add(base)
                seg_keys.add(stem)
    except Exception:
        pass

    return frozenset(bbox_keys), frozenset(seg_keys)


@lru_cache(maxsize=32)
def _cached_coco_image_annotation_presence(
    coco_json_path: str, mtime_ns: int
) -> tuple[frozenset[str], frozenset[str]]:
    del mtime_ns
    return _build_coco_image_annotation_presence(coco_json_path)


def _coco_image_annotation_presence(
    coco_json_path: str, mtime_ns: int
) -> tuple[frozenset[str], frozenset[str]]:
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    if context is not None:
        return context.cached_annotation_parse(
            coco_json_path,
            "coco-presence",
            lambda: _build_coco_image_annotation_presence(coco_json_path),
        )
    return _cached_coco_image_annotation_presence(coco_json_path, mtime_ns)


def find_source_annotation_files(
    image_filename: str,
    dataset_path: str,
    *,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> Dict[str, Tuple[str, str]]:
    """
    Find dataset-native source/reference annotations for one image.

    App-generated artifacts below ``output/`` are deliberately excluded.  Use
    :func:`find_output_annotation_files` for editable Crack to Label output.
    
    Args:
        image_filename (str): Relative path of the image file (e.g. "train/images/img.jpg")
        dataset_path (str): Root dataset directory.
        
    Returns:
        Dict mapping format to (file_path, subfolder_type):
        {
            "YOLO_BBOX": ("path/to/labels/img.txt", "labels"),
            "YOLO_SEG": ("path/to/masks/img.txt", "masks"),
            "VOC": ("path/to/Annotations/img.xml", "Annotations"),
            "COCO": ("path/to/_annotations.coco.json", "annotations"),
            "IMAGE_MASK": ("path/to/masks/img.png", "masks")
        }
    """
    results = {}
    
    base_name = os.path.splitext(os.path.basename(image_filename))[0]
    base_filename = os.path.basename(image_filename)
    image_norm = image_filename.replace("\\", "/")
    lookup_keys = {base_name, base_filename, image_norm}
    
    dataset_prefix, _ = image_path_context(image_filename)
    dataset_prefix_dir = (
        os.path.join(dataset_path, dataset_prefix) if dataset_prefix else dataset_path
    )
    labels_dir = image_annotation_dir(dataset_path, image_filename, "labels")
    mask_dirs = [
        ("masks", image_annotation_dir(dataset_path, image_filename, "masks")),
        ("mask", image_annotation_dir(dataset_path, image_filename, "mask")),
    ]
    annotations_dir = image_annotation_dir(dataset_path, image_filename, "annotations")
    annotations_upper_dir = image_annotation_dir(dataset_path, image_filename, "Annotations")

    # 1. Check source YOLO files.
    yolo_candidates = [(os.path.join(labels_dir, f"{base_name}.txt"), "labels")]
    for yolo_path, source in yolo_candidates:
        if not _file_exists(yolo_path, directory_cache):
            continue
        has_bboxes, has_polygons = _detect_yolo_format(yolo_path)
        if has_bboxes and "YOLO_BBOX" not in results:
            results["YOLO_BBOX"] = (yolo_path, source)
        if has_polygons and "YOLO_SEG" not in results:
            results["YOLO_SEG"] = (yolo_path, source)
        if "YOLO_BBOX" in results and "YOLO_SEG" in results:
            break
            
    # 2. Check source Pascal VOC files.
    voc_sources = [
        ("Annotations", os.path.join(annotations_upper_dir, f"{base_name}.xml")),
        ("annotations", os.path.join(annotations_dir, f"{base_name}.xml")),
    ]
    for voc_dir_name, voc_path in voc_sources:
        if _file_exists(voc_path, directory_cache):
            results["VOC"] = (voc_path, voc_dir_name)
            try:
                tree = ET.parse(voc_path)
                root = tree.getroot()
                segmented_elem = root.find('segmented')
                if segmented_elem is not None and segmented_elem.text == '1':
                    seg_candidates = [
                        ("SegmentationObject", image_annotation_dir(dataset_path, image_filename, "SegmentationObject")),
                        ("SegmentationClass", image_annotation_dir(dataset_path, image_filename, "SegmentationClass")),
                        *mask_dirs,
                    ]
                    for mask_folder, seg_dir in seg_candidates:
                        mask_file = find_mask_file(
                            os.path.basename(image_filename),
                            seg_dir,
                            directory_cache=directory_cache,
                        )
                        if mask_file:
                            results["VOC_SEG"] = (os.path.join(seg_dir, mask_file), mask_folder)
                            break
            except Exception:
                pass
            
            break

    # 3. Check source COCO files.
    coco_sources = [
        ("annotations", os.path.join(dataset_prefix_dir, "annotations")),
        ("Annotations", os.path.join(dataset_prefix_dir, "Annotations")),
    ]
    if os.path.normpath(dataset_prefix_dir) != os.path.normpath(dataset_path):
        coco_sources.extend(
            [
                ("annotations", os.path.join(dataset_path, "annotations")),
                ("Annotations", os.path.join(dataset_path, "Annotations")),
            ]
        )
    coco_sources.append(("root", dataset_path))
    coco_filenames = ["_annotations.coco.json", "annotations.json", "instances.json", "coco.json"]
    for coco_dir_name, coco_dir_path in coco_sources:
        for coco_filename in coco_filenames:
            coco_path = os.path.join(coco_dir_path, coco_filename)
            if not _file_exists(coco_path, directory_cache):
                continue

            try:
                mtime_ns = os.stat(coco_path).st_mtime_ns
            except OSError:
                continue

            bbox_keys, seg_keys = _coco_image_annotation_presence(coco_path, mtime_ns)
            has_bbox = any(key in bbox_keys for key in lookup_keys)
            has_seg = any(key in seg_keys for key in lookup_keys)

            if has_bbox and "COCO" not in results:
                results["COCO"] = (coco_path, coco_dir_name)
            if has_seg and "COCO_SEG" not in results:
                results["COCO_SEG"] = (coco_path, coco_dir_name)

            if "COCO" in results and "COCO_SEG" in results:
                break
        if "COCO" in results and "COCO_SEG" in results:
            break
    
    # 4. Check source image masks. Both common singular and plural roots are
    # supported; neither can ever fall through to app output.
    for source_name, mask_dir in mask_dirs:
        mask_file = find_mask_file(
            os.path.basename(image_filename),
            mask_dir,
            directory_cache=directory_cache,
        )
        if mask_file:
            results["IMAGE_MASK"] = (os.path.join(mask_dir, mask_file), source_name)
            break

    return results


def find_annotation_files(
    image_filename: str,
    dataset_path: str,
) -> Dict[str, Tuple[str, str]]:
    """Backward-compatible alias for source/reference annotation discovery."""
    return find_source_annotation_files(image_filename, dataset_path)


def _find_output_annotation_files_in_root(
    image_filename: str,
    output_root: str,
    *,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> Dict[str, Tuple[str, str]]:
    """Find one image's app outputs beneath exactly one resolved output root."""
    results: Dict[str, Tuple[str, str]] = {}
    image_norm = image_filename.replace("\\", "/")
    base_name = os.path.splitext(os.path.basename(image_filename))[0]
    base_filename = os.path.basename(image_filename)
    lookup_keys = {base_name, base_filename, image_norm}

    # 1) YOLO output files
    yolo_output_candidates = [
        (
            os.path.join(output_root, "bbox", "yolo", f"{base_name}.txt"),
            "output/bbox/yolo",
        ),
        (
            os.path.join(output_root, "mask", "yolo", f"{base_name}.txt"),
            "output/mask/yolo",
        ),
    ]
    for yolo_path, source in yolo_output_candidates:
        if not _file_exists(yolo_path, directory_cache):
            continue
        has_bboxes, has_polygons = _detect_yolo_format(yolo_path)
        if has_bboxes and "YOLO_BBOX" not in results:
            results["YOLO_BBOX"] = (yolo_path, source)
        if has_polygons and "YOLO_SEG" not in results:
            results["YOLO_SEG"] = (yolo_path, source)

    # 2) VOC output files
    voc_output_path = os.path.join(
        output_root, "bbox", "voc", f"{base_name}.xml"
    )
    if _file_exists(voc_output_path, directory_cache):
        results["VOC"] = (voc_output_path, "output/bbox/voc")

    voc_seg_candidates = [
        (
            "output/mask/voc/SegmentationObject",
            os.path.join(output_root, "mask", "voc", "SegmentationObject"),
        ),
        (
            "output/mask/voc/SegmentationClass",
            os.path.join(output_root, "mask", "voc", "SegmentationClass"),
        ),
    ]
    for source_name, seg_dir in voc_seg_candidates:
        mask_file = find_mask_file(
            os.path.basename(image_filename),
            seg_dir,
            directory_cache=directory_cache,
        )
        if mask_file:
            results["VOC_SEG"] = (os.path.join(seg_dir, mask_file), source_name)
            break

    # 3) COCO output files
    coco_dirs = [
        ("output/bbox/coco", os.path.join(output_root, "bbox", "coco")),
        (
            "output/instance/coco",
            os.path.join(output_root, "instance", "coco"),
        ),
    ]
    coco_filenames = ["_annotations.coco.json", "annotations.json", "instances.json", "coco.json"]
    for coco_dir_name, coco_dir in coco_dirs:
        for coco_filename in coco_filenames:
            coco_path = os.path.join(coco_dir, coco_filename)
            if not _file_exists(coco_path, directory_cache):
                continue

            try:
                mtime_ns = os.stat(coco_path).st_mtime_ns
            except OSError:
                continue

            bbox_keys, seg_keys = _coco_image_annotation_presence(coco_path, mtime_ns)
            has_bbox = any(key in bbox_keys for key in lookup_keys)
            has_seg = any(key in seg_keys for key in lookup_keys)

            if has_bbox and "COCO" not in results:
                results["COCO"] = (coco_path, coco_dir_name)
            if has_seg and "COCO_SEG" not in results:
                results["COCO_SEG"] = (coco_path, coco_dir_name)

            if "COCO" in results and "COCO_SEG" in results:
                break
        if "COCO" in results and "COCO_SEG" in results:
            break

    # 4) Image masks from output folders only
    mask_sources = [
        (
            "output/mask/binary_mask",
            os.path.join(output_root, "mask", "binary_mask"),
        ),
        (
            "output/mask/multiclass_mask",
            os.path.join(output_root, "mask", "multiclass_mask"),
        ),
        (
            "output/mask/instance_mask",
            os.path.join(output_root, "mask", "instance_mask"),
        ),
        (
            "output/mask/instance_rgb_mask",
            os.path.join(output_root, "mask", "instance_rgb_mask"),
        ),
        (
            "output/mask/voc/SegmentationClass",
            os.path.join(output_root, "mask", "voc", "SegmentationClass"),
        ),
        (
            "output/mask/voc/SegmentationObject",
            os.path.join(output_root, "mask", "voc", "SegmentationObject"),
        ),
    ]
    for source_name, mask_dir in mask_sources:
        mask_file = find_mask_file(
            os.path.basename(image_filename),
            mask_dir,
            directory_cache=directory_cache,
        )
        if mask_file:
            results["IMAGE_MASK"] = (os.path.join(mask_dir, mask_file), source_name)
            break

    return results


def find_output_annotation_files(
    image_filename: str,
    dataset_path: str,
    *,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> Dict[str, Tuple[str, str]]:
    """
    Find annotation files for an image from app output folders only.

    Canonical output is treated as one coherent annotation version. The legacy
    image-first location is consulted only when no canonical artifact exists,
    preventing canonical and legacy files from being merged silently.
    """
    for output_root in resolve_dataset_export_read_dirs(
        dataset_path, image_filename, "output", use_split_dirs=True
    ):
        results = _find_output_annotation_files_in_root(
            image_filename,
            output_root,
            directory_cache=directory_cache,
        )
        if results:
            return results
    return {}


def find_editable_annotation_files(
    image_filename: str,
    dataset_path: str,
    *,
    directory_cache: Optional[Dict[str, frozenset[str]]] = None,
) -> Dict[str, Tuple[str, str]]:
    """Resolve editable state with app output taking precedence over source."""
    results = find_source_annotation_files(
        image_filename,
        dataset_path,
        directory_cache=directory_cache,
    )
    results.update(
        find_output_annotation_files(
            image_filename,
            dataset_path,
            directory_cache=directory_cache,
        )
    )
    return results


def load_yolo_annotations(
    txt_path: str, 
    image_width: int, 
    image_height: int, 
    class_labels: List[str], 
    labels_from_dataset: bool = False,
    *,
    preserve_box_precision: bool = False,
    ) -> Tuple[List[List[float]], List[str], List[List[Tuple[float, float]]], List[str]]:
    """
    Load annotations from a YOLO format .txt file.
    Automatically detects and loads both bounding box and segmentation formats.
    
    YOLO Bbox format: class_id x_center y_center width height (5 values)
    YOLO Segmentation format: class_id x1 y1 x2 y2 ... xn yn (>5 values, even count)

    Args:
        txt_path (str): Path to the YOLO .txt file.
        image_width (int): Width of the corresponding image.
        image_height (int): Height of the corresponding image.
        class_labels (List[str]): List of class labels to map indices to names.

    Returns:
        Tuple[List[List[float]], List[str], List[List[Tuple[float, float]]], List[str]]:
            - List of boxes in [x1, y1, x2, y2] format.
            - List of corresponding box labels (names).
            - List of polygons as [(x1, y1), (x2, y2), ...].
            - List of corresponding polygon labels (names).
    """
    coordinate = float if preserve_box_precision else int
    boxes = []
    box_labels = []
    polygons = []
    polygon_labels = []
    
    if not os.path.exists(txt_path):
        return boxes, box_labels, polygons, polygon_labels

    try:
        if getattr(_ANNOTATION_READ_SCOPE, "context", None) is not None:
            rows = _parsed_yolo_rows(txt_path)
        else:
            def _stream_rows():
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as handle:
                    for line in handle:
                        yield (*_parse_yolo_line(line), bool(line.split("#", 1)[0].strip()))

            rows = _stream_rows()
        for kind, class_id, values, _has_payload in rows:
                if not kind or class_id is None:
                    continue

                try:
                    if labels_from_dataset and 0 <= class_id < len(class_labels):
                        label_name = class_labels[class_id]
                    else:
                        label_name = ""

                    if kind == "bbox":
                        x_center, y_center, w, h = values[:4]
                        x_c = x_center * image_width
                        y_c = y_center * image_height
                        w_abs = w * image_width
                        h_abs = h * image_height

                        x1 = coordinate(x_c - w_abs / 2)
                        y1 = coordinate(y_c - h_abs / 2)
                        x2 = coordinate(x_c + w_abs / 2)
                        y2 = coordinate(y_c + h_abs / 2)

                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(image_width, x2)
                        y2 = min(image_height, y2)

                        boxes.append([x1, y1, x2, y2])
                        box_labels.append(label_name)

                    elif kind == "bbox_packed":
                        for i in range(0, len(values), 4):
                            x_center, y_center, w, h = values[i : i + 4]
                            x_c = x_center * image_width
                            y_c = y_center * image_height
                            w_abs = w * image_width
                            h_abs = h * image_height

                            x1 = coordinate(x_c - w_abs / 2)
                            y1 = coordinate(y_c - h_abs / 2)
                            x2 = coordinate(x_c + w_abs / 2)
                            y2 = coordinate(y_c + h_abs / 2)

                            x1 = max(0, x1)
                            y1 = max(0, y1)
                            x2 = min(image_width, x2)
                            y2 = min(image_height, y2)

                            boxes.append([x1, y1, x2, y2])
                            box_labels.append(label_name)

                    elif kind == "seg":
                        polygon = []
                        for i in range(0, len(values), 2):
                            x_norm = values[i]
                            y_norm = values[i + 1]
                            x = float(x_norm * image_width)
                            y = float(y_norm * image_height)
                            x = max(0.0, min(float(image_width), x))
                            y = max(0.0, min(float(image_height), y))
                            polygon.append((x, y))
                        
                        if len(polygon) >= 3:
                            polygons.append(polygon)
                            polygon_labels.append(label_name)
                        
                except ValueError:
                    continue
                    
    except Exception as e:
        print(f"Error loading YOLO file {txt_path}: {e}")
        
    return boxes, box_labels, polygons, polygon_labels


_COCO_SCOPE = threading.local()


@contextmanager
def coco_annotation_cache(
    cache: Optional[dict] = None,
    *,
    index_loader: Optional[Callable[[str, Callable[[], tuple]], tuple]] = None,
) -> Iterator[None]:
    """Parse and index each COCO file once for the duration of the block.

    Operations that call ``load_coco_annotations`` per image (a full export,
    opening one image) would otherwise re-read the whole file every time.
    The cache is thread-local, keyed by path, mtime and size, and released
    when the outermost block exits.
    """
    outer = getattr(_COCO_SCOPE, "cache", None)
    previous_loader = getattr(_COCO_SCOPE, "index_loader", None)
    if index_loader is not None:
        _COCO_SCOPE.index_loader = index_loader
    if cache is not None:
        _COCO_SCOPE.cache = cache
    elif outer is None:
        _COCO_SCOPE.cache = {}
    try:
        yield
    finally:
        _COCO_SCOPE.index_loader = previous_loader
        if cache is not None or outer is None:
            _COCO_SCOPE.cache = outer


def _build_coco_index(coco_json_path: str) -> Tuple[dict, dict, dict, dict, dict]:
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    if context is None:
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
    else:
        coco_data = context.cached_annotation_parse(
            coco_json_path,
            "coco-document",
            lambda: json.loads(context.read_bytes(coco_json_path, context.dataset_root).decode("utf-8")),
        )
    image_id_to_filename = {}
    for image in coco_data.get("images", []):
        image_id_to_filename[image["id"]] = image["file_name"]
    category_id_to_name = {}
    for category in coco_data.get("categories", []):
        category_id_to_name[category["id"]] = category["name"]
    # First image id per exact name and per basename, in file order.
    id_by_name: dict = {}
    id_by_base: dict = {}
    for img_id, filename in image_id_to_filename.items():
        id_by_name.setdefault(str(filename).replace("\\", "/"), img_id)
        id_by_base.setdefault(os.path.basename(filename), img_id)
    annotations_by_image: dict = {}
    for annotation in coco_data.get("annotations", []):
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
    return image_id_to_filename, category_id_to_name, id_by_name, id_by_base, annotations_by_image


def _coco_index(coco_json_path: str) -> Tuple[dict, dict, dict, dict, dict]:
    context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
    if context is not None:
        return context.cached_annotation_parse(
            coco_json_path,
            "coco-index",
            lambda: _build_coco_index(coco_json_path),
        )
    index_loader = getattr(_COCO_SCOPE, "index_loader", None)
    if index_loader is not None:
        return index_loader(coco_json_path, lambda: _build_coco_index(coco_json_path))
    cache = getattr(_COCO_SCOPE, "cache", None)
    if cache is None:
        return _build_coco_index(coco_json_path)
    stat = os.stat(coco_json_path)
    key = (os.path.normcase(os.path.abspath(coco_json_path)), stat.st_mtime_ns, stat.st_size)
    if key not in cache:
        cache[key] = _build_coco_index(coco_json_path)
    return cache[key]


def load_coco_annotations(
    coco_json_path: str,
    image_filename: str,
    include_segmentation_bboxes: bool = False,
) -> Tuple[List[List[int]], List[str], List[List[Tuple[float, float]]], List[str]]:
    """
    Load annotations for a specific image from COCO format JSON file.
    
    Args:
        coco_json_path (str): Path to the COCO JSON file
        image_filename (str): Name of the image file to load annotations for
        
    Args:
        include_segmentation_bboxes (bool): If False (default), bbox values attached
            to segmentation annotations are ignored to avoid duplicate box loading.

    Returns:
        Tuple of (boxes, box_labels, polygons, polygon_labels)
    """
    boxes = []
    box_labels = []
    polygons = []
    polygon_labels = []
    
    try:
        (
            _image_id_to_filename,
            category_id_to_name,
            id_by_name,
            id_by_base,
            annotations_by_image,
        ) = _coco_index(coco_json_path)

        target_norm = str(image_filename).replace("\\", "/")
        target_base = os.path.basename(target_norm)
        target_image_id = id_by_name.get(target_norm)
        if target_image_id is None:
            target_image_id = id_by_base.get(target_base)

        if target_image_id is None:
            return boxes, box_labels, polygons, polygon_labels

        for annotation in annotations_by_image.get(target_image_id, []):
            category_name = category_id_to_name.get(annotation["category_id"], "unknown")
            
            seg = annotation.get("segmentation")
            has_segmentation = isinstance(seg, list) and len(seg) > 0

            if "bbox" in annotation and annotation["bbox"] and (include_segmentation_bboxes or not has_segmentation):
                x, y, w, h = annotation["bbox"]
                box = [int(x), int(y), int(x + w), int(y + h)]
                boxes.append(box)
                box_labels.append(category_name)
            
            if has_segmentation:
                for polygon_flat in seg:
                        if len(polygon_flat) >= 6:
                            polygon = []
                            for i in range(0, len(polygon_flat), 2):
                                x, y = polygon_flat[i], polygon_flat[i+1]
                                polygon.append((float(x), float(y)))
                            
                            polygons.append(polygon)
                            polygon_labels.append(category_name)
    
    except Exception as e:
        print(f"Error loading COCO annotations from {coco_json_path}: {e}")
    
    # De-duplicate exact repeats while preserving order.
    if boxes:
        unique_boxes = []
        unique_box_labels = []
        seen_boxes = set()
        for box, label in zip(boxes, box_labels):
            key = (tuple(box), label)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)
            unique_boxes.append(box)
            unique_box_labels.append(label)
        boxes, box_labels = unique_boxes, unique_box_labels

    if polygons:
        unique_polys = []
        unique_poly_labels = []
        seen_polys = set()
        for poly, label in zip(polygons, polygon_labels):
            key = (tuple(poly), label)
            if key in seen_polys:
                continue
            seen_polys.add(key)
            unique_polys.append(poly)
            unique_poly_labels.append(label)
        polygons, polygon_labels = unique_polys, unique_poly_labels

    return boxes, box_labels, polygons, polygon_labels


def load_voc_annotations(
    xml_path: str,
    mask_path: str = None,
    class_labels: Optional[List[str]] = None,
) -> Tuple[List[List[int]], List[str], List[List[Tuple[int, int]]], List[str]]:
    """
    Load annotations from a Pascal VOC format .xml file.
    
    Official Pascal VOC format:
    - Bounding boxes are stored in <bndbox> elements in XML
    - Segmentation masks are stored as PNG images (not in XML)
    
    Args:
        xml_path (str): Path to the VOC XML file
        mask_path (str, optional): Path to segmentation mask image (SegmentationClass/*.png)
        class_labels (list, optional): Dataset class list. SegmentationClass
            values are then read as ``class index + 1`` (standard VOC), falling
            back to per-image XML order for masks written that way.

    Returns:
        Tuple[List[List[int]], List[str], List[List[Tuple[int, int]]], List[str]]:
            - List of boxes in [x1, y1, x2, y2] format
            - List of corresponding box labels
            - List of polygons as [(x1, y1), (x2, y2), ...] (from mask if provided)
            - List of corresponding polygon labels
    """
    boxes = []
    box_labels = []
    polygons = []
    polygon_labels = []
    
    if not os.path.exists(xml_path):
        return boxes, box_labels, polygons, polygon_labels

    try:
        context = getattr(_ANNOTATION_READ_SCOPE, "context", None)
        if context is None:
            root = ET.parse(xml_path).getroot()
        else:
            root = context.cached_annotation_parse(
                xml_path,
                "voc",
                lambda: ET.fromstring(context.read_bytes(xml_path, context.dataset_root)),
            )
        
        object_names = []
        
        for obj in root.findall('object'):
            name_elem = obj.find('name')
            if name_elem is None:
                continue
            name = name_elem.text
            object_names.append(name)
            
            # Extract bounding box
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                xmin = int(float(bndbox.find('xmin').text))
                ymin = int(float(bndbox.find('ymin').text))
                xmax = int(float(bndbox.find('xmax').text))
                ymax = int(float(bndbox.find('ymax').text))
                
                boxes.append([xmin, ymin, xmax, ymax])
                box_labels.append(name)
        
        segmented_elem = root.find('segmented')
        has_segmentation = segmented_elem is not None and segmented_elem.text == '1'
        
        if has_segmentation and mask_path and os.path.exists(mask_path):
            from core.services.mask import polygons_from_mask

            mask_array = _load_mask_array(mask_path, context)
            
            unique_classes = np.unique(mask_array)
            # 0 = background, 255 = VOC void/ignore region
            unique_classes = unique_classes[(unique_classes > 0) & (unique_classes != 255)]

            mask_path_lc = str(mask_path).replace("\\", "/").lower()
            uses_object_ids = "segmentationobject" in mask_path_lc

            # Build a deterministic class-id map from XML object order.
            # This supports SegmentationClass decoding without needing a global label list.
            ordered_unique_labels: List[str] = []
            for obj_name in object_names:
                if obj_name not in ordered_unique_labels:
                    ordered_unique_labels.append(obj_name)
            class_id_to_label = {idx + 1: label for idx, label in enumerate(ordered_unique_labels)}
            if class_labels and not uses_object_ids:
                # Standard VOC: value = class index + 1 in the dataset list.
                # Older app masks used per-image XML order instead; keep that
                # reading when the global one names classes absent from XML.
                global_map = {
                    idx + 1: str(label) for idx, label in enumerate(class_labels)
                }
                decoded = {global_map.get(int(v)) for v in unique_classes.tolist()}
                if None not in decoded and decoded <= set(object_names):
                    class_id_to_label = global_map

            for class_idx in unique_classes.tolist():
                class_mask = (mask_array == class_idx).astype(np.uint8) * 255
                class_polygons = polygons_from_mask(class_mask)

                if uses_object_ids:
                    # SegmentationObject: id maps to object slot in XML.
                    if class_idx - 1 < len(object_names):
                        label = object_names[class_idx - 1]
                    else:
                        label = f"class_{class_idx}"
                else:
                    # SegmentationClass: id maps to per-class label order.
                    label = class_id_to_label.get(class_idx, f"class_{class_idx}")
                
                for poly in class_polygons:
                    if len(poly) >= 3:
                        polygons.append(poly)
                        polygon_labels.append(label)
            
    except Exception as e:
        print(f"Error loading VOC file {xml_path}: {e}")
        
    return boxes, box_labels, polygons, polygon_labels

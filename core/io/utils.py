from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import os
import numpy as np


class DatasetImageLayout(str, Enum):
    """Supported positions of the ``images`` directory relative to a split."""

    IMAGE_FIRST_SPLIT = "image_first_split"
    SPLIT_FIRST = "split_first"
    UNSPLIT = "unsplit"


_SPLIT_DIR_NAMES = frozenset({"train", "val", "validation", "test"})


@dataclass(frozen=True)
class DatasetPathContext:
    """Layout-aware identity for one dataset-relative image path."""

    layout: DatasetImageLayout
    split: str
    relative_below_split: str

    @property
    def relative_parent(self) -> str:
        return os.path.dirname(self.relative_below_split.replace("/", os.sep))


def dataset_path_context(relative_image_path: str) -> DatasetPathContext:
    """Classify an image path without relying on a split name appearing anywhere."""
    norm = str(relative_image_path or "").replace("\\", "/").strip("/")
    parts = [part for part in norm.split("/") if part not in {"", "."}]

    if (
        len(parts) >= 3
        and parts[0].lower() == "images"
        and parts[1].lower() in _SPLIT_DIR_NAMES
    ):
        return DatasetPathContext(
            DatasetImageLayout.IMAGE_FIRST_SPLIT,
            parts[1],
            "/".join(parts[2:]),
        )

    if (
        len(parts) >= 3
        and parts[0].lower() in _SPLIT_DIR_NAMES
        and parts[1].lower() == "images"
    ):
        return DatasetPathContext(
            DatasetImageLayout.SPLIT_FIRST,
            parts[0],
            "/".join(parts[2:]),
        )

    dataset_prefix, below_images = image_path_context(relative_image_path)
    return DatasetPathContext(
        DatasetImageLayout.UNSPLIT,
        dataset_prefix,
        below_images,
    )


def image_path_context(relative_image_path: str) -> Tuple[str, str]:
    """Return ``(dataset_prefix, path_below_images)`` for an image path.

    Both supported split layouts are normalized without discarding nested path
    components::

        train/images/region/a.jpg -> ("train", "region/a.jpg")
        images/train/region/a.jpg -> ("", "train/region/a.jpg")

    A path without an ``images`` component is treated as dataset-root relative.
    """
    norm = str(relative_image_path or "").replace("\\", "/").strip("/")
    parts = [part for part in norm.split("/") if part not in {"", "."}]
    try:
        images_index = next(
            index for index, part in enumerate(parts) if part.lower() == "images"
        )
    except StopIteration:
        return "", "/".join(parts)

    dataset_prefix = "/".join(parts[:images_index])
    below_images = "/".join(parts[images_index + 1 :])
    return dataset_prefix, below_images


def image_annotation_dir(
    dataset_root: str,
    relative_image_path: str,
    annotation_dir: str,
) -> str:
    """Resolve a split/nested sibling annotation directory for an image."""
    dataset_prefix, below_images = image_path_context(relative_image_path)
    relative_parent = os.path.dirname(below_images.replace("/", os.sep))
    return os.path.normpath(
        os.path.join(dataset_root, dataset_prefix, annotation_dir, relative_parent)
    )


def image_output_group(relative_image_path: str) -> str:
    """Return the stable relative output group for an image path."""
    dataset_prefix, below_images = image_path_context(relative_image_path)
    relative_parent = os.path.dirname(below_images.replace("/", os.sep))
    return os.path.join(dataset_prefix, relative_parent).replace("\\", "/").strip("/")


def image_mask_patterns(base_name: str) -> List[str]:
    return [
        f"{base_name}_mask.png",
        f"{base_name}_mask.jpg",
        f"{base_name}_mask.jpeg",
        f"{base_name}_mask.pgm",
        f"{base_name}_MASK.png",
        f"{base_name}_MASK.jpg",
        f"{base_name}_MASK.jpeg",
        f"{base_name}_MASK.pgm",
        f"{base_name}.mask.png",
        f"{base_name}.mask.jpg",
        f"{base_name}.mask.jpeg",
        f"{base_name}.mask.pgm",
        f"{base_name}.MASK.png",
        f"{base_name}.MASK.jpg",
        f"{base_name}.MASK.jpeg",
        f"{base_name}.MASK.pgm",
        f"{base_name}.png",
        f"{base_name}.jpg",
        f"{base_name}.jpeg",
        f"{base_name}.tiff",
        f"{base_name}.tif",
        f"{base_name}.bmp",
        f"{base_name}.pgm",
        f"{base_name}.webp",
        f"{base_name}_annotation.png",
        f"{base_name}_seg.png",
        f"{base_name}_segmentation.png",
    ]


def resolve_dataset_export_dir(
    dataset_root: str,
    relative_image_path: str,
    target_dir: str,
    use_split_dirs: bool = True,
    preferred_variants: Optional[List[str]] = None
) -> str:
    """
    Determine where to save format-specific annotation files based on the dataset structure.

    Args:
        dataset_root (str): Root path of the dataset.
        relative_image_path (str): Path of the image relative to the dataset_root.
        target_dir (str): Desired directory name (e.g., "labels" or "annotations").
        use_split_dirs (bool): If True, place exports next to the image split (e.g., train/labels).
        preferred_variants (List[str], optional): Additional directory names to prefer if they already exist.

    Returns:
        str: Full path to the directory where exports should be saved (created if missing).
    """
    candidates = list(preferred_variants) if preferred_variants else []
    if target_dir not in candidates:
        candidates.append(target_dir)

    for variant in candidates:
        candidate_path = _dataset_export_dir_for_variant(
            dataset_root,
            relative_image_path,
            variant,
            use_split_dirs=use_split_dirs,
        )
        if os.path.isdir(candidate_path):
            return candidate_path

    return _dataset_export_dir_for_variant(
        dataset_root,
        relative_image_path,
        target_dir,
        use_split_dirs=use_split_dirs,
    )


def _dataset_export_dir_for_variant(
    dataset_root: str,
    relative_image_path: str,
    target_dir: str,
    *,
    use_split_dirs: bool,
) -> str:
    """Return one canonical export directory without creating it."""
    if not use_split_dirs:
        return os.path.normpath(os.path.join(dataset_root, target_dir))

    context = dataset_path_context(relative_image_path)
    if context.layout == DatasetImageLayout.IMAGE_FIRST_SPLIT:
        return os.path.normpath(
            os.path.join(
                dataset_root,
                target_dir,
                context.split,
                context.relative_parent,
            )
        )

    output_group = image_output_group(relative_image_path)
    base_dir = os.path.join(dataset_root, output_group) if output_group else dataset_root
    return os.path.normpath(os.path.join(base_dir, target_dir))


def resolve_dataset_export_read_dirs(
    dataset_root: str,
    relative_image_path: str,
    target_dir: str = "output",
    *,
    use_split_dirs: bool = True,
) -> List[str]:
    """Return canonical-first output roots, followed by safe legacy fallbacks.

    Only the image-first split layout has a legacy application-output location:
    ``<dataset>/<split>/<nested>/output``. Other layouts retain their existing
    single read/write location.
    """
    canonical = resolve_dataset_export_dir(
        dataset_root,
        relative_image_path,
        target_dir,
        use_split_dirs=use_split_dirs,
    )
    candidates = [os.path.normpath(canonical)]
    context = dataset_path_context(relative_image_path)
    if use_split_dirs and context.layout == DatasetImageLayout.IMAGE_FIRST_SPLIT:
        legacy = os.path.normpath(
            os.path.join(
                dataset_root,
                context.split,
                context.relative_parent,
                target_dir,
            )
        )
        if legacy not in candidates:
            candidates.append(legacy)
    return candidates


def polygon_to_bbox(polygon: List[Tuple[float, float]]) -> List[float]:
    """
    Convert a polygon to its bounding box.
    
    Args:
        polygon: List of (x, y) tuples
        
    Returns:
        Bounding box as [x1, y1, x2, y2]
    """
    if not polygon:
        return [0, 0, 0, 0]
    
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    
    return [min(xs), min(ys), max(xs), max(ys)]


def polygons_to_binary_mask(
    polygons: List[List[Tuple[int, int]]],
    image_width: int,
    image_height: int,
    output_value: int = 255
) -> np.ndarray:
    """
    Create a binary mask from polygons (single class).
    
    Args:
        polygons: List of polygons, each polygon is [(x1,y1), (x2,y2), ...]
        image_width: Width of output mask
        image_height: Height of output mask
        output_value: Value for foreground pixels (default 255, use 1 for 0/1 mask)
        
    Returns:
        np.ndarray: Binary mask with shape (H, W), dtype uint8
    """
    import cv2
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    
    for polygon in polygons:
        if len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], output_value)
    
    return mask


def polygons_to_multiclass_mask(
    polygons: List[List[Tuple[int, int]]],
    polygon_labels: List[str],
    class_labels: List[str],
    image_width: int,
    image_height: int
) -> np.ndarray:
    """
    Create a multi-class segmentation mask from polygons.
    Background = 0, each class gets a unique ID starting from 1.
    
    Args:
        polygons: List of polygons
        polygon_labels: Label for each polygon
        class_labels: Master list of class names (determines class IDs)
        image_width: Width of output mask
        image_height: Height of output mask
        
    Returns:
        np.ndarray: Multi-class mask with shape (H, W), dtype uint8 or uint16
    """
    import cv2
    
    # Use uint16 if more than 255 classes
    dtype = np.uint16 if len(class_labels) > 255 else np.uint8
    mask = np.zeros((image_height, image_width), dtype=dtype)
    
    for polygon, label in zip(polygons, polygon_labels):
        if len(polygon) < 3:
            continue
        
        # Find class index (1-based, 0 is background)
        if label in class_labels:
            class_id = class_labels.index(label) + 1
        else:
            continue
        
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], class_id)
    
    return mask


def _instance_values(
    polygons: List[List[Tuple[int, int]]],
    instance_ids: Optional[List[int]],
) -> List[int]:
    """Mask value per polygon: parts sharing a positive instance id share one
    value; values are numbered 1..N in order of first appearance."""
    values: List[int] = []
    assigned: Dict[object, int] = {}
    ids = list(instance_ids or [])
    for index in range(len(polygons)):
        try:
            instance_id = int(ids[index]) if index < len(ids) else 0
        except (TypeError, ValueError):
            instance_id = 0
        key = ("instance", instance_id) if instance_id > 0 else ("polygon", index)
        if key not in assigned:
            assigned[key] = len(assigned) + 1
        values.append(assigned[key])
    return values


def polygons_to_instance_mask(
    polygons: List[List[Tuple[int, int]]],
    image_width: int,
    image_height: int,
    instance_ids: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Create an instance segmentation mask where each object gets a unique ID.
    Background = 0, instance IDs start from 1.
    
    Args:
        polygons: List of polygons (each polygon = one instance)
        image_width: Width of output mask
        image_height: Height of output mask
        instance_ids: Optional per-polygon instance ids; parts of one
            instance share a mask value
        
    Returns:
        np.ndarray: Instance mask with shape (H, W), dtype uint16
    """
    import cv2
    
    # Use uint16 to support many instances
    mask = np.zeros((image_height, image_width), dtype=np.uint16)
    
    for instance_id, polygon in zip(_instance_values(polygons, instance_ids), polygons):
        if len(polygon) < 3:
            continue
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], instance_id)
    
    return mask


def polygons_to_instance_rgb(
    polygons: List[List[Tuple[int, int]]],
    image_width: int,
    image_height: int,
    instance_ids: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Create a color instance segmentation mask (RGB) where each object gets a unique color.
    
    Args:
        polygons: List of polygons (each polygon = one instance)
        image_width: Width of output mask
        image_height: Height of output mask
        
    Returns:
        np.ndarray: RGB mask with shape (H, W, 3), dtype uint8
    """
    import cv2
    import colorsys
    
    mask = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    
    for instance_id, polygon in zip(_instance_values(polygons, instance_ids), polygons):
        if len(polygon) < 3:
            continue
        
        phi = 0.61803398875
        hue = (instance_id * phi) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.95)
        color = (int(b * 255), int(g * 255), int(r * 255))  # BGR for OpenCV
        
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], color)
    
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    return mask

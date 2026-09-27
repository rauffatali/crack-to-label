"""Deterministic, task-specific canonical geometry for Trainer segmentation.

The detection snapshot contract predates segmentation and intentionally derives
boxes from polygon inputs. This module is a separate boundary for segmentation:
polygons stay polygons, and supported binary masks are vectorized into polygons.
No function in this module emits bounding boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from core.io.data_loader import (
    find_output_annotation_files,
    find_source_annotation_files,
    load_coco_annotations,
    load_yolo_annotations,
)

from .planning import CONFIRMED_EMPTY, DERIVED_FROM_INSTANCE_MASK
from .readiness import APP_OUTPUT, normalize_rel_path


class SegmentationGeometryError(ValueError):
    """Source geometry cannot be canonicalized without changing its meaning."""


@dataclass(frozen=True)
class CanonicalSegmentationObject:
    class_name: str
    polygon_xy_pixels: tuple[tuple[float, float], ...]
    provenance: str
    source_position: int


_VECTOR_CACHE_LOCK = threading.RLock()
_VECTOR_CACHE: dict[
    tuple[str, int, int, int, int],
    tuple[tuple[tuple[float, float], ...], ...],
] = {}


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        total += float(point[0]) * float(next_point[1])
        total -= float(next_point[0]) * float(point[1])
    return abs(total) / 2.0


def _canonical_polygon(
    points: Sequence[Sequence[float]],
    *,
    width: int,
    height: int,
) -> tuple[tuple[float, float], ...]:
    cleaned: list[tuple[float, float]] = []
    for point in points:
        if len(point) < 2:
            continue
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise SegmentationGeometryError("Segmentation polygon contains a non-finite coordinate.")
        if x < 0 or y < 0 or x > width or y > height:
            raise SegmentationGeometryError("Segmentation polygon escapes the source image.")
        candidate = (round(x, 6), round(y, 6))
        if not cleaned or cleaned[-1] != candidate:
            cleaned.append(candidate)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(set(cleaned)) < 3 or polygon_area(cleaned) <= 0:
        raise SegmentationGeometryError("Segmentation polygon has zero area.")

    # Normalize winding and start vertex so equivalent contours serialize in a
    # stable order across OpenCV/platform runs.
    signed = 0.0
    for index, point in enumerate(cleaned):
        nxt = cleaned[(index + 1) % len(cleaned)]
        signed += point[0] * nxt[1] - nxt[0] * point[1]
    if signed < 0:
        cleaned.reverse()
    start = min(range(len(cleaned)), key=lambda index: (cleaned[index][0], cleaned[index][1]))
    rotated = cleaned[start:] + cleaned[:start]
    return tuple(rotated)


def _binary_foreground(mask_path: Path, *, expected_width: int, expected_height: int) -> np.ndarray:
    try:
        with Image.open(mask_path) as image:
            array = np.asarray(image)
    except Exception as exc:
        raise SegmentationGeometryError("Binary mask could not be read.") from exc
    if array.shape[0] != expected_height or array.shape[1] != expected_width:
        raise SegmentationGeometryError("Binary mask dimensions do not match the source image.")

    if array.ndim == 2:
        # np.unique sorts every pixel and was the dominant Python/NumPy cost on
        # ordinary 8-bit binary masks. A 256-bin histogram preserves the exact
        # strict-binary policy in linear time and with bounded memory.
        if array.dtype == np.uint8:
            histogram = np.bincount(array.reshape(-1), minlength=256)
            colors = np.flatnonzero(histogram)
        else:
            colors = np.unique(array.reshape(-1))
        if len(colors) > 2:
            raise SegmentationGeometryError("Mask is not binary; multi-value masks are not silently thresholded.")
        if len(colors) == 1:
            value = int(colors[0])
            return (
                np.zeros((expected_height, expected_width), dtype=np.uint8)
                if value == 0
                else np.ones((expected_height, expected_width), dtype=np.uint8)
            )
        if not np.any(colors == 0):
            raise SegmentationGeometryError("Binary mask background is ambiguous because no zero-valued background exists.")
        foreground = colors[colors != 0][0]
        return (array == foreground).astype(np.uint8)

    if array.ndim == 3:
        if array.shape[2] == 4:
            array = array[:, :, :3]
        if array.shape[2] != 3:
            raise SegmentationGeometryError("Unsupported binary-mask channel layout.")
        # Packing RGB into one integer makes uniqueness substantially cheaper than
        # np.unique(..., axis=0) while preserving exact color identity.
        if array.dtype == np.uint8:
            packed = (
                (array[:, :, 0].astype(np.uint32) << 16)
                | (array[:, :, 1].astype(np.uint32) << 8)
                | array[:, :, 2].astype(np.uint32)
            )
            packed_colors = np.unique(packed.reshape(-1))
            if len(packed_colors) > 2:
                raise SegmentationGeometryError("Mask is not binary; multi-color masks are not silently thresholded.")
            if len(packed_colors) == 1:
                value = int(packed_colors[0])
                return (
                    np.zeros((expected_height, expected_width), dtype=np.uint8)
                    if value == 0
                    else np.ones((expected_height, expected_width), dtype=np.uint8)
                )
            if not np.any(packed_colors == 0):
                raise SegmentationGeometryError("Binary mask background is ambiguous because no black background exists.")
            foreground = packed_colors[packed_colors != 0][0]
            return (packed == foreground).astype(np.uint8)

        flattened = array.reshape(-1, 3)
        colors = np.unique(flattened, axis=0)
        if len(colors) > 2:
            raise SegmentationGeometryError("Mask is not binary; multi-color masks are not silently thresholded.")
        if len(colors) == 1:
            color = colors[0]
            return (
                np.zeros((expected_height, expected_width), dtype=np.uint8)
                if np.all(color == 0)
                else np.ones((expected_height, expected_width), dtype=np.uint8)
            )
        zero_rows = [index for index, color in enumerate(colors) if np.all(color == 0)]
        if not zero_rows:
            raise SegmentationGeometryError("Binary mask background is ambiguous because no black background exists.")
        foreground = next(color for color in colors if not np.all(color == 0))
        return np.all(array == foreground, axis=2).astype(np.uint8)

    raise SegmentationGeometryError("Unsupported binary-mask dimensionality.")


def vectorize_binary_mask(
    mask_path: Path,
    *,
    width: int,
    height: int,
) -> tuple[tuple[tuple[float, float], ...], ...]:
    path = Path(mask_path).resolve()
    try:
        stat = path.stat()
    except OSError as exc:
        raise SegmentationGeometryError("Binary mask could not be inspected.") from exc
    cache_key = (
        str(path),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(width),
        int(height),
    )
    with _VECTOR_CACHE_LOCK:
        cached = _VECTOR_CACHE.get(cache_key)
    if cached is not None:
        return cached

    foreground = _binary_foreground(
        path,
        expected_width=width,
        expected_height=height,
    )
    if not foreground.any():
        polygons: tuple[tuple[tuple[float, float], ...], ...] = ()
    else:
        contours, _hierarchy = cv2.findContours(
            foreground,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        built: list[tuple[tuple[float, float], ...]] = []
        for contour in contours:
            points = contour.reshape(-1, 2).tolist()
            if len(points) < 3:
                continue
            try:
                polygon = _canonical_polygon(points, width=width, height=height)
            except SegmentationGeometryError:
                continue
            built.append(polygon)
        built.sort(
            key=lambda polygon: (
                polygon[0],
                -round(polygon_area(polygon), 6),
                polygon,
            )
        )
        polygons = tuple(built)

    with _VECTOR_CACHE_LOCK:
        # Bound stale entries for this same mask path while retaining unchanged
        # geometry across Trainer planning/snapshot calls in the backend session.
        for existing in tuple(_VECTOR_CACHE):
            if existing[0] == cache_key[0] and existing != cache_key:
                _VECTOR_CACHE.pop(existing, None)
        _VECTOR_CACHE[cache_key] = polygons
    return polygons


def _annotation_files(
    dataset_root: Path,
    rel_path: str,
    annotation_source: str,
) -> dict[str, tuple[str, str]]:
    if annotation_source == APP_OUTPUT:
        return find_output_annotation_files(rel_path, str(dataset_root))
    return find_source_annotation_files(rel_path, str(dataset_root))


def load_segmentation_objects(
    *,
    dataset_root: Path,
    rel_path: str,
    annotation_source: str,
    provenance: str,
    class_labels: Sequence[str],
    width: int,
    height: int,
) -> tuple[list[CanonicalSegmentationObject], str | None, Path | None]:
    """Load segmentation geometry without reducing it to detection boxes."""
    if provenance == CONFIRMED_EMPTY:
        return [], None, None
    files = _annotation_files(dataset_root, rel_path, annotation_source)
    annotation_kind: str | None = None
    annotation_path: Path | None = None
    for key in ("YOLO_SEG", "COCO_SEG", "IMAGE_MASK", "VOC_SEG"):
        value = files.get(key)
        if value:
            annotation_kind = key
            annotation_path = Path(value[0])
            break
    if annotation_kind is None or annotation_path is None or not annotation_path.is_file():
        raise SegmentationGeometryError("A selected segmentation source annotation is missing.")
    root = Path(dataset_root).resolve()
    try:
        annotation_path.resolve().relative_to(root)
    except ValueError as exc:
        raise SegmentationGeometryError("A segmentation source annotation escapes the dataset root.") from exc

    objects: list[CanonicalSegmentationObject] = []
    if annotation_kind == "YOLO_SEG":
        _boxes, _box_labels, polygons, labels = load_yolo_annotations(
            str(annotation_path), width, height, list(class_labels), True
        )
        for position, (polygon, label) in enumerate(zip(polygons, labels)):
            objects.append(
                CanonicalSegmentationObject(
                    class_name=str(label).strip(),
                    polygon_xy_pixels=_canonical_polygon(polygon, width=width, height=height),
                    provenance=provenance,
                    source_position=position,
                )
            )
    elif annotation_kind == "COCO_SEG":
        _boxes, _box_labels, polygons, labels = load_coco_annotations(
            str(annotation_path), normalize_rel_path(rel_path), include_segmentation_bboxes=False
        )
        for position, (polygon, label) in enumerate(zip(polygons, labels)):
            objects.append(
                CanonicalSegmentationObject(
                    class_name=str(label).strip(),
                    polygon_xy_pixels=_canonical_polygon(polygon, width=width, height=height),
                    provenance=provenance,
                    source_position=position,
                )
            )
    else:
        resolved_classes = [
            str(label or "").strip()
            for label in class_labels
            if str(label or "").strip()
        ]
        if len(resolved_classes) != 1:
            raise SegmentationGeometryError("Binary masks require exactly one resolved foreground class.")
        polygons = vectorize_binary_mask(annotation_path, width=width, height=height)
        for position, polygon in enumerate(polygons):
            objects.append(
                CanonicalSegmentationObject(
                    class_name=resolved_classes[0],
                    polygon_xy_pixels=polygon,
                    provenance=DERIVED_FROM_INSTANCE_MASK,
                    source_position=position,
                )
            )

    objects.sort(
        key=lambda item: (
            item.class_name.casefold(),
            item.polygon_xy_pixels[0] if item.polygon_xy_pixels else (0.0, 0.0),
            -round(polygon_area(item.polygon_xy_pixels), 6),
            item.polygon_xy_pixels,
        )
    )
    return objects, annotation_kind, annotation_path

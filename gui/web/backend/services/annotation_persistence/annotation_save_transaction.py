"""Filesystem transaction used by the web annotation save endpoint."""

from __future__ import annotations

import filecmp
import json
import math
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Set, Tuple

from core.io.utils import resolve_dataset_export_dir
from core.trainer.readiness import content_record_key


class AnnotationValidationError(ValueError):
    """The annotation payload cannot be serialized safely."""


class AnnotationPersistenceError(RuntimeError):
    """The staged export could not be committed durably."""


def validate_annotation_geometry(annotation: object) -> None:
    """Validate only geometry properties required by the serializers."""
    for index, box in enumerate(list(getattr(annotation, "boxes", []) or [])):
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise AnnotationValidationError(f"Box {index + 1} must contain four coordinates.")
        try:
            values = [float(value) for value in box]
        except (TypeError, ValueError, OverflowError) as exc:
            raise AnnotationValidationError(f"Box {index + 1} contains a non-numeric coordinate.") from exc
        if not all(math.isfinite(value) for value in values):
            raise AnnotationValidationError(f"Box {index + 1} contains a non-finite coordinate.")
        normalized = [min(values[0], values[2]), min(values[1], values[3]), max(values[0], values[2]), max(values[1], values[3])]
        if normalized[2] <= normalized[0] or normalized[3] <= normalized[1]:
            raise AnnotationValidationError(f"Box {index + 1} has invalid bounds.")
        try:
            box[:] = normalized
        except (TypeError, AttributeError):
            # Immutable tuples are still valid after validation; exporters
            # already normalize their coordinate handling.
            pass

    for index, polygon in enumerate(list(getattr(annotation, "polygons", []) or [])):
        if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
            raise AnnotationValidationError(f"Polygon {index + 1} must contain at least three points.")
        points: List[Tuple[float, float]] = []
        for point in polygon:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise AnnotationValidationError(f"Polygon {index + 1} contains an invalid point.")
            try:
                pair = (float(point[0]), float(point[1]))
            except (TypeError, ValueError, OverflowError) as exc:
                raise AnnotationValidationError(
                    f"Polygon {index + 1} contains a non-numeric coordinate."
                ) from exc
            if not all(math.isfinite(value) for value in pair):
                raise AnnotationValidationError(f"Polygon {index + 1} contains a non-finite coordinate.")
            points.append(pair)
        if len(set(points)) < 3:
            raise AnnotationValidationError(f"Polygon {index + 1} has fewer than three distinct points.")
        twice_area = sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
        if math.isclose(twice_area, 0.0, abs_tol=1e-12):
            raise AnnotationValidationError(f"Polygon {index + 1} has zero area.")


def _output_base(dataset_root: Path, rel_path: str) -> Path:
    return Path(
        resolve_dataset_export_dir(
            str(dataset_root), rel_path, "output", use_split_dirs=True
        )
    )


_PER_IMAGE_DIRS = {
    "bbox/yolo",
    "mask/yolo",
    "bbox/voc",
    "mask/binary_mask",
    "mask/multiclass_mask",
    "mask/instance_mask",
    "mask/instance_rgb_mask",
    "mask/voc/SegmentationClass",
    "mask/voc/SegmentationObject",
    "severity/yolo/bbox",
    "severity/yolo/seg",
    "severity/voc/bbox/voc",
    "severity/voc/mask/voc/SegmentationClass",
    "severity/voc/mask/voc/SegmentationObject",
    "severity/mask/multiclass_mask",
}

_SHARED_FILES = {
    "METADATA.json",
    "bbox/coco/_annotations.coco.json",
    "instance/coco/_annotations.coco.json",
    "severity/coco/bbox/_annotations.coco.json",
    "severity/coco/instance/_annotations.coco.json",
}


def _is_managed_file(relative: Path, stem: str, rel_path: str) -> bool:
    rel = relative.as_posix()
    parent = relative.parent.as_posix()
    if (
        parent == "trainer/content"
        and relative.name == f"{content_record_key(rel_path)}.json"
    ):
        return True
    if rel in _SHARED_FILES:
        return True
    if relative.name == "classes.txt" and parent in _PER_IMAGE_DIRS:
        return True
    return parent in _PER_IMAGE_DIRS and relative.stem == stem


def managed_output_files(dataset_root: Path, rel_path: str) -> Dict[str, Path]:
    """Return application-generated targets relevant to one image save."""
    output = _output_base(dataset_root, rel_path)
    stem = Path(rel_path).stem
    result: Dict[str, Path] = {}
    if not output.is_dir():
        return result
    for path in output.rglob("*"):
        if path.is_file():
            relative = path.relative_to(output)
            if _is_managed_file(relative, stem, rel_path):
                result[relative.as_posix()] = path
    return result


def _validate_staged(paths: Iterable[Path]) -> None:
    from PIL import Image

    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise AnnotationPersistenceError("A staged JSON artifact has an invalid root value.")
        elif suffix == ".xml":
            ET.parse(path)
        elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
            with Image.open(path) as image:
                image.verify()
        else:
            path.read_text(encoding="utf-8")


def _same_file(left: Path, right: Path) -> bool:
    return left.exists() and right.exists() and filecmp.cmp(left, right, shallow=False)


def _flush_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def run_annotation_save_transaction(
    *,
    dataset_root: Path,
    rel_path: str,
    stage_export: Callable[[Path], object],
    prepare_stage: Callable[[Path], None],
) -> object:
    """Stage, validate, atomically promote, and roll back managed artifacts."""
    dataset_root = dataset_root.resolve()
    transaction_root = Path(tempfile.mkdtemp(prefix=".ctl-save-", dir=str(dataset_root)))
    staged_root = transaction_root / "dataset"
    backup_root = transaction_root / "backup"
    live_output = _output_base(dataset_root, rel_path)
    staged_output = _output_base(staged_root, rel_path)
    backups: Dict[str, Path] = {}
    promoted: Set[str] = set()
    try:
        live_before = managed_output_files(dataset_root, rel_path)
        for relative, source in live_before.items():
            destination = staged_output / Path(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

        source_image = dataset_root / rel_path
        staged_image = staged_root / rel_path
        staged_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, staged_image)

        prepare_stage(staged_root)
        result = stage_export(staged_root)
        staged_after = managed_output_files(staged_root, rel_path)
        _validate_staged(staged_after.values())
        for staged in staged_after.values():
            _flush_file(staged)

        affected: Set[str] = set(live_before) | set(staged_after)
        affected = {
            relative
            for relative in affected
            if relative not in live_before
            or relative not in staged_after
            or not _same_file(live_before[relative], staged_after[relative])
        }

        for relative in sorted(affected):
            live = live_output / Path(relative)
            if live.exists():
                backup = backup_root / Path(relative)
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(live, backup)
                backups[relative] = backup

        for relative in sorted(affected):
            staged = staged_after.get(relative)
            if staged is None:
                continue
            live = live_output / Path(relative)
            live.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, live)
            promoted.add(relative)
            _flush_file(live)
        return result
    except AnnotationPersistenceError:
        raise
    except Exception as exc:
        rollback_errors: List[Exception] = []
        for relative in sorted(promoted, reverse=True):
            live = live_output / Path(relative)
            try:
                if live.exists():
                    live.unlink()
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        for relative, backup in sorted(backups.items(), reverse=True):
            live = live_output / Path(relative)
            try:
                live.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, live)
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        message = "Annotation outputs could not be committed. Existing outputs were restored."
        if rollback_errors:
            message = "Annotation output commit failed and rollback was incomplete."
        raise AnnotationPersistenceError(message) from exc
    finally:
        shutil.rmtree(transaction_root, ignore_errors=True)

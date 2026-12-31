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
from fastapi import HTTPException
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from core.io.utils import resolve_dataset_export_dir


class AnnotationValidationError(ValueError):
    """The annotation payload cannot be serialized safely."""


class AnnotationPersistenceError(RuntimeError):
    """The staged export could not be committed durably."""


class FeedbackPublicationError(AnnotationPersistenceError):
    """Feedback publication failed and the prior outputs remain intact."""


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

_DIRECT_PER_IMAGE_ANNOTATIONS = {
    "bbox/yolo": ".txt",
    "mask/yolo": ".txt",
    "bbox/voc": ".xml",
    "severity/yolo/bbox": ".txt",
    "severity/yolo/seg": ".txt",
    "severity/voc/bbox/voc": ".xml",
}

_PER_IMAGE_MASK_DIRS = {
    "mask/binary_mask",
    "mask/multiclass_mask",
    "mask/instance_mask",
    "mask/instance_rgb_mask",
    "mask/voc/SegmentationClass",
    "mask/voc/SegmentationObject",
    "severity/mask/multiclass_mask",
    "severity/voc/mask/voc/SegmentationClass",
    "severity/voc/mask/voc/SegmentationObject",
}

_SHARED_FILES = {
    "METADATA.json",
    "bbox/coco/_annotations.coco.json",
    "instance/coco/_annotations.coco.json",
    "severity/coco/bbox/_annotations.coco.json",
    "severity/coco/instance/_annotations.coco.json",
}


def _is_managed_file(relative: Path, stem: str) -> bool:
    rel = relative.as_posix()
    parent = relative.parent.as_posix()
    if rel in _SHARED_FILES:
        return True
    if relative.name == "classes.txt" and parent in _PER_IMAGE_DIRS:
        return True
    return parent in _PER_IMAGE_DIRS and relative.stem == stem


def _is_per_image_annotation_file(relative: Path, stem: str) -> bool:
    """Whether save preparation removes this managed file for the target image."""
    if relative.as_posix() in _SHARED_FILES or relative.name == "classes.txt":
        return False
    parent = relative.parent.as_posix()
    direct_suffix = _DIRECT_PER_IMAGE_ANNOTATIONS.get(parent)
    if direct_suffix is not None:
        return relative.name == f"{stem}{direct_suffix}"
    return parent in _PER_IMAGE_MASK_DIRS and relative.name.startswith(f"{stem}.")


# Every directory that can directly contain a file accepted by _is_managed_file.
_MANAGED_DIRS = sorted(
    {Path(name).parent.as_posix() for name in _SHARED_FILES} | _PER_IMAGE_DIRS
)
_MANAGED_NAMES = {Path(name).name for name in _SHARED_FILES} | {"classes.txt"}


def managed_output_files(dataset_root: Path, rel_path: str, *, include_feedback: bool = True) -> Dict[str, Path]:
    """Return application-generated targets relevant to one image save."""
    output = _output_base(dataset_root, rel_path)
    stem = Path(rel_path).stem
    result: Dict[str, Path] = {}
    if not output.is_dir():
        return result
    # Managed files only live directly inside _MANAGED_DIRS, so listing those
    # avoids stat-ing every per-image artifact across the whole output tree.
    for directory in _MANAGED_DIRS:
        try:
            entries = list(os.scandir(output / directory))
        except OSError:
            continue
        for entry in entries:
            # Cheap prefilter: per-image files must start with the stem.
            if not entry.name.startswith(stem) and entry.name not in _MANAGED_NAMES:
                continue
            relative = Path(directory, entry.name)
            if _is_managed_file(relative, stem) and entry.is_file():
                result[relative.as_posix()] = Path(entry.path)

    from core.trainer.output_identity import _assert_safe_path, normalize_rel_path
    from core.trainer.readiness import content_record_key
    from core.trainer.annotation_feedback import journal_relative_path

    normalized = normalize_rel_path(rel_path)
    trainer_paths = [
        Path("trainer/approvals.json"),
        Path("trainer/content") / f"{content_record_key(normalized)}.json",
    ]
    if include_feedback:
        trainer_paths.append(journal_relative_path(normalized))
    for relative in trainer_paths:
        path = output / relative
        _assert_safe_path(dataset_root, path)
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise AnnotationPersistenceError("Trainer lifecycle metadata cannot be inspected.") from exc
        if not path.is_file() or (relative == journal_relative_path(normalized) and path.stat().st_nlink != 1):
            raise AnnotationPersistenceError("Trainer lifecycle metadata is not a regular file.")
        result[relative.as_posix()] = path
    return result


def _validate_staged(
    paths: Iterable[Tuple[str, Path]],
    *,
    skip_json_validation_names: Set[str],
) -> None:
    from PIL import Image

    for relative, path in paths:
        suffix = path.suffix.lower()
        if suffix == ".json":
            if relative in skip_json_validation_names:
                continue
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
    try:
        left_stat = left.stat()
        right_stat = right.stat()
    except OSError:
        return False
    if left_stat.st_size != right_stat.st_size:
        return False
    if getattr(left_stat, "st_mtime_ns", None) != getattr(
        right_stat, "st_mtime_ns", None
    ):
        return False
    return filecmp.cmp(left, right, shallow=False)


def _flush_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def run_annotation_save_transaction(
    *,
    dataset_root: Path,
    rel_path: str,
    stage_export: Callable[[Path], object],
    prepare_stage: Callable[[Path], None],
    skip_copy_files: Optional[Set[str]] = None,
    skip_json_validation_names: Optional[Set[str]] = None,
    skip_copy_per_image_annotations: bool = False,
    preserve_feedback_journal: bool = False,
) -> object:
    """Stage, validate, atomically promote, and roll back managed artifacts."""
    from core.trainer.annotation_feedback import journal_relative_path

    journal_name = journal_relative_path(rel_path).as_posix()
    dataset_root = dataset_root.resolve()
    transaction_root = Path(tempfile.mkdtemp(prefix=".ctl-save-", dir=str(dataset_root)))
    staged_root = transaction_root / "dataset"
    backup_root = transaction_root / "backup"
    live_output = _output_base(dataset_root, rel_path)
    staged_output = _output_base(staged_root, rel_path)
    backups: Dict[str, Path] = {}
    promoted: Set[str] = set()
    skip_copy_names = set(skip_copy_files or ())
    skip_validation_names = set(skip_json_validation_names or ())
    target_stem = Path(rel_path).stem
    publishing_feedback = False
    try:
        live_before = managed_output_files(dataset_root, rel_path, include_feedback=not preserve_feedback_journal)
        for relative, source in live_before.items():
            if relative in skip_copy_names or (
                skip_copy_per_image_annotations
                and _is_per_image_annotation_file(Path(relative), target_stem)
            ):
                continue
            destination = staged_output / Path(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

        source_image = dataset_root / rel_path
        staged_image = staged_root / rel_path
        staged_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, staged_image)

        prepare_stage(staged_root)
        result = stage_export(staged_root)
        staged_after = managed_output_files(staged_root, rel_path, include_feedback=not preserve_feedback_journal)
        missing_regenerated_files = skip_copy_names.difference(staged_after)
        if missing_regenerated_files:
            missing_names = ", ".join(sorted(missing_regenerated_files))
            raise AnnotationPersistenceError(
                f"A skipped staged artifact was not regenerated: {missing_names}"
            )
        _validate_staged(
            staged_after.items(),
            skip_json_validation_names=skip_validation_names,
        )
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
            publishing_feedback = relative == journal_name
            live = live_output / Path(relative)
            if live.exists():
                backup = backup_root / Path(relative)
                backup.parent.mkdir(parents=True, exist_ok=True)
                if relative == journal_name:
                    # Keep the prior observations readable until the final replacement.
                    shutil.copy2(live, backup)
                else:
                    os.replace(live, backup)
                backups[relative] = backup

        for relative in sorted(affected, key=lambda name: (name == journal_name, name)):
            publishing_feedback = relative == journal_name
            staged = staged_after.get(relative)
            if staged is None:
                continue
            live = live_output / Path(relative)
            live.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, live)
            promoted.add(relative)
            _flush_file(live)
        return result
    except Exception as exc:
        if isinstance(exc, (AnnotationPersistenceError, HTTPException)) and not promoted and not backups:
            raise
        rollback_errors: List[Exception] = []
        for relative in sorted(promoted, reverse=True):
            live = live_output / Path(relative)
            try:
                if live.exists():
                    live.unlink()
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        for relative, backup in sorted(backups.items(), reverse=True):
            if relative == journal_name and relative not in promoted:
                continue
            live = live_output / Path(relative)
            try:
                live.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, live)
            except Exception as rollback_exc:
                rollback_errors.append(rollback_exc)
        message = "Annotation outputs could not be committed. Existing outputs were restored."
        if rollback_errors:
            message = "Annotation output commit failed and rollback was incomplete."
        elif publishing_feedback:
            raise FeedbackPublicationError(message) from exc
        raise AnnotationPersistenceError(message) from exc
    finally:
        shutil.rmtree(transaction_root, ignore_errors=True)

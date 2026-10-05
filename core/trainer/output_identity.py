"""Compute identity from the app's freshly parsed, persisted output."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

from core.io.data_loader import (
    _load_mask_array,
    _cached_coco_image_annotation_presence,
    _cached_yolo_annotation_counts,
    _coco_image_annotation_presence,
    _coco_index,
    _find_output_annotation_files_in_root,
    find_mask_file,
)
from core.io.annotation_metadata import default_source_dataset_id
from core.io.utils import resolve_dataset_export_read_dirs


RAW_IDENTITY_SCHEMA_VERSION = 1
_COCO_DIRS = ("bbox/coco", "instance/coco")
_COCO_FILENAMES = (
    "_annotations.coco.json",
    "annotations.json",
    "instances.json",
    "coco.json",
)
_MASK_DIRS = (
    "mask/binary_mask",
    "mask/multiclass_mask",
    "mask/instance_mask",
    "mask/instance_rgb_mask",
    "mask/voc/SegmentationClass",
    "mask/voc/SegmentationObject",
)
_ANNOTATION_FIELDS = (
    "boxes",
    "labels",
    "box_instance_ids",
    "box_severity",
    "box_visibility",
    "box_confidence",
    "box_repair_condition",
    "box_crack_type",
    "box_needs_review",
    "box_candidate_classes",
    "box_review_status",
    "box_provenance",
    "polygons",
    "polygon_labels",
    "polygon_instance_ids",
    "polygon_severity",
    "polygon_visibility",
    "polygon_confidence",
    "polygon_repair_condition",
    "polygon_crack_type",
    "polygon_needs_review",
    "polygon_candidate_classes",
    "polygon_review_status",
    "polygon_provenance",
)


class RawOutputValidationError(ValueError):
    """Persisted app output cannot be safely used as reviewed content."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RawAppOutputIdentity:
    raw_identity_digest: str
    annotation_digest: str
    class_map_digest: str
    annotation_count: int
    normalized_rel_path: str
    source_layout: str
    has_unresolved_review: bool
    invalid_labels: tuple[str, ...]


@dataclass(frozen=True)
class CapturedAppOutput:
    """Identity and immutable serialization evidence from the same parse."""

    identity: RawAppOutputIdentity
    image_sha256: str
    encoded_format: str
    raw_size: tuple[int, int]
    size: tuple[int, int]
    exif_orientation: int
    semantics_json: bytes
    raw_identity_schema_version: int = RAW_IDENTITY_SCHEMA_VERSION

    @property
    def semantics(self) -> dict[str, Any]:
        return json.loads(self.semantics_json)


def raw_identity_digest(*, normalized_rel_path: str, image_sha256: str,
                        annotation_digest: str, class_map_digest: str,
                        source_layout: str, schema_version: int = RAW_IDENTITY_SCHEMA_VERSION) -> str:
    """Shared composition for live identity and sealed evidence verification."""
    return _digest_json({
        "schema_version": schema_version,
        "normalized_rel_path": normalized_rel_path,
        "image_sha256": image_sha256,
        "annotation_digest": annotation_digest,
        "class_map_digest": class_map_digest,
        "source_layout": source_layout,
    })


def annotation_semantic_digest(semantics: Mapping[str, Any]) -> str:
    return _digest_json(semantics)


def normalize_rel_path(rel_path: str) -> str:
    value = str(rel_path or "").replace("\\", "/")
    if not value or "\x00" in value or value.startswith("/"):
        raise RawOutputValidationError("unsafe_path", "Image identity path is invalid.")
    parts = value.split("/")
    if any(part in {"..", ""} for part in parts):
        raise RawOutputValidationError("unsafe_path", "Image identity path is invalid.")
    if any(":" in part for part in parts):
        raise RawOutputValidationError("unsafe_path", "Image identity path is invalid.")
    normalized = PurePosixPath(*parts).as_posix()
    if normalized in {"", "."}:
        raise RawOutputValidationError("unsafe_path", "Image identity path is invalid.")
    return normalized


def _digest_json(value: Any) -> str:
    try:
        encoded = json.dumps(
            _json_value(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise RawOutputValidationError(
            "invalid_annotations", "Parsed annotations contain invalid values."
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if hasattr(value, "model_dump"):
        return _json_value(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value")
        return 0.0 if value == 0 else float(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _json_value(value.item())
    raise TypeError(f"unsupported annotation value: {type(value).__name__}")


def class_map_digest(class_labels: Sequence[str]) -> str:
    labels = [str(value or "").strip() for value in class_labels]
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        raise RawOutputValidationError("invalid_class_map", "The ordered class map is invalid.")
    return _digest_json({"labels": labels})


def _float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite coordinate")
    return 0.0 if result == 0 else result


def _canonical_ring(points: Sequence[Sequence[Any]]) -> list[list[float]]:
    ring = [[_float(point[0]), _float(point[1])] for point in points]
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    if len(ring) < 3:
        raise ValueError("polygon has fewer than three vertices")
    variants: list[tuple[tuple[float, float], ...]] = []
    for ordered in (ring, list(reversed(ring))):
        variants.extend(tuple(tuple(point) for point in ordered[index:] + ordered[:index]) for index in range(len(ordered)))
    chosen = min(variants)
    if len(set(chosen)) < 3:
        raise ValueError("polygon has fewer than three distinct vertices")
    return [[point[0], point[1]] for point in chosen]


def _annotation_semantics(
    annotation: object,
    *,
    stable_box_instance_ids: bool,
    stable_polygon_instance_ids: bool,
) -> dict[str, Any]:
    annotation.ensure_label_lengths()
    boxes: list[dict[str, Any]] = []
    for index, box in enumerate(list(getattr(annotation, "boxes", []) or [])):
        if len(box) != 4:
            raise ValueError("box does not have four coordinates")
        boxes.append(
            {
                "geometry": [_float(value) for value in box],
                "label": str(annotation.labels[index] or "").strip(),
                "instance_id": int(annotation.box_instance_ids[index]) if stable_box_instance_ids else 0,
                "severity": str(annotation.box_severity[index] or "unknown").strip().lower() or "unknown",
                "visibility": str(annotation.box_visibility[index] or "unknown").strip().lower() or "unknown",
                "confidence": str(annotation.box_confidence[index] or "unknown").strip().lower() or "unknown",
                "repair_condition": str(annotation.box_repair_condition[index] or "unknown").strip().lower() or "unknown",
                "crack_type": str(annotation.box_crack_type[index] or "unknown").strip().lower() or "unknown",
                "needs_review": bool(annotation.box_needs_review[index]),
                "candidate_classes": [str(item).strip() for item in annotation.box_candidate_classes[index]],
                "review_status": str(annotation.box_review_status[index]).strip().lower(),
                "provenance": _json_value(annotation.box_provenance[index]),
            }
        )

    polygons: list[dict[str, Any]] = []
    for index, polygon in enumerate(list(getattr(annotation, "polygons", []) or [])):
        polygons.append(
            {
                "geometry": _canonical_ring(polygon),
                "label": str(annotation.polygon_labels[index] or "").strip(),
                "instance_id": int(annotation.polygon_instance_ids[index]) if stable_polygon_instance_ids else 0,
                "severity": str(annotation.polygon_severity[index] or "unknown").strip().lower() or "unknown",
                "visibility": str(annotation.polygon_visibility[index] or "unknown").strip().lower() or "unknown",
                "confidence": str(annotation.polygon_confidence[index] or "unknown").strip().lower() or "unknown",
                "repair_condition": str(annotation.polygon_repair_condition[index] or "unknown").strip().lower() or "unknown",
                "crack_type": str(annotation.polygon_crack_type[index] or "unknown").strip().lower() or "unknown",
                "needs_review": bool(annotation.polygon_needs_review[index]),
                "candidate_classes": [str(item).strip() for item in annotation.polygon_candidate_classes[index]],
                "review_status": str(annotation.polygon_review_status[index]).strip().lower(),
                "provenance": _json_value(annotation.polygon_provenance[index]),
            }
        )

    key = lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    boxes.sort(key=key)
    polygons.sort(key=key)
    return {"boxes": boxes, "polygons": polygons}


def _coco_instance_groups(
    coco_path: str,
    rel_path: str,
    annotation: object,
) -> list[dict[str, Any]] | None:
    """Return stable COCO object groups when they match the loaded polygons."""
    try:
        (
            _image_id_to_filename,
            category_id_to_name,
            id_by_name,
            id_by_base,
            annotations_by_image,
        ) = _coco_index(coco_path)
        target_norm = rel_path.replace("\\", "/")
        target_image_id = id_by_name.get(target_norm)
        if target_image_id is None:
            target_image_id = id_by_base.get(os.path.basename(target_norm))
        if target_image_id is None:
            return None

        groups: list[dict[str, Any]] = []
        source_rings: list[list[list[float]]] = []
        for record in annotations_by_image.get(target_image_id, []):
            segmentation = record.get("segmentation")
            if not isinstance(segmentation, list) or not segmentation:
                continue
            label = str(category_id_to_name.get(record.get("category_id"), "unknown")).strip()
            rings = []
            for flat_ring in segmentation:
                if len(flat_ring) < 6:
                    continue
                points = [
                    (float(flat_ring[index]), float(flat_ring[index + 1]))
                    for index in range(0, len(flat_ring), 2)
                ]
                ring = _canonical_ring(points)
                rings.append(ring)
                source_rings.append(ring)
            if rings:
                rings.sort(key=lambda item: json.dumps(item, separators=(",", ":")))
                groups.append({"label": label, "rings": rings})

        if not groups:
            return None

        loaded_rings = [
            _canonical_ring(polygon)
            for polygon in list(getattr(annotation, "polygons", []) or [])
        ]
        ring_key = lambda ring: json.dumps(ring, separators=(",", ":"))
        if sorted(map(ring_key, source_rings)) != sorted(map(ring_key, loaded_rings)):
            raise RawOutputValidationError(
                "invalid_annotations",
                "COCO instance grouping cannot be safely reconstructed.",
            )

        group_key = lambda item: json.dumps(
            item, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        groups.sort(key=group_key)
        return groups
    except RawOutputValidationError:
        raise
    except Exception as exc:
        raise RawOutputValidationError(
            "malformed_annotations",
            "COCO instance grouping cannot be safely reconstructed.",
        ) from exc


def _is_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RawOutputValidationError("unsafe_path", "An app-output path cannot be inspected.") from exc
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & reparse_flag)


def _is_reparse_info(info: os.stat_result) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & reparse_flag)


def _assert_safe_path(dataset_root: Path, path: Path) -> os.stat_result | None:
    root = Path(os.path.abspath(dataset_root))
    target = Path(os.path.abspath(path))
    try:
        if os.path.commonpath((os.path.normcase(str(root)), os.path.normcase(str(target)))) != os.path.normcase(str(root)):
            raise RawOutputValidationError("unsafe_path", "An app-output path leaves the dataset root.")
    except ValueError as exc:
        raise RawOutputValidationError("unsafe_path", "An app-output path leaves the dataset root.") from exc
    try:
        root_info = root.lstat()
    except OSError as exc:
        raise RawOutputValidationError("unsafe_path", "The dataset root is not a safe directory.") from exc
    if not stat.S_ISDIR(root_info.st_mode) or _is_reparse_info(root_info):
        raise RawOutputValidationError("unsafe_path", "The dataset root is not a safe directory.")
    cursor = root
    final_info = root_info if cursor == target else None
    for part in target.relative_to(root).parts:
        cursor = cursor / part
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            info = None
        except OSError as exc:
            raise RawOutputValidationError("unsafe_path", "An app-output path cannot be inspected.") from exc
        if info is not None and _is_reparse_info(info):
            raise RawOutputValidationError("unsafe_path", "Linked app-output paths are unsupported.")
        if cursor == target:
            final_info = info
    return final_info


def _existing_file(dataset_root: Path, path: Path) -> bool:
    info = _assert_safe_path(dataset_root, path)
    if info is None:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise RawOutputValidationError("unsafe_path", "App output must be a regular file.")
    return True


def _context_existing_file(dataset_root: Path, path: Path, read_context: Any) -> bool:
    return (
        read_context.existing_file(path)
        if read_context is not None
        else _existing_file(dataset_root, path)
    )


def _safe_image(
    dataset_root: Path, rel_path: str, read_context: Any = None
) -> tuple[Path, str, tuple[int, int], int, tuple[int, int], str]:
    image_path = dataset_root / Path(*rel_path.split("/"))
    try:
        if read_context is None:
            _assert_safe_path(dataset_root, image_path)
            if not _existing_file(dataset_root, image_path):
                raise RawOutputValidationError("missing_image", "The requested image is missing.")
            image_bytes = image_path.read_bytes()
        else:
            image_bytes = read_context.read_bytes(image_path, dataset_root)
        if read_context is not None:
            read_context.operation_counts["image_hashes"] += 1
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as image:
            encoded_format = image.format
            orientation = 1
            try:
                from core.io.image import get_exif_orientation

                orientation = int(get_exif_orientation(image) or 1)
            except Exception:
                pass
            raw_size = tuple(image.size)
            corrected_size = tuple(ImageOps.exif_transpose(image).size)
    except RawOutputValidationError:
        raise
    except FileNotFoundError as exc:
        raise RawOutputValidationError("missing_image", "The requested image is missing.") from exc
    except Exception as exc:
        raise RawOutputValidationError("unreadable_image", "The requested image cannot be decoded.") from exc
    if len(corrected_size) != 2 or min(corrected_size) <= 0:
        raise RawOutputValidationError("unreadable_image", "The requested image has invalid dimensions.")
    return image_path, hashlib.sha256(image_bytes).hexdigest(), corrected_size, orientation, raw_size, encoded_format


def _normal_image_key(value: str) -> str:
    return str(value or "").replace("\\", "/").strip("/")


def _metadata_records(
    dataset_root: Path,
    rel_path: str,
    roots: Sequence[Path],
    read_context: Any = None,
):
    candidate_paths: list[Path] = []
    for root in roots:
        candidate_paths.append(root / "METADATA.json")
    candidate_paths.append(dataset_root / "output" / "METADATA.json")
    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidate_paths:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            unique.append(path)
            seen.add(key)

    matching_payloads: list[tuple[Path, list[dict]]] = []
    for path in unique:
        if read_context is None and not _context_existing_file(dataset_root, path, read_context):
            continue
        try:
            if read_context is None:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("annotations", []), list):
                    raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid structure.")
                records = payload.get("annotations", [])
                if any(not isinstance(record, dict) for record in records):
                    raise RawOutputValidationError("invalid_review_metadata", "Review metadata contains an invalid record.")
                image_records = []
                for record in records:
                    image_key = _normal_image_key(record.get("image_id", ""))
                    if not image_key:
                        continue
                    try:
                        normalized_key = normalize_rel_path(image_key)
                    except RawOutputValidationError as exc:
                        raise RawOutputValidationError("invalid_review_metadata", "Review metadata contains an unsafe image identity.") from exc
                    if normalized_key == rel_path:
                        _validate_review_record(record)
                        image_records.append(record)
            else:
                def build_index():
                    payload = read_context.json_document(path, dataset_root)
                    if payload is None:
                        return {}
                    if not isinstance(payload, dict) or not isinstance(payload.get("annotations", []), list):
                        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid structure.")
                    records = payload.get("annotations", [])
                    if any(not isinstance(record, dict) for record in records):
                        raise RawOutputValidationError("invalid_review_metadata", "Review metadata contains an invalid record.")
                    index: dict[str, list[dict]] = {}
                    for record in records:
                        image_key = _normal_image_key(record.get("image_id", ""))
                        if not image_key:
                            continue
                        try:
                            normalized_key = normalize_rel_path(image_key)
                        except RawOutputValidationError as exc:
                            raise RawOutputValidationError("invalid_review_metadata", "Review metadata contains an unsafe image identity.") from exc
                        index.setdefault(normalized_key, []).append(record)
                    return index

                image_records = read_context.cached_annotation_parse(path, "metadata-index", build_index).get(rel_path, [])
                for record in image_records:
                    _validate_review_record(record)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RawOutputValidationError("invalid_review_metadata", "Review metadata is malformed.") from exc
        if image_records:
            matching_payloads.append((path, image_records))

    if len(matching_payloads) > 1:
        signatures = {_digest_json(records) for _, records in matching_payloads}
        if len(signatures) > 1:
            raise RawOutputValidationError("conflicting_metadata", "Canonical and legacy review metadata conflict.")
    records = matching_payloads[0][1] if matching_payloads else []
    box_records = [
        record
        for record in records
        if str(record.get("annotation_format", "")).strip().lower() == "bbox"
    ]
    polygon_records = [
        record
        for record in records
        if str(record.get("annotation_format", "")).strip().lower()
        in {"instance_mask", "polygon"}
    ]
    return box_records, polygon_records


def _validate_review_record(record: Mapping[str, Any]) -> None:
    annotation_format = str(record.get("annotation_format", "")).strip().lower()
    if annotation_format not in {"bbox", "polygon", "instance_mask"}:
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an unsupported annotation type.")
    if not isinstance(record.get("canonical_label", ""), str):
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid label.")
    if "needs_review" in record and not isinstance(record["needs_review"], bool):
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid review flag.")
    if "review_status" in record and str(record["review_status"]).strip().lower() not in {"reviewed", "not_reviewed"}:
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid review status.")
    if "candidate_classes" in record and (
        not isinstance(record["candidate_classes"], list)
        or any(not isinstance(item, str) for item in record["candidate_classes"])
    ):
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has invalid candidate classes.")
    for key in ("severity", "visibility", "confidence", "repair_condition", "crack_type"):
        if key in record and not isinstance(record[key], str):
            raise RawOutputValidationError("invalid_review_metadata", "Review metadata has an invalid attribute.")
    if "provenance" in record and not isinstance(record["provenance"], dict):
        raise RawOutputValidationError("invalid_review_metadata", "Review metadata has invalid provenance.")


def _sidecar_ids_cover_all_shapes(
    records: Sequence[Mapping[str, Any]], shape_count: int
) -> bool:
    if shape_count <= 0 or len(records) != shape_count:
        return False
    for record in records:
        try:
            instance_id = int(record.get("instance_id") or 0)
        except (TypeError, ValueError, OverflowError):
            return False
        if instance_id <= 0:
            return False
    return True


def _candidate_outputs(
    dataset_root: Path,
    root: Path,
    rel_path: str,
    read_context: Any = None,
) -> tuple[dict[str, tuple[str, str]], set[Path], bool]:
    cache_key = None
    if read_context is not None:
        cache_key = (
            read_context._key(root),
            normalize_rel_path(rel_path),
        )
        cached = read_context.output_candidates.get(cache_key)
        if cached is not None:
            return cached
    stem = Path(rel_path).stem
    base = Path(rel_path).name
    paths: set[Path] = set()
    explicit_empty = False
    for relative in (
        f"bbox/yolo/{stem}.txt",
        f"mask/yolo/{stem}.txt",
        f"bbox/voc/{stem}.xml",
    ):
        path = root / Path(relative)
        if _context_existing_file(dataset_root, path, read_context):
            paths.add(path)
            try:
                text = (
                    read_context.read_bytes(path, dataset_root).decode("utf-8")
                    if read_context is not None
                    else path.read_text(encoding="utf-8")
                ) if path.suffix.lower() == ".txt" else None
            except UnicodeError as exc:
                raise RawOutputValidationError(
                    "malformed_annotations", "A YOLO annotation file cannot be decoded."
                ) from exc
            if text is not None and not text.strip():
                explicit_empty = True

    for relative in _MASK_DIRS:
        directory = root / Path(relative)
        if read_context is None:
            _assert_safe_path(dataset_root, directory)
        if not directory.is_dir():
            continue
        name = find_mask_file(
            base,
            str(directory),
            directory_cache=(read_context.directory_cache if read_context is not None else None),
        )
        if name:
            path = directory / name
            if _context_existing_file(dataset_root, path, read_context):
                paths.add(path)

    # Shared COCO documents are considered per-image output only when they
    # contain an image entry for this identity.
    for relative in _COCO_DIRS:
        for filename in _COCO_FILENAMES:
            path = root / Path(relative) / filename
            if not _context_existing_file(dataset_root, path, read_context):
                continue
            parsed = _validate_coco_file(path, rel_path, read_context)
            if parsed[1]:
                paths.add(path)
                explicit_empty = explicit_empty or not parsed[2]

    discovered = _find_output_annotation_files_in_root(
        rel_path,
        str(root),
        directory_cache=(read_context.directory_cache if read_context is not None else None),
    )
    for path_string, _source in discovered.values():
        path = Path(path_string)
        if _context_existing_file(dataset_root, path, read_context):
            paths.add(path)
    result = (discovered, paths, explicit_empty)
    if cache_key is not None:
        read_context.output_candidates[cache_key] = result
    return result


def _validate_yolo_file(
    path: Path, class_labels: Sequence[str], read_context: Any = None
) -> bool:
    from core.io.data_loader import _parse_yolo_line

    has_rows = False
    try:
        if read_context is None:
            lines = path.read_text(encoding="utf-8").splitlines()
            rows = tuple(
                (*_parse_yolo_line(line), bool(line.split("#", 1)[0].strip()))
                for line in lines
            )
        else:
            rows = read_context.cached_annotation_parse(
                path,
                "yolo",
                lambda: tuple(
                    (*_parse_yolo_line(line), bool(line.split("#", 1)[0].strip()))
                    for line in read_context.read_bytes(path, read_context.dataset_root)
                    .decode("utf-8")
                    .splitlines()
                ),
            )
    except (OSError, UnicodeError) as exc:
        raise RawOutputValidationError("malformed_annotations", "A YOLO annotation file cannot be read.") from exc
    for kind, class_id, values, has_payload in rows:
        if not has_payload:
            continue
        if not kind or class_id is None or not 0 <= class_id < len(class_labels):
            raise RawOutputValidationError("malformed_annotations", "A YOLO annotation row is invalid.")
        if not all(math.isfinite(value) for value in values):
            raise RawOutputValidationError("malformed_annotations", "A YOLO annotation has non-finite geometry.")
        if kind == "bbox":
            if len(values) != 4 or not all(0 <= value <= 1 for value in values) or values[2] <= 0 or values[3] <= 0:
                raise RawOutputValidationError("malformed_annotations", "A YOLO box is outside valid bounds.")
        else:
            if len(values) < 6 or len(values) % 2 or not all(0 <= value <= 1 for value in values):
                raise RawOutputValidationError("malformed_annotations", "A YOLO polygon is outside valid bounds.")
            points = list(zip(values[::2], values[1::2]))
            if len(set(points)) < 3:
                raise RawOutputValidationError("malformed_annotations", "A YOLO polygon has too few distinct vertices.")
        has_rows = True
    return has_rows


def _validate_voc_file(
    path: Path, class_labels: Sequence[str], read_context: Any = None
) -> None:
    try:
        root = (
            ET.parse(path).getroot()
            if read_context is None
            else read_context.cached_annotation_parse(
                path,
                "voc",
                lambda: ET.fromstring(read_context.read_bytes(path, read_context.dataset_root)),
            )
        )
        objects = root.findall("object")
        for obj in objects:
            name = obj.findtext("name")
            box = obj.find("bndbox")
            if not name or name.strip() not in class_labels or box is None:
                raise ValueError("invalid VOC object")
            values = [_float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            if values[2] <= values[0] or values[3] <= values[1]:
                raise ValueError("invalid VOC box")
    except Exception as exc:
        raise RawOutputValidationError("malformed_annotations", "A VOC annotation file is invalid.") from exc


def _validate_coco_file(
    path: Path, rel_path: str, read_context: Any = None
) -> tuple[dict, bool, bool]:
    try:
        if read_context is None:
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            payload = read_context.cached_annotation_parse(
                path,
                "coco-document",
                lambda: json.loads(read_context.read_bytes(path, read_context.dataset_root).decode("utf-8")),
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RawOutputValidationError("malformed_annotations", "A COCO annotation file is invalid.") from exc
    if not isinstance(payload, dict) or any(not isinstance(payload.get(key, []), list) for key in ("images", "annotations", "categories")):
        raise RawOutputValidationError("malformed_annotations", "A COCO annotation file has an invalid structure.")
    if read_context is not None:
        index = read_context.cached_annotation_parse(
            path,
            "coco-validation-index",
            lambda: _build_coco_validation_index(payload),
        )
        return _validate_coco_target(index, rel_path)
    target_norm = _normal_image_key(rel_path)
    target_base = Path(rel_path).name
    target_stem = Path(rel_path).stem
    image_ids: set[Any] = set()
    matched_ids: set[Any] = set()
    for image in payload.get("images", []):
        if not isinstance(image, dict) or "id" not in image or not isinstance(image.get("file_name"), str):
            raise RawOutputValidationError("malformed_annotations", "A COCO image record is invalid.")
        image_id = image["id"]
        if not isinstance(image_id, (str, int)) or isinstance(image_id, bool) or image_id in image_ids:
            raise RawOutputValidationError("malformed_annotations", "A COCO image identity is ambiguous.")
        image_ids.add(image_id)
        filename = _normal_image_key(image["file_name"])
        if filename == target_norm or Path(filename).name == target_base or Path(filename).stem == target_stem:
            matched_ids.add(image_id)
    if len(matched_ids) > 1:
        raise RawOutputValidationError("malformed_annotations", "COCO output contains duplicate image identities.")

    categories: dict[Any, str] = {}
    for category in payload.get("categories", []):
        if not isinstance(category, dict) or "id" not in category or not isinstance(category.get("name"), str):
            raise RawOutputValidationError("malformed_annotations", "A COCO category record is invalid.")
        category_id = category["id"]
        if category_id in categories:
            raise RawOutputValidationError("malformed_annotations", "COCO category identities are duplicated.")
        categories[category_id] = category["name"].strip()

    target_annotation = False
    for annotation in payload.get("annotations", []):
        if not isinstance(annotation, dict) or "image_id" not in annotation:
            raise RawOutputValidationError("malformed_annotations", "A COCO annotation record is invalid.")
        if annotation["image_id"] not in image_ids:
            raise RawOutputValidationError("malformed_annotations", "A COCO annotation references an unknown image.")
        if annotation["image_id"] not in matched_ids:
            continue
        target_annotation = True
        if annotation.get("category_id") not in categories:
            raise RawOutputValidationError("invalid_labels", "A COCO annotation references an unknown class.")
        if "bbox" in annotation:
            bbox = annotation["bbox"]
            if not isinstance(bbox, list) or len(bbox) < 4:
                raise RawOutputValidationError("malformed_annotations", "A COCO box is invalid.")
            values = [_float(value) for value in bbox[:4]]
            if values[2] <= 0 or values[3] <= 0:
                raise RawOutputValidationError("malformed_annotations", "A COCO box has invalid dimensions.")
        segmentation = annotation.get("segmentation")
        if segmentation is not None and not isinstance(segmentation, (list, dict)):
            raise RawOutputValidationError("malformed_annotations", "A COCO segmentation is invalid.")
        if isinstance(segmentation, list):
            for ring in segmentation:
                if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
                    raise RawOutputValidationError("malformed_annotations", "A COCO polygon is invalid.")
                if not all(math.isfinite(float(value)) for value in ring):
                    raise RawOutputValidationError("malformed_annotations", "A COCO polygon has non-finite geometry.")
    if matched_ids:
        return payload, True, target_annotation
    return payload, False, False


def _build_coco_validation_index(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(key, []), list)
        for key in ("images", "annotations", "categories")
    ):
        raise RawOutputValidationError(
            "malformed_annotations", "A COCO annotation file has an invalid structure."
        )
    image_id_to_filename: dict[Any, str] = {}
    exact: dict[str, set[Any]] = {}
    by_base: dict[str, set[Any]] = {}
    by_stem: dict[str, set[Any]] = {}
    for image in payload.get("images", []):
        if not isinstance(image, dict) or "id" not in image or not isinstance(image.get("file_name"), str):
            raise RawOutputValidationError("malformed_annotations", "A COCO image record is invalid.")
        image_id = image["id"]
        if not isinstance(image_id, (str, int)) or isinstance(image_id, bool) or image_id in image_id_to_filename:
            raise RawOutputValidationError("malformed_annotations", "A COCO image identity is ambiguous.")
        filename = image["file_name"]
        image_id_to_filename[image_id] = filename
        normalized = _normal_image_key(filename)
        base = Path(normalized).name
        stem = Path(normalized).stem
        exact.setdefault(normalized, set()).add(image_id)
        by_base.setdefault(base, set()).add(image_id)
        by_stem.setdefault(stem, set()).add(image_id)

    categories: dict[Any, str] = {}
    for category in payload.get("categories", []):
        if not isinstance(category, dict) or "id" not in category or not isinstance(category.get("name"), str):
            raise RawOutputValidationError("malformed_annotations", "A COCO category record is invalid.")
        category_id = category["id"]
        if category_id in categories:
            raise RawOutputValidationError("malformed_annotations", "COCO category identities are duplicated.")
        categories[category_id] = category["name"].strip()

    annotations_by_image: dict[Any, list[dict[str, Any]]] = {}
    for annotation in payload.get("annotations", []):
        if not isinstance(annotation, dict) or "image_id" not in annotation:
            raise RawOutputValidationError("malformed_annotations", "A COCO annotation record is invalid.")
        image_id = annotation["image_id"]
        try:
            known_image = image_id in image_id_to_filename
        except TypeError as exc:
            raise RawOutputValidationError("malformed_annotations", "A COCO annotation identity is invalid.") from exc
        if not known_image:
            raise RawOutputValidationError("malformed_annotations", "A COCO annotation references an unknown image.")
        annotations_by_image.setdefault(image_id, []).append(annotation)
    return {
        "payload": payload,
        "image_id_to_filename": image_id_to_filename,
        "exact": exact,
        "by_base": by_base,
        "by_stem": by_stem,
        "categories": categories,
        "annotations_by_image": annotations_by_image,
    }


def _validate_coco_target(index: Mapping[str, Any], rel_path: str) -> tuple[dict, bool, bool]:
    target_norm = _normal_image_key(rel_path)
    target_base = Path(rel_path).name
    target_stem = Path(rel_path).stem
    matched_ids = set(index["exact"].get(target_norm, ()))
    matched_ids.update(index["by_base"].get(target_base, ()))
    matched_ids.update(index["by_stem"].get(target_stem, ()))
    if len(matched_ids) > 1:
        raise RawOutputValidationError("malformed_annotations", "COCO output contains duplicate image identities.")
    target_id = next(iter(matched_ids), None)
    target_annotation = False
    for annotation in index["annotations_by_image"].get(target_id, ()):
        target_annotation = True
        if annotation.get("category_id") not in index["categories"]:
            raise RawOutputValidationError("invalid_labels", "A COCO annotation references an unknown class.")
        if "bbox" in annotation:
            bbox = annotation["bbox"]
            if not isinstance(bbox, list) or len(bbox) < 4:
                raise RawOutputValidationError("malformed_annotations", "A COCO box is invalid.")
            values = [_float(value) for value in bbox[:4]]
            if values[2] <= 0 or values[3] <= 0:
                raise RawOutputValidationError("malformed_annotations", "A COCO box has invalid dimensions.")
        segmentation = annotation.get("segmentation")
        if segmentation is not None and not isinstance(segmentation, (list, dict)):
            raise RawOutputValidationError("malformed_annotations", "A COCO segmentation is invalid.")
        if isinstance(segmentation, list):
            for ring in segmentation:
                if not isinstance(ring, list) or len(ring) < 6 or len(ring) % 2:
                    raise RawOutputValidationError("malformed_annotations", "A COCO polygon is invalid.")
                if not all(math.isfinite(float(value)) for value in ring):
                    raise RawOutputValidationError("malformed_annotations", "A COCO polygon has non-finite geometry.")
    return index["payload"], bool(matched_ids), target_annotation


def _validate_output_files(
    paths: set[Path], class_labels: Sequence[str], read_context: Any = None
) -> None:
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".txt":
            _validate_yolo_file(path, class_labels, read_context)
        elif suffix == ".xml":
            _validate_voc_file(path, class_labels, read_context)
        elif suffix == ".png":
            try:
                if read_context is not None:
                    _load_mask_array(str(path), read_context)
                else:
                    with Image.open(path) as image:
                        image.verify()
            except Exception as exc:
                raise RawOutputValidationError("malformed_annotations", "An app-output mask cannot be decoded.") from exc


def _validate_loaded_annotation(annotation: object, class_labels: Sequence[str]) -> tuple[dict, int, bool, tuple[str, ...]]:
    try:
        semantics = _annotation_semantics(
            annotation,
            stable_box_instance_ids=True,
            stable_polygon_instance_ids=True,
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise RawOutputValidationError("invalid_annotations", "Parsed annotations are invalid.") from exc
    labels = [item["label"] for key in ("boxes", "polygons") for item in semantics[key]]
    allowed = set(class_labels)
    invalid = tuple(sorted({label for label in labels if not label or label not in allowed}))
    if invalid:
        raise RawOutputValidationError("invalid_labels", "Annotations contain labels outside the ordered class map.")
    for item in semantics["boxes"]:
        x1, y1, x2, y2 = item["geometry"]
        if x2 <= x1 or y2 <= y1:
            raise RawOutputValidationError("invalid_annotations", "A parsed box has invalid bounds.")
        if item["review_status"] not in {"reviewed", "not_reviewed"}:
            raise RawOutputValidationError("invalid_review_metadata", "A parsed box has invalid review status.")
    for item in semantics["polygons"]:
        if item["review_status"] not in {"reviewed", "not_reviewed"}:
            raise RawOutputValidationError("invalid_review_metadata", "A parsed polygon has invalid review status.")
    unresolved = any(
        item["needs_review"] and item["review_status"] != "reviewed"
        for kind in ("boxes", "polygons")
        for item in semantics[kind]
    )
    return semantics, len(semantics["boxes"]) + len(semantics["polygons"]), unresolved, invalid


def _assert_metadata_overlay_complete(
    annotation: object,
    records,
    ann_files: dict,
    api: Any,
    dataset_root: Path,
    rel_path: str,
) -> None:
    box_records, polygon_records = records
    if not box_records and not polygon_records:
        return
    raster_kinds = api._raster_geometry_kinds(ann_files)
    for kind, geometries, labels, ids, kind_records in (
        ("bbox", annotation.boxes, annotation.labels, annotation.box_instance_ids, box_records),
        ("polygon", annotation.polygons, annotation.polygon_labels, annotation.polygon_instance_ids, polygon_records),
    ):
        if not kind_records:
            if geometries:
                continue
            continue
        result = api.match_review_metadata(
            kind=kind,
            geometries=list(geometries or []),
            labels=list(labels or []),
            instance_ids=list(ids or []),
            records=kind_records,
            source_dataset_id=default_source_dataset_id(str(dataset_root)),
            image_id=rel_path,
        )
        matches = dict(result.matches)
        if kind in raster_kinds:
            matches.update(
                api.match_raster_metadata(
                    kind=kind,
                    geometries=list(geometries or []),
                    labels=list(labels or []),
                    records=kind_records,
                    result=result,
                )
            )
        if len(matches) != len(geometries or []) or len(matches) != len(kind_records):
            raise RawOutputValidationError("invalid_review_metadata", "Review metadata does not match the current annotations.")


def _compute_raw_app_output_identity(
    dataset_root: str | os.PathLike[str],
    rel_path: str,
    class_labels: Sequence[str],
    read_context: Any = None,
    capture: bool = False,
) -> RawAppOutputIdentity | CapturedAppOutput:
    """Re-read and validate app output, then digest its effective semantics."""
    normalized = normalize_rel_path(rel_path)
    root = Path(os.path.abspath(dataset_root))
    if not root.is_dir():
        raise RawOutputValidationError("missing_dataset", "The dataset root is unavailable.")
    labels = [str(value or "").strip() for value in class_labels]
    classes_digest = (
        read_context.class_map_digest(labels)
        if read_context is not None
        else class_map_digest(labels)
    )
    image_path, image_digest, image_size, orientation, raw_size, encoded_format = _safe_image(
        root, normalized, read_context
    )

    # These caches key on timestamps; lifecycle identity must observe same-size,
    # same-mtime replacements as well as ordinary writes.
    if read_context is None:
        _cached_yolo_annotation_counts.cache_clear()
        _cached_coco_image_annotation_presence.cache_clear()

    roots = [
        Path(path)
        for path in (
            read_context.output_roots(normalized)
            if read_context is not None
            else resolve_dataset_export_read_dirs(str(root), normalized, "output", use_split_dirs=True)
        )
    ]
    root_results = []
    for index, output_root in enumerate(roots):
        if read_context is None:
            _assert_safe_path(root, output_root)
        else:
            read_context.assert_safe_output_root(output_root)
        discovered, files, explicit_empty = _candidate_outputs(
            root, output_root, normalized, read_context
        )
        root_results.append((output_root, discovered, files, explicit_empty, "canonical" if index == 0 else "legacy"))

    nonempty_roots = [result for result in root_results if result[2] or result[3]]
    if len(nonempty_roots) > 1:
        raise RawOutputValidationError("conflicting_output_roots", "Canonical and legacy app outputs conflict.")
    if not nonempty_roots:
        raise RawOutputValidationError("missing_output", "No valid app output exists for this image.")
    output_root, discovered, raw_files, explicit_empty, source_layout = nonempty_roots[0]
    _validate_output_files(raw_files, labels, read_context)

    api = importlib.import_module("gui.web.backend.api.annotations")
    metadata_records = _metadata_records(root, normalized, roots, read_context)

    ann_files = discovered
    def _finder(image_name: str, _dataset_path: str):
        if _normal_image_key(image_name) != normalized:
            return {}
        return ann_files

    width, height = image_size
    any_ids_restored = [False]
    box_ids_restored = [False]
    polygon_ids_restored = [False]
    def _records_for_ids():
        return metadata_records

    def _restore_ids(boxes, box_labels, polygons, polygon_labels, found_files):
        restored = api._restore_instance_ids_from_metadata(
            str(root), normalized, boxes, box_labels, polygons, polygon_labels,
            raster_kinds=api._raster_geometry_kinds(found_files), records=_records_for_ids(),
        )
        any_ids_restored[0] = restored is not None
        box_ids_restored[0] = any_ids_restored[0] and _sidecar_ids_cover_all_shapes(
            metadata_records[0], len(boxes)
        )
        polygon_ids_restored[0] = any_ids_restored[0] and _sidecar_ids_cover_all_shapes(
            metadata_records[1], len(polygons)
        )
        return restored

    def _apply_and_validate_metadata(loaded, found_files):
        raster_kinds = api._raster_geometry_kinds(found_files)
        api._apply_review_metadata_overlay(
            loaded,
            str(root),
            normalized,
            match_instance_ids=any_ids_restored[0],
            raster_kinds=raster_kinds,
            records=metadata_records,
        )
        _assert_metadata_overlay_complete(
            loaded,
            metadata_records,
            found_files,
            api,
            root,
            normalized,
        )

    coco_groups = None
    with api.coco_annotation_cache(
        read_context.coco_indices if read_context is not None else None
    ):
        annotation = api._load_from_disk(
            dataset_path=str(root),
            rel_path=normalized,
            class_labels=labels,
            source_labels=labels,
            assignment_labels=labels,
            image_width=width,
            image_height=height,
            image_orientation=orientation,
            image_raw_size=raw_size,
            min_area=0,
            simplify_factor=0.0007,
            refine_mask_polygons=True,
            ann_finder=_finder,
            instance_id_resolver=_restore_ids,
            before_refine=_apply_and_validate_metadata,
        )
        # The disk loader flattens COCO rows into rings. Preserve object
        # boundaries when polygon sidecars do not provide stable instance IDs.
        if "COCO_SEG" in ann_files and not polygon_ids_restored[0]:
            coco_groups = _coco_instance_groups(
                ann_files["COCO_SEG"][0], normalized, annotation
            )
    if not raw_files and not explicit_empty:
        raise RawOutputValidationError("missing_output", "No valid app output exists for this image.")
    validated_semantics, count, unresolved, invalid_labels = _validate_loaded_annotation(annotation, labels)
    if box_ids_restored[0] and polygon_ids_restored[0]:
        semantics = validated_semantics
    else:
        # Parser-assigned IDs are positional; only IDs covered by sidecars
        # belong in identity semantics.
        semantics = _annotation_semantics(
            annotation,
            stable_box_instance_ids=box_ids_restored[0],
            stable_polygon_instance_ids=polygon_ids_restored[0],
        )
    if coco_groups is not None:
        semantics["coco_instance_groups"] = coco_groups
    annotation_hash = _digest_json(semantics)
    raw_digest = raw_identity_digest(
        normalized_rel_path=normalized, image_sha256=image_digest,
        annotation_digest=annotation_hash, class_map_digest=classes_digest, source_layout=source_layout,
    )
    identity = RawAppOutputIdentity(
        raw_identity_digest=raw_digest,
        annotation_digest=annotation_hash,
        class_map_digest=classes_digest,
        annotation_count=count,
        normalized_rel_path=normalized,
        source_layout=source_layout,
        has_unresolved_review=unresolved,
        invalid_labels=invalid_labels,
    )
    if capture:
        encoded = json.dumps(semantics, ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode("utf-8")
        return CapturedAppOutput(identity, image_digest, encoded_format, raw_size, image_size, orientation, encoded)
    return identity


def compute_raw_app_output_identity(
    dataset_root: str | os.PathLike[str],
    rel_path: str,
    class_labels: Sequence[str],
    *,
    read_context: Any = None,
    capture: bool = False,
) -> RawAppOutputIdentity | CapturedAppOutput:
    """Compute a fail-closed identity for freshly parsed app output."""
    try:
        if read_context is None:
            return _compute_raw_app_output_identity(dataset_root, rel_path, class_labels, capture=capture)
        from core.io.data_loader import annotation_read_context

        with annotation_read_context(read_context):
            return _compute_raw_app_output_identity(
                dataset_root, rel_path, class_labels, read_context, capture=capture
            )
    except RawOutputValidationError:
        raise
    except OSError as exc:
        raise RawOutputValidationError(
            "unreadable_output", "An app-output file cannot be read."
        ) from exc
    except (AttributeError, IndexError, KeyError, TypeError, UnicodeError, ValueError, OverflowError) as exc:
        raise RawOutputValidationError(
            "malformed_annotations", "App-output annotations are malformed."
        ) from exc


def capture_app_output(dataset_root, rel_path, class_labels, *, read_context=None) -> CapturedAppOutput:
    return compute_raw_app_output_identity(
        dataset_root, rel_path, class_labels, read_context=read_context, capture=True
    )

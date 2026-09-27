"""Digest-bound approval and deterministic canonical-output readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from PIL import Image

from core.io.data_loader import find_source_annotation_files
from core.io.utils import image_annotation_dir, resolve_dataset_export_dir
from .frozen_split import discover_frozen_split_manifest

TRAINING_READINESS_SCHEMA_VERSION = 2
CONTENT_RECORD_SCHEMA_VERSION = 1
APPROVAL_MANIFEST_SCHEMA_VERSION = 1
READINESS_ORDERING_VERSION = 1
APP_OUTPUT = "app_output"
SOURCE_DATASET = "source_dataset"
ANNOTATION_SOURCES = {APP_OUTPUT, SOURCE_DATASET}
REPRESENTATION_ORDER = ("boxes", "polygons", "masks", "confirmed_empty")

APPROVED_FOR_TRAINING = "approved_for_training"
CONFIRMED_EMPTY = "confirmed_empty"
APPROVAL_STATES = {APPROVED_FOR_TRAINING, CONFIRMED_EMPTY}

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


class TrainingReadinessError(RuntimeError):
    """A Trainer metadata operation could not be completed safely."""


@dataclass(frozen=True)
class ReadinessItem:
    image_id: int
    stable_id: str
    rel_path: str
    source_domain: str
    state: str
    eligible: bool
    selectable: bool
    approval_state: str | None
    annotation_count: int
    class_count: int
    representations: tuple[str, ...]
    confirmed_empty: bool
    can_approve: bool
    can_confirm_empty: bool
    reason_codes: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ReadinessReport:
    schema_version: int
    dataset_loaded: bool
    annotation_source: str
    class_map_digest: str | None
    total_images: int
    candidate_images: int
    annotated_images: int
    approved_images: int
    approvable_images: int
    revokable_images: int
    eligible_images: int
    warning_images: int
    stale_approval_images: int
    confirmed_empty_images: int
    ineligible_images: int
    representation_counts: Mapping[str, int]
    ordering: Mapping[str, Any]
    page: int
    page_size: int
    total_pages: int
    items: tuple[ReadinessItem, ...]


def normalize_rel_path(rel_path: str) -> str:
    value = str(rel_path or "").replace("\\", "/").strip("/")
    parts = [part for part in value.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        raise TrainingReadinessError("Image identity is invalid.")
    return "/".join(parts)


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
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _json_value(value.item())
    return str(value)


def _digest_json(value: Any) -> str:
    payload = json.dumps(
        _json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def class_map_digest(labels: Sequence[str]) -> str:
    normalized = [str(label or "").strip() for label in labels]
    return _digest_json({"labels": normalized})


def annotation_digest(annotation: object) -> str:
    payload = {
        field: _json_value(getattr(annotation, field, []) or [])
        for field in _ANNOTATION_FIELDS
    }
    return _digest_json(payload)


def _annotation_summary(annotation: object, class_labels: Sequence[str]) -> dict[str, Any]:
    boxes = list(getattr(annotation, "boxes", []) or [])
    polygons = list(getattr(annotation, "polygons", []) or [])
    box_labels = [
        str(value or "").strip()
        for value in list(getattr(annotation, "labels", []) or [])[: len(boxes)]
    ]
    polygon_labels = [
        str(value or "").strip()
        for value in list(getattr(annotation, "polygon_labels", []) or [])[: len(polygons)]
    ]
    labels = box_labels + polygon_labels
    allowed = {str(value or "").strip() for value in class_labels if str(value or "").strip()}
    invalid_labels = sorted({label for label in labels if not label or label not in allowed})

    box_needs_review = list(getattr(annotation, "box_needs_review", []) or [])[: len(boxes)]
    polygon_needs_review = list(
        getattr(annotation, "polygon_needs_review", []) or []
    )[: len(polygons)]
    box_status = [
        str(value or "").strip().lower()
        for value in list(getattr(annotation, "box_review_status", []) or [])[: len(boxes)]
    ]
    polygon_status = [
        str(value or "").strip().lower()
        for value in list(getattr(annotation, "polygon_review_status", []) or [])[: len(polygons)]
    ]
    annotation_count = len(boxes) + len(polygons)
    unresolved = (
        any(bool(value) for value in box_needs_review + polygon_needs_review)
        or len(box_status) != len(boxes)
        or len(polygon_status) != len(polygons)
        or any(value != "reviewed" for value in box_status + polygon_status)
    )
    class_instance_counts: dict[str, int] = {}
    for label in labels:
        if label:
            class_instance_counts[label] = class_instance_counts.get(label, 0) + 1
    return {
        "annotation_count": annotation_count,
        "box_count": len(boxes),
        "polygon_count": len(polygons),
        "class_count": len({label for label in labels if label}),
        "class_instance_counts": {
            label: class_instance_counts[label] for label in sorted(class_instance_counts)
        },
        "has_unresolved_review": bool(unresolved),
        "invalid_labels": invalid_labels,
    }


def canonical_output_root(dataset_root: Path, rel_path: str) -> Path:
    normalized = normalize_rel_path(rel_path)
    return Path(
        resolve_dataset_export_dir(
            str(dataset_root), normalized, "output", use_split_dirs=True
        )
    )


def content_record_key(rel_path: str) -> str:
    normalized = normalize_rel_path(rel_path)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def content_record_path(dataset_root: Path, rel_path: str) -> Path:
    return (
        canonical_output_root(dataset_root, rel_path)
        / "trainer"
        / "content"
        / f"{content_record_key(rel_path)}.json"
    )


def approval_manifest_path(dataset_root: Path, rel_path: str) -> Path:
    return canonical_output_root(dataset_root, rel_path) / "trainer" / "approvals.json"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def build_content_record(
    rel_path: str, annotation: object, class_labels: Sequence[str]
) -> dict[str, Any]:
    normalized = normalize_rel_path(rel_path)
    summary = _annotation_summary(annotation, class_labels)
    return {
        "schema_version": CONTENT_RECORD_SCHEMA_VERSION,
        "rel_path": normalized,
        "annotation_digest": annotation_digest(annotation),
        "class_map_digest": class_map_digest(class_labels),
        **summary,
    }


def write_content_record(
    dataset_root: Path,
    rel_path: str,
    annotation: object,
    class_labels: Sequence[str],
) -> dict[str, Any]:
    record = build_content_record(rel_path, annotation, class_labels)
    _write_json_atomic(content_record_path(dataset_root, rel_path), record)
    return record


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    if path.stat().st_size > 8 * 1024 * 1024:
        raise TrainingReadinessError("Trainer metadata is too large.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrainingReadinessError("Trainer metadata is unreadable.") from exc
    if not isinstance(value, dict):
        raise TrainingReadinessError("Trainer metadata has an invalid root value.")
    return value


def load_content_record(dataset_root: Path, rel_path: str) -> dict[str, Any] | None:
    value = _read_json(content_record_path(dataset_root, rel_path))
    if value is None:
        return None
    if (
        value.get("schema_version") != CONTENT_RECORD_SCHEMA_VERSION
        or value.get("rel_path") != normalize_rel_path(rel_path)
    ):
        raise TrainingReadinessError("Trainer content metadata is incompatible.")
    return value


def load_approval_manifest(dataset_root: Path, rel_path: str) -> dict[str, Any]:
    value = _read_json(approval_manifest_path(dataset_root, rel_path))
    if value is None:
        return {
            "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
            "approvals": {},
        }
    approvals = value.get("approvals")
    if (
        value.get("schema_version") != APPROVAL_MANIFEST_SCHEMA_VERSION
        or not isinstance(approvals, dict)
    ):
        raise TrainingReadinessError("Training approval metadata is incompatible.")
    return value


def _build_approval_record(
    dataset_root: Path,
    rel_path: str,
    *,
    state: str,
    class_labels: Sequence[str],
    reviewer: str,
    note: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate one approval and return its normalized identity + digest-bound record."""
    normalized = normalize_rel_path(rel_path)
    if state not in APPROVAL_STATES:
        raise TrainingReadinessError("Training approval state is invalid.")
    content = load_content_record(dataset_root, normalized)
    if content is None:
        raise TrainingReadinessError(
            "Save this image in the app before setting training approval."
        )
    current_class_digest = class_map_digest(class_labels)
    if content.get("class_map_digest") != current_class_digest:
        raise TrainingReadinessError(
            "The class map changed after this image was saved; save it again first."
        )
    count = int(content.get("annotation_count", 0) or 0)
    if state == CONFIRMED_EMPTY and count != 0:
        raise TrainingReadinessError(
            "Only an explicitly empty saved image can be confirmed empty."
        )
    if state == APPROVED_FOR_TRAINING and count <= 0:
        raise TrainingReadinessError(
            "Use confirmed empty for a saved image with no annotations."
        )
    if content.get("invalid_labels"):
        raise TrainingReadinessError(
            "All saved annotations must resolve through the current class map."
        )
    if state == APPROVED_FOR_TRAINING and bool(content.get("has_unresolved_review")):
        raise TrainingReadinessError(
            "Resolve annotation review status before approving this image."
        )

    record = {
        "state": state,
        "annotation_digest": str(content["annotation_digest"]),
        "class_map_digest": current_class_digest,
        "reviewer": str(reviewer or "local_user").strip()[:120] or "local_user",
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    if note and str(note).strip():
        record["note"] = str(note).strip()[:500]
    return normalized, record


def set_approval(
    dataset_root: Path,
    rel_path: str,
    *,
    state: str,
    class_labels: Sequence[str],
    reviewer: str,
    note: str | None = None,
) -> dict[str, Any]:
    normalized, record = _build_approval_record(
        dataset_root,
        rel_path,
        state=state,
        class_labels=class_labels,
        reviewer=reviewer,
        note=note,
    )
    manifest = load_approval_manifest(dataset_root, normalized)
    approvals = dict(manifest["approvals"])
    approvals[normalized] = record
    next_manifest = {
        "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
        "approvals": {key: approvals[key] for key in sorted(approvals)},
    }
    _write_json_atomic(approval_manifest_path(dataset_root, normalized), next_manifest)
    return record


def revoke_approval(dataset_root: Path, rel_path: str) -> bool:
    normalized = normalize_rel_path(rel_path)
    manifest = load_approval_manifest(dataset_root, normalized)
    approvals = dict(manifest["approvals"])
    existed = normalized in approvals
    if not existed:
        return False
    approvals.pop(normalized, None)
    next_manifest = {
        "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
        "approvals": {key: approvals[key] for key in sorted(approvals)},
    }
    _write_json_atomic(approval_manifest_path(dataset_root, normalized), next_manifest)
    return True


def _commit_approval_manifest_updates(
    updates: Sequence[tuple[Path, bool, dict[str, Any], dict[str, Any]]],
) -> None:
    """Commit multiple approval manifests with best-effort rollback on failure."""
    written: list[tuple[Path, bool, dict[str, Any]]] = []
    try:
        for path, existed, previous, next_manifest in updates:
            _write_json_atomic(path, next_manifest)
            written.append((path, existed, previous))
    except Exception as exc:
        rollback_error: Exception | None = None
        for path, existed, previous in reversed(written):
            try:
                if existed:
                    _write_json_atomic(path, previous)
                else:
                    path.unlink(missing_ok=True)
            except Exception as rollback_exc:
                rollback_error = rollback_exc
        if rollback_error is not None:
            raise TrainingReadinessError(
                "Bulk training approval failed and its rollback could not be completed safely."
            ) from rollback_error
        raise TrainingReadinessError(
            "Bulk training approval was not saved; the previous approval state was restored."
        ) from exc


def bulk_set_approvals(
    dataset_root: Path,
    rel_paths: Sequence[str],
    *,
    state: str,
    class_labels: Sequence[str],
    reviewer: str,
    note: str | None = None,
) -> int:
    """Apply digest-bound approvals efficiently, writing each shared manifest once.

    Every candidate is validated before any manifest is changed. This preserves
    the same approval rules as the single-image path while avoiding the O(N^2)
    repeated read/sort/write behavior that thousands of one-image requests would
    otherwise cause on shared approval manifests.
    """
    prepared: list[tuple[str, dict[str, Any], Path]] = []
    for rel_path in rel_paths:
        normalized, record = _build_approval_record(
            dataset_root,
            rel_path,
            state=state,
            class_labels=class_labels,
            reviewer=reviewer,
            note=note,
        )
        prepared.append(
            (normalized, record, approval_manifest_path(dataset_root, normalized))
        )

    grouped: dict[Path, list[tuple[str, dict[str, Any]]]] = {}
    for normalized, record, manifest_path in prepared:
        grouped.setdefault(manifest_path, []).append((normalized, record))

    updates: list[tuple[Path, bool, dict[str, Any], dict[str, Any]]] = []
    for manifest_path, records in grouped.items():
        representative = records[0][0]
        existed = manifest_path.is_file()
        manifest = load_approval_manifest(dataset_root, representative)
        approvals = dict(manifest["approvals"])
        for normalized, record in records:
            approvals[normalized] = record
        next_manifest = {
            "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
            "approvals": {key: approvals[key] for key in sorted(approvals)},
        }
        updates.append((manifest_path, existed, manifest, next_manifest))
    _commit_approval_manifest_updates(updates)
    return len(prepared)


def bulk_revoke_approvals(
    dataset_root: Path,
    rel_paths: Sequence[str],
) -> int:
    """Revoke many approvals with one manifest rewrite per canonical output root."""
    normalized_paths = [normalize_rel_path(rel_path) for rel_path in rel_paths]
    grouped: dict[Path, list[str]] = {}
    for normalized in normalized_paths:
        grouped.setdefault(
            approval_manifest_path(dataset_root, normalized), []
        ).append(normalized)

    revoked = 0
    updates: list[tuple[Path, bool, dict[str, Any], dict[str, Any]]] = []
    for manifest_path, paths in grouped.items():
        representative = paths[0]
        existed = manifest_path.is_file()
        manifest = load_approval_manifest(dataset_root, representative)
        approvals = dict(manifest["approvals"])
        changed = False
        for normalized in paths:
            if normalized in approvals:
                approvals.pop(normalized, None)
                revoked += 1
                changed = True
        if not changed:
            continue
        next_manifest = {
            "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
            "approvals": {key: approvals[key] for key in sorted(approvals)},
        }
        updates.append((manifest_path, existed, manifest, next_manifest))
    _commit_approval_manifest_updates(updates)
    return revoked


def _item(
    dataset_root: Path,
    image_id: int,
    rel_path: str,
    class_labels: Sequence[str],
    *,
    approval_cache: dict[Path, dict[str, Any]] | None = None,
) -> ReadinessItem:
    normalized = normalize_rel_path(rel_path)
    codes: list[str] = []
    reasons: list[str] = []
    content: dict[str, Any] | None = None
    approval: dict[str, Any] | None = None

    if not (dataset_root / Path(normalized)).is_file():
        codes.append("image_missing")
        reasons.append("The image file is missing.")

    try:
        content = load_content_record(dataset_root, normalized)
    except TrainingReadinessError:
        codes.append("content_metadata_invalid")
        reasons.append("Canonical app-output metadata is invalid.")
    if content is None and "content_metadata_invalid" not in codes:
        codes.append("canonical_output_missing")
        reasons.append("Save this image in the app to create canonical training metadata.")

    try:
        manifest_path = approval_manifest_path(dataset_root, normalized)
        if approval_cache is not None and manifest_path in approval_cache:
            manifest = approval_cache[manifest_path]
        else:
            manifest = load_approval_manifest(dataset_root, normalized)
            if approval_cache is not None:
                approval_cache[manifest_path] = manifest
        raw_approval = manifest["approvals"].get(normalized)
        approval = raw_approval if isinstance(raw_approval, dict) else None
    except TrainingReadinessError:
        codes.append("approval_metadata_invalid")
        reasons.append("Training approval metadata is invalid.")

    current_class_digest = class_map_digest(class_labels)
    count = int(content.get("annotation_count", 0) or 0) if content else 0
    if content:
        if content.get("class_map_digest") != current_class_digest:
            codes.append("class_map_changed_since_save")
            reasons.append("The class map changed after this image was saved.")
        if content.get("invalid_labels"):
            codes.append("unresolved_labels")
            reasons.append("Saved labels do not all resolve through the current class map.")
        if count > 0 and bool(content.get("has_unresolved_review")):
            codes.append("review_incomplete")
            reasons.append("Annotation review is incomplete.")

    approval_state = str(approval.get("state")) if approval else None
    if approval is None and "approval_metadata_invalid" not in codes:
        codes.append("approval_required")
        reasons.append("Explicit training approval is required.")
    elif approval:
        if approval_state not in APPROVAL_STATES:
            codes.append("approval_state_invalid")
            reasons.append("The stored training approval state is invalid.")
        if content and approval.get("annotation_digest") != content.get("annotation_digest"):
            codes.append("annotations_changed")
            reasons.append("Annotations changed after approval.")
        if approval.get("class_map_digest") != current_class_digest:
            codes.append("class_map_changed_since_approval")
            reasons.append("The class map changed after approval.")
        if approval_state == CONFIRMED_EMPTY and count != 0:
            codes.append("confirmed_empty_mismatch")
            reasons.append("Confirmed-empty approval no longer matches saved annotations.")
        if approval_state == APPROVED_FOR_TRAINING and count <= 0:
            codes.append("approval_requires_annotations")
            reasons.append("Approved training data must contain annotations.")

    eligible = not codes
    confirmed_empty = eligible and approval_state == CONFIRMED_EMPTY
    can_approve = bool(
        content
        and count > 0
        and not content.get("invalid_labels")
        and not content.get("has_unresolved_review")
        and content.get("class_map_digest") == current_class_digest
    )
    can_confirm_empty = bool(
        content
        and count == 0
        and content.get("class_map_digest") == current_class_digest
    )
    state = (
        "eligible"
        if eligible
        else "invalidated"
        if approval is not None
        else "ineligible"
    )
    representations: list[str] = []
    if int(content.get("box_count", 0) or 0) if content else 0:
        representations.append("boxes")
    if int(content.get("polygon_count", 0) or 0) if content else 0:
        representations.append("polygons")
    if confirmed_empty:
        representations.append("confirmed_empty")
    return ReadinessItem(
        image_id=image_id,
        stable_id=stable_image_id(normalized),
        rel_path=normalized,
        source_domain=APP_OUTPUT,
        state=state,
        eligible=eligible,
        selectable=eligible,
        approval_state=approval_state,
        annotation_count=count,
        class_count=int(content.get("class_count", 0) or 0) if content else 0,
        representations=tuple(representations),
        confirmed_empty=confirmed_empty,
        can_approve=can_approve,
        can_confirm_empty=can_confirm_empty,
        reason_codes=tuple(codes),
        reasons=tuple(reasons),
    )


def build_app_readiness_item(
    dataset_root: Path,
    image_id: int,
    rel_path: str,
    class_labels: Sequence[str],
) -> ReadinessItem:
    """Build one app-domain item for an approval mutation response."""
    return _item(Path(dataset_root), image_id, rel_path, class_labels)


def stable_image_id(rel_path: str) -> str:
    """Return a path-independent stable ID for one normalized dataset image."""
    normalized = normalize_rel_path(rel_path)
    return f"image_{hashlib.sha256(normalized.encode('utf-8')).hexdigest()}"


def _polygon_area(values: Sequence[float]) -> float:
    points = list(zip(values[0::2], values[1::2]))
    return abs(
        sum(
            (x1 * y2) - (x2 * y1)
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
    ) / 2.0


def _validate_yolo_source(
    path: Path,
    *,
    width: int,
    height: int,
    class_labels: Sequence[str],
) -> tuple[set[str], int, set[str], list[str], list[str]]:
    representations: set[str] = set()
    labels: set[str] = set()
    codes: list[str] = []
    reasons: list[str] = []
    instances = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeError):
        return representations, 0, labels, ["annotation_unreadable"], [
            "Source annotation is unreadable."
        ]
    for line in lines:
        payload = line.split("#", 1)[0].strip()
        if not payload:
            continue
        parts = payload.split()
        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except (ValueError, IndexError):
            codes.append("invalid_geometry")
            continue
        if class_id < 0 or class_id >= len(class_labels) or not str(
            class_labels[class_id] or ""
        ).strip():
            codes.append("unresolved_source_label")
        else:
            labels.add(str(class_labels[class_id]).strip())
        if not values or not all(math.isfinite(value) for value in values):
            codes.append("invalid_geometry")
            continue
        if len(values) == 4:
            x, y, box_width, box_height = values
            if (
                width <= 0
                or height <= 0
                or not (0 <= x <= 1 and 0 <= y <= 1)
                or box_width <= 0
                or box_height <= 0
                or x - box_width / 2 < 0
                or y - box_height / 2 < 0
                or x + box_width / 2 > 1
                or y + box_height / 2 > 1
            ):
                codes.append("invalid_geometry")
                continue
            representations.add("boxes")
            instances += 1
        elif len(values) >= 6 and len(values) % 2 == 0:
            if (
                width <= 0
                or height <= 0
                or any(value < 0 or value > 1 for value in values)
                or _polygon_area(values) <= 0
            ):
                codes.append("invalid_geometry")
                continue
            representations.add("polygons")
            instances += 1
        else:
            codes.append("invalid_geometry")
    if "invalid_geometry" in codes:
        reasons.append("Source annotation geometry is invalid.")
    if "unresolved_source_label" in codes:
        reasons.append("Source label cannot be resolved through the dataset class map.")
    return representations, instances, labels, list(dict.fromkeys(codes)), reasons


def _coco_target_ids(
    payload: Mapping[str, Any],
    rel_path: str,
    duplicate_basenames: set[str],
) -> tuple[set[Any], bool]:
    normalized = normalize_rel_path(rel_path)
    basename = Path(normalized).name
    exact = {
        image.get("id")
        for image in payload.get("images", [])
        if isinstance(image, Mapping)
        and str(image.get("file_name", "")).replace("\\", "/").strip("/") == normalized
    }
    if exact:
        return exact, len(exact) != 1
    matches = {
        image.get("id")
        for image in payload.get("images", [])
        if isinstance(image, Mapping)
        and Path(str(image.get("file_name", "")).replace("\\", "/")).name == basename
    }
    return matches, basename.casefold() in duplicate_basenames or len(matches) != 1


def _validate_coco_source(
    path: Path,
    *,
    rel_path: str,
    width: int,
    height: int,
    class_labels: Sequence[str],
    duplicate_basenames: set[str],
) -> tuple[set[str], int, set[str], list[str], list[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return set(), 0, set(), ["annotation_unreadable"], [
            "Source annotation is unreadable."
        ]
    if not isinstance(payload, Mapping):
        return set(), 0, set(), ["unsupported_source_format"], [
            "Source annotation format is unsupported."
        ]
    target_ids, ambiguous = _coco_target_ids(payload, rel_path, duplicate_basenames)
    codes = ["ambiguous_image_association"] if ambiguous else []
    reasons = (
        ["Source annotation cannot be mapped unambiguously to this image."]
        if ambiguous
        else []
    )
    categories = {
        category.get("id"): str(category.get("name", "")).strip()
        for category in payload.get("categories", [])
        if isinstance(category, Mapping)
    }
    allowed = {str(label).strip() for label in class_labels if str(label).strip()}
    representations: set[str] = set()
    labels: set[str] = set()
    instances = 0
    for annotation in payload.get("annotations", []):
        if not isinstance(annotation, Mapping) or annotation.get("image_id") not in target_ids:
            continue
        label = categories.get(annotation.get("category_id"), "")
        if not label or label not in allowed:
            codes.append("unresolved_source_label")
        else:
            labels.add(label)
        valid_instance = False
        bbox = annotation.get("bbox")
        if isinstance(bbox, list) and len(bbox) >= 4:
            try:
                x, y, box_width, box_height = (float(v) for v in bbox[:4])
                valid = (
                    all(math.isfinite(v) for v in (x, y, box_width, box_height))
                    and x >= 0
                    and y >= 0
                    and box_width > 0
                    and box_height > 0
                    and x + box_width <= width
                    and y + box_height <= height
                )
            except (TypeError, ValueError):
                valid = False
            if valid:
                representations.add("boxes")
                valid_instance = True
            else:
                codes.append("invalid_geometry")
        segmentation = annotation.get("segmentation")
        if isinstance(segmentation, list) and segmentation:
            valid_segments = True
            for polygon in segmentation:
                if not isinstance(polygon, list):
                    valid_segments = False
                    break
                try:
                    values = [float(value) for value in polygon]
                except (TypeError, ValueError):
                    valid_segments = False
                    break
                if (
                    len(values) < 6
                    or len(values) % 2
                    or not all(math.isfinite(value) for value in values)
                    or any(
                        value < 0 or value > (width if index % 2 == 0 else height)
                        for index, value in enumerate(values)
                    )
                    or _polygon_area(values) <= 0
                ):
                    valid_segments = False
                    break
            if valid_segments:
                representations.add("polygons")
                valid_instance = True
            else:
                codes.append("invalid_geometry")
        elif isinstance(segmentation, Mapping) and segmentation:
            codes.append("unsupported_source_geometry")
        if valid_instance:
            instances += 1
    if "invalid_geometry" in codes:
        reasons.append("Source annotation geometry is invalid.")
    if "unsupported_source_geometry" in codes:
        reasons.append("This source geometry encoding is not supported by the application.")
    if "unresolved_source_label" in codes:
        reasons.append("Source label cannot be resolved through the dataset class map.")
    return representations, instances, labels, list(dict.fromkeys(codes)), reasons


def _validate_voc_source(
    path: Path,
    *,
    width: int,
    height: int,
    class_labels: Sequence[str],
) -> tuple[set[str], int, set[str], list[str], list[str]]:
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return set(), 0, set(), ["annotation_unreadable"], [
            "Source annotation is unreadable."
        ]
    allowed = {str(label).strip() for label in class_labels if str(label).strip()}
    representations: set[str] = set()
    labels: set[str] = set()
    codes: list[str] = []
    instances = 0
    for obj in root.findall("object"):
        label = str(obj.findtext("name") or "").strip()
        if not label or label not in allowed:
            codes.append("unresolved_source_label")
        else:
            labels.add(label)
        box = obj.find("bndbox")
        try:
            xmin = float(box.findtext("xmin")) if box is not None else math.nan
            ymin = float(box.findtext("ymin")) if box is not None else math.nan
            xmax = float(box.findtext("xmax")) if box is not None else math.nan
            ymax = float(box.findtext("ymax")) if box is not None else math.nan
            valid = (
                all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax))
                and 0 <= xmin < xmax <= width
                and 0 <= ymin < ymax <= height
            )
        except (TypeError, ValueError):
            valid = False
        if valid:
            representations.add("boxes")
            instances += 1
        else:
            codes.append("invalid_geometry")
    reasons: list[str] = []
    if "invalid_geometry" in codes:
        reasons.append("Source annotation geometry is invalid.")
    if "unresolved_source_label" in codes:
        reasons.append("Source label cannot be resolved through the dataset class map.")
    return representations, instances, labels, list(dict.fromkeys(codes)), reasons


def _validate_mask_source(
    path: Path, *, width: int, height: int
) -> tuple[set[str], int, set[str], list[str], list[str]]:
    try:
        with Image.open(path) as mask:
            mask.verify()
        with Image.open(path) as mask:
            size = mask.size
    except (OSError, ValueError):
        return set(), 0, set(), ["annotation_unreadable"], [
            "Source mask is unreadable."
        ]
    if size != (width, height):
        return set(), 0, set(), ["invalid_geometry"], [
            "Source mask dimensions do not match the image."
        ]
    return {"masks"}, 1, set(), [], []


def _source_item(
    dataset_root: Path,
    image_id: int,
    rel_path: str,
    class_labels: Sequence[str],
    *,
    duplicate_basenames: set[str],
    directory_cache: dict[str, frozenset[str]],
    confirmed_empty_paths: set[str] | None = None,
) -> ReadinessItem | None:
    normalized = normalize_rel_path(rel_path)
    image_path = dataset_root / Path(normalized)
    authoritative_empty = normalized in (confirmed_empty_paths or set())
    files = find_source_annotation_files(
        normalized, str(dataset_root), directory_cache=directory_cache
    )
    if not files and authoritative_empty:
        # Empty YOLO files are deliberately invisible to generic source
        # discovery because they normally mean "no annotation". Human Loop
        # negatives are different: the frozen manifest explicitly certifies
        # this image as a supervised hard negative, so resolve only its exact
        # sibling label file and keep all other empty labels ineligible.
        label_dir = Path(image_annotation_dir(str(dataset_root), normalized, "labels"))
        label_path = label_dir / f"{Path(normalized).stem}.txt"
        if label_path.is_file():
            try:
                meaningful = [
                    line.split("#", 1)[0].strip()
                    for line in label_path.read_text(encoding="utf-8", errors="strict").splitlines()
                    if line.split("#", 1)[0].strip()
                ]
            except (OSError, UnicodeError):
                meaningful = ["unreadable"]
            if not meaningful:
                files = {"YOLO_EMPTY": (str(label_path), "labels")}
    if not files:
        return None
    try:
        with Image.open(image_path) as image:
            width, height = image.size
            image.verify()
    except (OSError, ValueError):
        width, height = 0, 0
    codes: list[str] = []
    reasons: list[str] = []
    if width <= 0 or height <= 0:
        codes.append("image_unreadable")
        reasons.append("The image is missing or unreadable.")
    representations: set[str] = set()
    labels: set[str] = set()
    instances = 0
    processed_paths: set[tuple[str, str]] = set()
    for format_name in sorted(files):
        raw_path = Path(files[format_name][0])
        family = (
            "yolo"
            if format_name.startswith("YOLO_")
            else "coco"
            if format_name.startswith("COCO")
            else "voc"
            if format_name == "VOC"
            else "mask"
        )
        key = (str(raw_path), family)
        if key in processed_paths:
            continue
        processed_paths.add(key)
        if family == "yolo":
            result = _validate_yolo_source(
                raw_path, width=width, height=height, class_labels=class_labels
            )
        elif family == "coco":
            result = _validate_coco_source(
                raw_path,
                rel_path=normalized,
                width=width,
                height=height,
                class_labels=class_labels,
                duplicate_basenames=duplicate_basenames,
            )
        elif family == "voc":
            result = _validate_voc_source(
                raw_path, width=width, height=height, class_labels=class_labels
            )
        else:
            result = _validate_mask_source(raw_path, width=width, height=height)
        next_representations, next_instances, next_labels, next_codes, next_reasons = result
        representations.update(next_representations)
        instances += next_instances
        labels.update(next_labels)
        codes.extend(next_codes)
        reasons.extend(next_reasons)
    if authoritative_empty:
        if representations or instances:
            codes.append("confirmed_empty_mismatch")
            reasons.append(
                "Frozen Human Loop metadata marks this image as a negative example, "
                "but its source label contains training geometry."
            )
            blocking = True
        elif codes:
            blocking = True
        else:
            # Empty source labels are training evidence only when a trusted
            # dataset-local frozen manifest explicitly declares the image as a
            # Human Loop negative. Arbitrary empty label files remain ineligible.
            representations.add("confirmed_empty")
            blocking = False
    else:
        blocking = bool(codes) or not representations
        if not representations and "unsupported_source_format" not in codes:
            codes.append("no_valid_source_representation")
            reasons.append("No valid supported source representation was found.")
            blocking = True
    distinct_families = {key[1] for key in processed_paths}
    warning = len(distinct_families) > 1 and not blocking
    if warning:
        codes.append("multiple_source_formats")
        reasons.append("Multiple source formats are available; final representation choice is deferred.")
    state = "ineligible" if blocking else "selectable_with_warning" if warning else "selectable"
    return ReadinessItem(
        image_id=image_id,
        stable_id=stable_image_id(normalized),
        rel_path=normalized,
        source_domain=SOURCE_DATASET,
        state=state,
        eligible=not blocking,
        selectable=not blocking,
        approval_state=None,
        annotation_count=instances,
        class_count=len(labels),
        representations=tuple(
            value for value in REPRESENTATION_ORDER if value in representations
        ),
        confirmed_empty=authoritative_empty and not blocking,
        can_approve=False,
        can_confirm_empty=False,
        reason_codes=tuple(dict.fromkeys(codes)),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def build_readiness_report(
    dataset_root: Path | None,
    images: Sequence[str],
    class_labels: Sequence[str],
    *,
    annotation_source: str = APP_OUTPUT,
    page: int = 1,
    page_size: int = 50,
) -> ReadinessReport:
    if annotation_source not in ANNOTATION_SOURCES:
        raise TrainingReadinessError("Annotation source is invalid.")
    if page < 1 or page_size < 1:
        raise TrainingReadinessError("Readiness pagination is invalid.")
    if dataset_root is None:
        return ReadinessReport(
            schema_version=TRAINING_READINESS_SCHEMA_VERSION,
            dataset_loaded=False,
            annotation_source=annotation_source,
            class_map_digest=None,
            total_images=0,
            candidate_images=0,
            annotated_images=0,
            approved_images=0,
            approvable_images=0,
            revokable_images=0,
            eligible_images=0,
            warning_images=0,
            stale_approval_images=0,
            confirmed_empty_images=0,
            ineligible_images=0,
            representation_counts={value: 0 for value in REPRESENTATION_ORDER},
            ordering={
                "key": "normalized_relative_path",
                "direction": "ascending",
                "version": READINESS_ORDERING_VERSION,
            },
            page=page,
            page_size=page_size,
            total_pages=0,
            items=(),
        )
    root = Path(dataset_root)
    ordered = sorted(
        enumerate(images),
        key=lambda pair: normalize_rel_path(pair[1]).casefold(),
    )
    if annotation_source == APP_OUTPUT:
        approval_cache: dict[Path, dict[str, Any]] = {}
        all_items = [
            _item(
                root,
                image_id,
                rel_path,
                class_labels,
                approval_cache=approval_cache,
            )
            for image_id, rel_path in ordered
        ]
        # Empty saved records without approval are not meaningful app work.
        items = [
            item
            for item in all_items
            if item.annotation_count > 0
            or item.approval_state is not None
            or "content_metadata_invalid" in item.reason_codes
            or "approval_metadata_invalid" in item.reason_codes
        ]
    else:
        basenames: dict[str, int] = {}
        for _, rel_path in ordered:
            key = Path(normalize_rel_path(rel_path)).name.casefold()
            basenames[key] = basenames.get(key, 0) + 1
        duplicate_basenames = {key for key, count in basenames.items() if count > 1}
        directory_cache: dict[str, frozenset[str]] = {}
        frozen_manifest = discover_frozen_split_manifest(root, list(images))
        confirmed_empty_paths = (
            set(frozen_manifest.confirmed_empty)
            if frozen_manifest is not None
            else set()
        )
        items = [
            item
            for image_id, rel_path in ordered
            if (
                item := _source_item(
                    root,
                    image_id,
                    rel_path,
                    class_labels,
                    duplicate_basenames=duplicate_basenames,
                    directory_cache=directory_cache,
                    confirmed_empty_paths=confirmed_empty_paths,
                )
            )
            is not None
        ]
    eligible = sum(1 for item in items if item.selectable)
    approvable = (
        sum(
            1
            for item in items
            if item.can_approve
            and not (
                item.selectable
                and item.approval_state == APPROVED_FOR_TRAINING
            )
        )
        if annotation_source == APP_OUTPUT
        else 0
    )
    revokable = (
        sum(1 for item in items if item.approval_state is not None)
        if annotation_source == APP_OUTPUT
        else 0
    )
    confirmed_empty = sum(1 for item in items if item.confirmed_empty)
    warnings = sum(1 for item in items if item.state == "selectable_with_warning")
    stale = sum(1 for item in items if item.state == "invalidated")
    approved = sum(
        1 for item in items if item.approval_state == APPROVED_FOR_TRAINING
    )
    representation_counts = {
        value: sum(1 for item in items if value in item.representations)
        for value in REPRESENTATION_ORDER
    }
    total_pages = math.ceil(len(items) / page_size) if items else 0
    start = (page - 1) * page_size
    page_items = tuple(items[start : start + page_size])
    return ReadinessReport(
        schema_version=TRAINING_READINESS_SCHEMA_VERSION,
        dataset_loaded=True,
        annotation_source=annotation_source,
        class_map_digest=class_map_digest(class_labels),
        total_images=len(images),
        candidate_images=len(items),
        annotated_images=sum(
            1 for item in items if item.annotation_count > 0 and not item.confirmed_empty
        ),
        approved_images=approved,
        approvable_images=approvable,
        revokable_images=revokable,
        eligible_images=eligible,
        warning_images=warnings,
        stale_approval_images=stale,
        confirmed_empty_images=confirmed_empty,
        ineligible_images=len(items) - eligible,
        representation_counts=representation_counts,
        ordering={
            "key": "normalized_relative_path",
            "direction": "ascending",
            "version": READINESS_ORDERING_VERSION,
        },
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=page_items,
    )

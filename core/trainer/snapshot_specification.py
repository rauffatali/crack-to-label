"""Deterministic, side-effect-free split and snapshot specification planning.

This module describes what a future immutable snapshot must contain.  It does
not create a directory, copy data, emit framework-native files, load a model,
launch a process, or persist a run.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

from core.io.data_loader import (
    find_output_annotation_files,
    find_source_annotation_files,
)
from core.io.utils import DatasetImageLayout, dataset_path_context

from .checkpoints import (
    BaseCheckpointReference,
    validate_base_checkpoint_reference,
)
from .planning import (
    COMPATIBLE,
    COMPATIBLE_WITH_WARNING,
    CONFIRMED_EMPTY,
    DERIVED_FROM_POLYGON,
    EXPLICIT_BOX,
    CandidateCompatibility,
    TrainingPlanningError,
    evaluate_candidate,
)
from .readiness import (
    APP_OUTPUT,
    SOURCE_DATASET,
    ReadinessItem,
    build_readiness_report,
    load_approval_manifest,
    load_content_record,
    normalize_rel_path,
)
from models.train.ultralytics import (
    ADAPTER_ID,
    FAMILY_ID,
    ParameterValidationError,
    UltralyticsYoloDetectionAdapter,
)


SNAPSHOT_SPECIFICATION_SCHEMA_VERSION = 1
SPLIT_POLICY_VERSION = 1
CONVERSION_POLICY_VERSION = 1
CLASS_MAP_ORDERING_POLICY = "application_class_id_ascending_v1"
CANONICAL_SERIALIZATION = "utf8-json-sort-keys-compact-v1"
GENERATED_SPLIT = "generated_deterministic"
RESPECT_EXISTING_SPLIT = "respect_existing"
SPLIT_POLICIES = {GENERATED_SPLIT, RESPECT_EXISTING_SPLIT}
SNAPSHOT_ROOT_POLICY_ID = "app_managed_training_data_v1"
MAX_MEMBERSHIP_PREVIEW = 500
MIN_VALIDATION_INSTANCES_WARNING = 2


class SnapshotPlanningError(ValueError):
    """A snapshot planning request cannot produce a safe specification."""

    def __init__(
        self,
        message: str,
        *,
        preflight: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.preflight = dict(preflight or {})


def candidate_preflight_summary(
    candidates: Sequence["PlanningCandidate"],
    exclusions: Sequence[tuple[str, str]],
    eligible: Sequence["PlanningCandidate"],
    *,
    preview_limit: int = 100,
) -> dict[str, Any]:
    """Expose bounded, actionable exclusion counts without re-hashing candidates."""
    by_id = {candidate.stable_id: candidate for candidate in candidates}
    reason_counts = Counter(reason for _, reason in exclusions)
    preview = []
    for stable_id, reason in exclusions[: max(0, preview_limit)]:
        candidate = by_id.get(stable_id)
        preview.append(
            {
                "stable_id": stable_id,
                "rel_path": candidate.rel_path if candidate else None,
                "original_split": candidate.original_split if candidate else None,
                "reason_code": reason,
            }
        )
    return {
        "selected_images": len(candidates),
        "compatible_images": len(candidates),
        "usable_images": len(eligible),
        "excluded_images": len(exclusions),
        "test_split_excluded": int(reason_counts.get("TEST_SPLIT_EXCLUDED", 0)),
        "duplicate_content_excluded": int(
            reason_counts.get("DUPLICATE_IMAGE_CONTENT", 0)
        ),
        "exclusion_preview": preview,
        "exclusion_preview_truncated": len(exclusions) > len(preview),
    }


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_digest(value: Any) -> str:
    payload = json.dumps(
        _json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _sha256_file(path: Path, cache: dict[tuple[str, int, int], str]) -> str:
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    if key in cache:
        return cache[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    result = f"sha256:{digest.hexdigest()}"
    cache[key] = result
    return result


@dataclass(frozen=True)
class FrozenClassMapItem:
    training_index: int
    application_class_id: int
    name: str
    normalized_name: str
    source_label_identity: str


@dataclass(frozen=True)
class FrozenMapping:
    """Recursively immutable mapping storage for frozen specification fields."""

    items: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class PlanningCandidate:
    stable_id: str
    rel_path: str
    original_split: str | None
    provenance: str
    class_instance_counts: tuple[tuple[str, int], ...]
    image_size_bytes: int
    annotation_size_bytes: int
    image_content_digest: str
    annotation_digest: str
    readiness_digest: str
    approval_digest: str | None
    image_content_duplicate_of: str | None = None

    @property
    def classes(self) -> frozenset[str]:
        return frozenset(name for name, count in self.class_instance_counts if count > 0)

    @property
    def confirmed_empty(self) -> bool:
        return self.provenance == CONFIRMED_EMPTY


@dataclass(frozen=True)
class SplitMembership:
    stable_id: str
    original_split: str | None
    planned_split: str
    membership_source: str
    provenance: str | None
    exclusion_reason_code: str | None = None


@dataclass(frozen=True)
class SnapshotSpecification:
    """Immutable value object; nested semantic collections are tuples."""

    schema_version: int
    specification_id: str
    draft_digest: str
    dataset_id: str
    model_family_id: str
    training_adapter_id: str
    annotation_source: str
    selected_candidate_ids: tuple[str, ...]
    included_candidate_ids: tuple[str, ...]
    excluded_candidates: tuple[tuple[str, str], ...]
    split_policy: tuple[tuple[str, Any], ...]
    train_candidate_ids: tuple[str, ...]
    validation_candidate_ids: tuple[str, ...]
    class_map: tuple[FrozenClassMapItem, ...]
    parameters: tuple[tuple[str, Any], ...]
    representation_summary: tuple[tuple[str, int], ...]
    conversion_policy: tuple[tuple[str, Any], ...]
    base_checkpoint_reference: BaseCheckpointReference
    estimated_storage: tuple[tuple[str, Any], ...]
    snapshot_root: tuple[tuple[str, Any], ...]
    integrity: tuple[tuple[str, Any], ...]
    state: str
    warnings: tuple[tuple[str, str], ...]
    blocking_reasons: tuple[tuple[str, str], ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            field.name: _deep_thaw(getattr(self, field.name))
            for field in fields(self)
        }


def detect_original_split(rel_path: str) -> str | None:
    """Use the repository split-aware path model, never substring matching."""
    context = dataset_path_context(normalize_rel_path(rel_path))
    if context.layout is DatasetImageLayout.UNSPLIT:
        return None
    split = context.split.casefold()
    return "validation" if split in {"val", "validation"} else split


def freeze_class_map(
    class_labels: Sequence[str],
) -> tuple[tuple[FrozenClassMapItem, ...], str]:
    items: list[FrozenClassMapItem] = []
    seen_names: set[str] = set()
    for class_id, raw in enumerate(class_labels):
        name = str(raw or "").strip()
        normalized = name.casefold()
        if not name:
            raise SnapshotPlanningError(f"Class ID {class_id} has a blank name.")
        if normalized in seen_names:
            raise SnapshotPlanningError(f"Class name {name!r} is duplicated.")
        seen_names.add(normalized)
        items.append(
            FrozenClassMapItem(
                training_index=len(items),
                application_class_id=class_id,
                name=name,
                normalized_name=normalized,
                source_label_identity=f"application_class:{class_id}",
            )
        )
    if not items:
        raise SnapshotPlanningError("The class map is empty.")
    frozen = tuple(items)
    digest = canonical_digest(
        {
            "ordering_policy": CLASS_MAP_ORDERING_POLICY,
            "items": [asdict(item) for item in frozen],
        }
    )
    return frozen, digest


def draft_digest(
    *,
    family_id: str,
    adapter_id: str,
    annotation_source: str,
    selected_candidate_ids: Sequence[str],
    compatibility: Sequence[CandidateCompatibility | Mapping[str, Any]],
    class_map_digest: str,
    parameters: Mapping[str, Any],
) -> str:
    statuses = []
    for item in compatibility:
        value = asdict(item) if is_dataclass(item) else dict(item)
        statuses.append(
            {
                "stable_id": value["stable_id"],
                "status": value["status"],
                "provenance": value.get("provenance"),
                "proposed_box_count": value.get("proposed_box_count", 0),
                "reason_codes": sorted(value.get("reason_codes", ())),
            }
        )
    return canonical_digest(
        {
            "draft_schema_version": 1,
            "family_id": family_id,
            "adapter_id": adapter_id,
            "adapter_parameter_schema_version": 1,
            "conversion_policy_version": CONVERSION_POLICY_VERSION,
            "annotation_source": annotation_source,
            "selected_candidate_ids": sorted(str(value) for value in selected_candidate_ids),
            "compatibility": sorted(statuses, key=lambda item: item["stable_id"]),
            "class_map_digest": class_map_digest,
            "parameters": dict(parameters),
        }
    )


def _annotation_files(
    dataset_root: Path, rel_path: str, annotation_source: str
) -> dict[str, tuple[str, str]]:
    if annotation_source == APP_OUTPUT:
        return find_output_annotation_files(rel_path, str(dataset_root))
    return find_source_annotation_files(rel_path, str(dataset_root))


def _chosen_annotation_path(
    files: Mapping[str, tuple[str, str]], provenance: str
) -> tuple[str | None, Path | None]:
    keys = (
        ("YOLO_BBOX", "VOC", "COCO")
        if provenance == EXPLICIT_BOX
        else ("YOLO_SEG", "COCO_SEG")
    )
    for key in keys:
        value = files.get(key)
        if value:
            return key, Path(value[0])
    return None, None


def _yolo_class_counts(path: Path, class_labels: Sequence[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        payload = line.split("#", 1)[0].strip()
        if not payload:
            continue
        parts = payload.split()
        class_id = int(parts[0])
        if 0 <= class_id < len(class_labels):
            name = str(class_labels[class_id] or "").strip()
            if name:
                counts[name] += 1
    return counts


def _voc_class_counts(path: Path, class_labels: Sequence[str]) -> Counter[str]:
    allowed = {str(value or "").strip() for value in class_labels}
    counts: Counter[str] = Counter()
    root = ET.parse(path).getroot()
    for obj in root.findall("object"):
        name = str(obj.findtext("name") or "").strip()
        if name in allowed:
            counts[name] += 1
    return counts


def _coco_class_counts(
    path: Path, rel_path: str, class_labels: Sequence[str]
) -> Counter[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    normalized = normalize_rel_path(rel_path)
    basename = Path(normalized).name
    images = [item for item in payload.get("images", []) if isinstance(item, Mapping)]
    exact = {
        item.get("id")
        for item in images
        if str(item.get("file_name", "")).replace("\\", "/").strip("/") == normalized
    }
    target_ids = exact or {
        item.get("id")
        for item in images
        if Path(str(item.get("file_name", "")).replace("\\", "/")).name == basename
    }
    categories = {
        item.get("id"): str(item.get("name", "")).strip()
        for item in payload.get("categories", [])
        if isinstance(item, Mapping)
    }
    allowed = {str(value or "").strip() for value in class_labels}
    counts: Counter[str] = Counter()
    for annotation in payload.get("annotations", []):
        if not isinstance(annotation, Mapping) or annotation.get("image_id") not in target_ids:
            continue
        name = categories.get(annotation.get("category_id"), "")
        if name in allowed:
            counts[name] += 1
    return counts


def _class_counts(
    *,
    annotation_source: str,
    dataset_root: Path,
    rel_path: str,
    class_labels: Sequence[str],
    provenance: str,
    annotation_key: str | None,
    annotation_path: Path | None,
) -> Counter[str]:
    if provenance == CONFIRMED_EMPTY:
        return Counter()
    if annotation_source == APP_OUTPUT:
        content = load_content_record(dataset_root, rel_path) or {}
        stored = content.get("class_instance_counts")
        if isinstance(stored, Mapping):
            allowed = {str(label or "").strip() for label in class_labels}
            return Counter(
                {
                    str(name): max(0, int(count))
                    for name, count in stored.items()
                    if str(name) in allowed and int(count) > 0
                }
            )
    if annotation_path is None or annotation_key is None:
        return Counter()
    if annotation_key.startswith("YOLO"):
        return _yolo_class_counts(annotation_path, class_labels)
    if annotation_key == "VOC":
        return _voc_class_counts(annotation_path, class_labels)
    if annotation_key.startswith("COCO"):
        return _coco_class_counts(annotation_path, rel_path, class_labels)
    return Counter()


def _readiness_digest(item: ReadinessItem) -> str:
    return canonical_digest(
        {
            "stable_id": item.stable_id,
            "source_domain": item.source_domain,
            "state": item.state,
            "selectable": item.selectable,
            "approval_state": item.approval_state,
            "annotation_count": item.annotation_count,
            "class_count": item.class_count,
            "representations": item.representations,
            "confirmed_empty": item.confirmed_empty,
            "reason_codes": item.reason_codes,
        }
    )


def _approval_digest(
    dataset_root: Path, item: ReadinessItem, annotation_source: str
) -> str | None:
    if annotation_source != APP_OUTPUT:
        return None
    manifest = load_approval_manifest(dataset_root, item.rel_path)
    record = manifest.get("approvals", {}).get(normalize_rel_path(item.rel_path))
    return canonical_digest(record) if isinstance(record, Mapping) else None


def _planning_candidate(
    *,
    dataset_root: Path,
    class_labels: Sequence[str],
    annotation_source: str,
    item: ReadinessItem,
    compatibility: CandidateCompatibility,
    file_hash_cache: dict[tuple[str, int, int], str],
) -> PlanningCandidate:
    image_path = (dataset_root / Path(normalize_rel_path(item.rel_path))).resolve()
    root = dataset_root.resolve()
    try:
        image_path.relative_to(root)
    except ValueError as exc:
        raise SnapshotPlanningError("A selected image escapes the dataset root.") from exc
    if not image_path.is_file():
        raise SnapshotPlanningError("A selected image is missing.")
    files = _annotation_files(dataset_root, item.rel_path, annotation_source)
    annotation_key, annotation_path = _chosen_annotation_path(
        files, str(compatibility.provenance)
    )
    content = (
        load_content_record(dataset_root, item.rel_path)
        if annotation_source == APP_OUTPUT
        else None
    )
    if compatibility.provenance != CONFIRMED_EMPTY and annotation_path is None:
        raise SnapshotPlanningError(
            f"Candidate {item.stable_id} has no deterministic source annotation."
        )
    counts = _class_counts(
        annotation_source=annotation_source,
        dataset_root=dataset_root,
        rel_path=item.rel_path,
        class_labels=class_labels,
        provenance=str(compatibility.provenance),
        annotation_key=annotation_key,
        annotation_path=annotation_path,
    )
    annotation_size = annotation_path.stat().st_size if annotation_path else 0
    if content and content.get("annotation_digest"):
        annotation_hash = f"sha256:{str(content['annotation_digest']).removeprefix('sha256:')}"
    elif annotation_path:
        annotation_hash = _sha256_file(annotation_path, file_hash_cache)
    else:
        annotation_hash = canonical_digest(
            {"stable_id": item.stable_id, "confirmed_empty": True}
        )
    return PlanningCandidate(
        stable_id=item.stable_id,
        rel_path=normalize_rel_path(item.rel_path),
        original_split=detect_original_split(item.rel_path),
        provenance=str(compatibility.provenance),
        class_instance_counts=tuple(sorted(counts.items())),
        image_size_bytes=image_path.stat().st_size,
        annotation_size_bytes=annotation_size,
        image_content_digest=_sha256_file(image_path, file_hash_cache),
        annotation_digest=annotation_hash,
        readiness_digest=_readiness_digest(item),
        approval_digest=_approval_digest(dataset_root, item, annotation_source),
    )


def _stable_rank(candidate: PlanningCandidate, seed: int) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "split_policy_version": SPLIT_POLICY_VERSION,
                "seed": seed,
                "stable_id": candidate.stable_id,
                "class_instance_counts": candidate.class_instance_counts,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _validation_target(total: int, validation_percent: int) -> int:
    if total < 2:
        return 0
    return min(total - 1, max(1, int(math.floor(total * validation_percent / 100 + 0.5))))


def _generated_split(
    candidates: Sequence[PlanningCandidate],
    *,
    seed: int,
    validation_percent: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Bounded deterministic class-aware multilabel split.

    Rare class coverage is selected first while retaining at least one
    training image for every class where possible.  Confirmed-empty negatives
    are then assigned proportionally with a validation-majority guard, and the
    quota is filled by a seed-bound SHA-256 rank.
    """
    ordered = tuple(sorted(candidates, key=lambda item: item.stable_id))
    target = _validation_target(len(ordered), validation_percent)
    if target == 0:
        return tuple(item.stable_id for item in ordered), ()
    by_id = {item.stable_id: item for item in ordered}
    ranking = {
        item.stable_id: _stable_rank(item, seed)
        for item in ordered
    }
    class_images: dict[str, set[str]] = defaultdict(set)
    for item in ordered:
        for class_name in item.classes:
            class_images[class_name].add(item.stable_id)
    validation: set[str] = set()

    for class_name in sorted(class_images, key=lambda name: (len(class_images[name]), name)):
        present = class_images[class_name]
        if len(present) < 2 or validation.intersection(present) or len(validation) >= target:
            continue
        options = [
            stable_id
            for stable_id in present
            if stable_id not in validation
            and any(other != stable_id for other in present - validation)
        ]
        if not options:
            continue
        options.sort(
            key=lambda stable_id: (
                -len(by_id[stable_id].classes),
                ranking[stable_id],
                stable_id,
            )
        )
        validation.add(options[0])

    negatives = [item for item in ordered if item.confirmed_empty]
    desired_negative = int(
        math.floor(len(negatives) * target / max(1, len(ordered)) + 0.5)
    )
    if negatives and len(negatives) >= 2:
        desired_negative = min(desired_negative, len(negatives) - 1)
    if any(not item.confirmed_empty for item in ordered):
        desired_negative = min(desired_negative, target // 2)
    current_negative = sum(by_id[value].confirmed_empty for value in validation)
    negative_options = sorted(
        (
            item.stable_id
            for item in negatives
            if item.stable_id not in validation
        ),
        key=lambda stable_id: (ranking[stable_id], stable_id),
    )
    for stable_id in negative_options[: max(0, desired_negative - current_negative)]:
        if len(validation) < target:
            validation.add(stable_id)

    fill = sorted(
        (item.stable_id for item in ordered if item.stable_id not in validation),
        key=lambda stable_id: (ranking[stable_id], stable_id),
    )
    for stable_id in fill:
        if len(validation) >= target:
            break
        candidate = by_id[stable_id]
        # Retain at least one training image for each represented class.
        if any(
            not (class_images[class_name] - validation - {stable_id})
            for class_name in candidate.classes
        ):
            continue
        validation.add(stable_id)
    for stable_id in fill:
        if len(validation) >= target:
            break
        validation.add(stable_id)

    validation_ids = tuple(sorted(validation))
    training_ids = tuple(
        item.stable_id for item in ordered if item.stable_id not in validation
    )
    return training_ids, validation_ids


def _preserved_split(
    candidates: Sequence[PlanningCandidate],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    unsplit = [item.stable_id for item in candidates if item.original_split is None]
    if unsplit:
        raise SnapshotPlanningError(
            "Respect existing split cannot mix unsplit candidates; choose generated splitting."
        )
    train = tuple(sorted(item.stable_id for item in candidates if item.original_split == "train"))
    validation = tuple(
        sorted(item.stable_id for item in candidates if item.original_split == "validation")
    )
    unknown = sorted(
        item.stable_id
        for item in candidates
        if item.original_split not in {"train", "validation"}
    )
    if unknown:
        raise SnapshotPlanningError("The existing split contains unsupported membership.")
    if not train or not validation:
        raise SnapshotPlanningError(
            "A usable existing split requires both selected train and validation candidates."
        )
    return train, validation


def _coverage(
    candidates: Sequence[PlanningCandidate],
    train_ids: Sequence[str],
    validation_ids: Sequence[str],
    class_map: Sequence[FrozenClassMapItem],
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], list[tuple[str, str]]]:
    train = set(train_ids)
    validation = set(validation_ids)
    rows: list[dict[str, Any]] = []
    warnings: list[tuple[str, str]] = []
    blocking: list[tuple[str, str]] = []
    for class_item in class_map:
        class_name = class_item.name
        train_images = train_instances = validation_images = validation_instances = 0
        total_images = 0
        for candidate in candidates:
            count = dict(candidate.class_instance_counts).get(class_name, 0)
            if count <= 0:
                continue
            total_images += 1
            if candidate.stable_id in train:
                train_images += 1
                train_instances += count
            elif candidate.stable_id in validation:
                validation_images += 1
                validation_instances += count
        rows.append(
            {
                "training_index": class_item.training_index,
                "name": class_name,
                "train_images": train_images,
                "validation_images": validation_images,
                "train_instances": train_instances,
                "validation_instances": validation_instances,
            }
        )
        if total_images == 1:
            warnings.append(
                ("RARE_CLASS", f"{class_name} occurs in only one eligible image.")
            )
            warnings.append(
                (
                    "INSUFFICIENT_CLASS_IMAGES",
                    f"{class_name} cannot appear in both train and validation.",
                )
            )
        if train_images == 0 and total_images:
            blocking.append(
                (
                    "CLASS_ONLY_IN_VALIDATION",
                    f"{class_name} has no training image.",
                )
            )
        if validation_images == 0 and total_images:
            warnings.append(
                (
                    "CLASS_ONLY_IN_TRAIN",
                    f"{class_name} has no validation image.",
                )
            )
        elif 0 < validation_instances < MIN_VALIDATION_INSTANCES_WARNING:
            warnings.append(
                (
                    "FEW_VALIDATION_INSTANCES",
                    f"{class_name} has only {validation_instances} validation instance.",
                )
            )
    nonempty_counts = [
        sum(1 for candidate in candidates if class_item.name in candidate.classes)
        for class_item in class_map
    ]
    if len(candidates) >= 5 and nonempty_counts and max(nonempty_counts) / len(candidates) >= 0.8:
        dominant = class_map[nonempty_counts.index(max(nonempty_counts))].name
        warnings.append(
            ("CLASS_IMBALANCE", f"{dominant} dominates the selected image set.")
        )
    if len(validation) < 2:
        warnings.append(
            (
                "INSUFFICIENT_VALIDATION_IMAGES",
                "The validation set is too small for a stable evaluation.",
            )
        )
    validation_empty = sum(
        candidate.confirmed_empty
        for candidate in candidates
        if candidate.stable_id in validation
    )
    if validation and validation_empty > len(validation) / 2:
        warnings.append(
            (
                "VALIDATION_EMPTY_DOMINANT",
                "Confirmed-empty images are the majority of validation.",
            )
        )
    return rows, list(dict.fromkeys(warnings)), list(dict.fromkeys(blocking))


def _storage_preflight(
    candidates: Sequence[PlanningCandidate],
    snapshot_root: Path,
    class_count: int,
) -> dict[str, Any]:
    image_bytes = sum(item.image_size_bytes for item in candidates)
    annotation_source_bytes = sum(item.annotation_size_bytes for item in candidates)
    canonical_annotation_bytes = max(
        annotation_source_bytes,
        sum(max(96, sum(count for _, count in item.class_instance_counts) * 72) for item in candidates),
    )
    metadata_bytes = max(64 * 1024, len(candidates) * 768 + class_count * 256)
    framework_export_bytes = max(
        64 * 1024,
        int(canonical_annotation_bytes * 1.25) + len(candidates) * 128,
    )
    copied_data = image_bytes + canonical_annotation_bytes
    staging = copied_data + metadata_bytes + framework_export_bytes
    subtotal = copied_data + staging + metadata_bytes + framework_export_bytes
    safety_margin = max(64 * 1024 * 1024, int(subtotal * 0.10))
    recommended = subtotal + safety_margin
    root = Path(snapshot_root).resolve()
    probe = root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        available = shutil.disk_usage(probe).free
        volume_inspectable = True
    except OSError:
        available = 0
        volume_inspectable = False
    expected_writable = probe.is_dir() and os.access(probe, os.W_OK)
    sufficient = volume_inspectable and expected_writable and available >= recommended
    return {
        "estimate_version": 1,
        "precision": "conservative_estimate",
        "selected_image_bytes": image_bytes,
        "expected_copied_image_bytes": image_bytes,
        "source_annotation_bytes": annotation_source_bytes,
        "canonical_annotation_bytes": canonical_annotation_bytes,
        "manifest_metadata_bytes": metadata_bytes,
        "temporary_staging_bytes": staging,
        "framework_export_allowance_bytes": framework_export_bytes,
        "safety_margin_bytes": safety_margin,
        "recommended_free_bytes": recommended,
        "available_free_bytes": available,
        "volume_inspectable": volume_inspectable,
        "root_expected_writable": expected_writable,
        "sufficient": sufficient,
    }


def _semantic_payload(specification: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(specification)
    value.pop("created_at", None)
    value.pop("specification_id", None)
    value.pop("state", None)
    value.pop("warnings", None)
    value.pop("blocking_reasons", None)
    storage = dict(value.get("estimated_storage", {}))
    for key in (
        "available_free_bytes",
        "volume_inspectable",
        "root_expected_writable",
        "sufficient",
    ):
        storage.pop(key, None)
    value["estimated_storage"] = storage
    checkpoint = dict(value.get("base_checkpoint_reference", {}))
    checksum_status = checkpoint.get("checksum_status")
    if checksum_status == "local_hash_cached":
        checkpoint["checksum_status"] = "local_hash_calculated"
    elif checksum_status == "authority_checksum_verified_cached":
        checkpoint["checksum_status"] = "authority_checksum_verified"
    value["base_checkpoint_reference"] = checkpoint
    integrity = dict(value.get("integrity", {}))
    integrity.pop("specification_digest", None)
    value["integrity"] = integrity
    return value


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return FrozenMapping(
            tuple(
                (str(key), _deep_freeze(item))
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            )
        )
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _deep_thaw(value: Any) -> Any:
    if isinstance(value, FrozenMapping):
        return {key: _deep_thaw(item) for key, item in value.items}
    if is_dataclass(value):
        return {
            field.name: _deep_thaw(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, tuple):
        return [_deep_thaw(item) for item in value]
    return value


def _tuples(mapping: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(
        (str(key), _deep_freeze(value))
        for key, value in sorted(mapping.items(), key=lambda pair: str(pair[0]))
    )


def plan_snapshot_specification(
    *,
    dataset_root: Path,
    images: Sequence[str],
    class_labels: Sequence[str],
    family_id: str,
    adapter_id: str,
    annotation_source: str,
    selected_candidate_ids: Sequence[str],
    parameters: Mapping[str, Any],
    split_policy: str,
    base_checkpoint_registry_id: str | None,
    weights_root: Path,
    snapshot_root: Path,
    expected_draft_digest: str | None = None,
    expected_specification_digest: str | None = None,
    created_at: str | None = None,
    membership_page: int = 1,
    membership_page_size: int = 100,
) -> dict[str, Any]:
    """Construct and validate an inert snapshot specification."""
    complete_started = time.perf_counter()
    if family_id != FAMILY_ID or adapter_id != ADAPTER_ID:
        raise SnapshotPlanningError("The selected planning adapter is unsupported.")
    if annotation_source not in {APP_OUTPUT, SOURCE_DATASET}:
        raise SnapshotPlanningError("The annotation source is invalid.")
    if split_policy not in SPLIT_POLICIES:
        raise SnapshotPlanningError("The split policy is invalid.")
    if membership_page < 1 or not 1 <= membership_page_size <= MAX_MEMBERSHIP_PREVIEW:
        raise SnapshotPlanningError("Split membership pagination is invalid.")
    stable_ids = [str(value) for value in selected_candidate_ids]
    duplicates = sorted(
        stable_id for stable_id, count in Counter(stable_ids).items() if count > 1
    )
    if duplicates:
        raise SnapshotPlanningError("Duplicate candidate IDs are not allowed.")
    adapter = UltralyticsYoloDetectionAdapter()
    try:
        normalized_parameters = adapter.validate_parameters(parameters)
    except (ParameterValidationError, TrainingPlanningError) as exc:
        raise SnapshotPlanningError(str(exc)) from exc
    class_map, class_digest = freeze_class_map(class_labels)
    report = build_readiness_report(
        Path(dataset_root),
        images,
        class_labels,
        annotation_source=annotation_source,
        page=1,
        page_size=max(1, len(images)),
    )
    inventory = {item.stable_id: item for item in report.items}
    compatibility = tuple(
        evaluate_candidate(Path(dataset_root), inventory.get(stable_id), stable_id)
        for stable_id in stable_ids
    )
    current_draft_digest = draft_digest(
        family_id=family_id,
        adapter_id=adapter_id,
        annotation_source=annotation_source,
        selected_candidate_ids=stable_ids,
        compatibility=compatibility,
        class_map_digest=class_digest,
        parameters=normalized_parameters,
    )
    if expected_draft_digest and expected_draft_digest != current_draft_digest:
        raise SnapshotPlanningError(
            "The training draft changed; validate it again before planning."
        )
    incompatible = [
        item for item in compatibility if item.status not in {COMPATIBLE, COMPATIBLE_WITH_WARNING}
    ]
    if incompatible:
        raise SnapshotPlanningError(
            "Selected incompatible candidates must be removed before split planning."
        )

    hash_started = time.perf_counter()
    file_hash_cache: dict[tuple[str, int, int], str] = {}
    candidates: list[PlanningCandidate] = []
    for item in sorted(compatibility, key=lambda value: value.stable_id):
        readiness = inventory.get(item.stable_id)
        if readiness is None:
            raise SnapshotPlanningError("A selected candidate is no longer available.")
        candidates.append(
            _planning_candidate(
                dataset_root=Path(dataset_root),
                class_labels=class_labels,
                annotation_source=annotation_source,
                item=readiness,
                compatibility=item,
                file_hash_cache=file_hash_cache,
            )
        )
    hash_resolution_ms = (time.perf_counter() - hash_started) * 1000

    exclusions: list[tuple[str, str]] = []
    eligible: list[PlanningCandidate] = []
    content_owner: dict[str, str] = {}
    for candidate in candidates:
        if candidate.original_split == "test":
            exclusions.append((candidate.stable_id, "TEST_SPLIT_EXCLUDED"))
            continue
        existing = content_owner.get(candidate.image_content_digest)
        if existing:
            exclusions.append((candidate.stable_id, "DUPLICATE_IMAGE_CONTENT"))
            continue
        content_owner[candidate.image_content_digest] = candidate.stable_id
        eligible.append(candidate)
    preflight = candidate_preflight_summary(candidates, exclusions, eligible)
    if len(eligible) < 2:
        raise SnapshotPlanningError(
            "At least two non-test, distinct compatible images are required.",
            preflight=preflight,
        )

    split_started = time.perf_counter()
    if split_policy == RESPECT_EXISTING_SPLIT:
        train_ids, validation_ids = _preserved_split(eligible)
        membership_source = "preserved"
    else:
        train_ids, validation_ids = _generated_split(
            eligible,
            seed=int(normalized_parameters["seed"]),
            validation_percent=int(normalized_parameters["validation_percent"]),
        )
        membership_source = "generated"
    if not train_ids or not validation_ids:
        raise SnapshotPlanningError("Both training and validation splits must be non-empty.")
    if set(train_ids).intersection(validation_ids):
        raise SnapshotPlanningError("A candidate appears in both planned splits.")
    split_planning_ms = (time.perf_counter() - split_started) * 1000

    class_summary_started = time.perf_counter()
    coverage, coverage_warnings, coverage_blocking = _coverage(
        eligible, train_ids, validation_ids, class_map
    )
    class_summary_ms = (time.perf_counter() - class_summary_started) * 1000
    checkpoint_started = time.perf_counter()
    checkpoint = validate_base_checkpoint_reference(
        weights_root=weights_root,
        registry_id=base_checkpoint_registry_id,
        family_id=family_id,
        model_size=str(normalized_parameters["model_size"]),
        pretrained=bool(normalized_parameters["pretrained"]),
    )
    checkpoint_validation_ms = (time.perf_counter() - checkpoint_started) * 1000
    storage_started = time.perf_counter()
    storage = _storage_preflight(eligible, snapshot_root, len(class_map))
    storage_estimate_ms = (time.perf_counter() - storage_started) * 1000
    warnings: list[tuple[str, str]] = [
        (
            "GROUPING_METADATA_UNAVAILABLE",
            "No reliable grouping metadata is available; only exact identity and content duplication are constrained.",
        ),
        *coverage_warnings,
    ]
    if checkpoint.from_scratch:
        warnings.append(
            (
                "TRAINING_FROM_SCRATCH",
                "Training from scratch may require more epochs and compute.",
            )
        )
    blocking = list(coverage_blocking)
    blocking.extend(
        (code, code.replace("_", " ").capitalize())
        for code in checkpoint.blocking_reasons
    )
    if not storage["volume_inspectable"]:
        blocking.append(("SNAPSHOT_VOLUME_UNAVAILABLE", "Snapshot volume could not be inspected."))
    elif not storage["root_expected_writable"]:
        blocking.append(("SNAPSHOT_ROOT_NOT_WRITABLE", "Snapshot root is not expected to be writable."))
    elif not storage["sufficient"]:
        blocking.append(("INSUFFICIENT_DISK_SPACE", "Available disk space is below the recommendation."))

    representation = Counter(item.provenance for item in eligible)
    warning_count = sum(
        item.status == COMPATIBLE_WITH_WARNING for item in compatibility
    )
    split_manifest_digest = canonical_digest(
        {
            "version": SPLIT_POLICY_VERSION,
            "policy": split_policy,
            "seed": int(normalized_parameters["seed"]),
            "validation_percent": int(normalized_parameters["validation_percent"]),
            "train_candidate_ids": train_ids,
            "validation_candidate_ids": validation_ids,
            "excluded_candidates": sorted(exclusions),
        }
    )
    parameter_digest = canonical_digest(
        {
            "adapter_id": adapter_id,
            "parameter_schema_version": 1,
            "parameters": normalized_parameters,
        }
    )
    candidate_integrity = tuple(
        {
            "stable_id": item.stable_id,
            "image_content_digest": item.image_content_digest,
            "annotation_digest": item.annotation_digest,
            "readiness_digest": item.readiness_digest,
            "approval_digest": item.approval_digest,
        }
        for item in sorted(eligible, key=lambda value: value.stable_id)
    )
    dataset_id = canonical_digest(
        {
            "identity_version": 1,
            "candidate_id_namespace": "dataset_relative_image_path_sha256",
            "all_image_ids": sorted(
                inventory_item.stable_id for inventory_item in inventory.values()
            ),
        }
    )
    relative_future_directory = (
        f"spec-{current_draft_digest.removeprefix('sha256:')[:24]}"
    )
    root_resolved = Path(snapshot_root).resolve()
    future_path = (root_resolved / relative_future_directory).resolve()
    try:
        future_path.relative_to(root_resolved)
    except ValueError as exc:
        raise SnapshotPlanningError("The future snapshot path escapes its managed root.") from exc

    conversion_policy = {
        "version": CONVERSION_POLICY_VERSION,
        "explicit_boxes": "preserve_canonical_boxes",
        "polygons": "derive_axis_aligned_boxes",
        "confirmed_empty": "preserve_negative_example",
        "semantic_masks": "excluded_without_resolved_instance_policy",
        "candidate_ids_by_provenance": {
            provenance: sorted(
                item.stable_id for item in eligible if item.provenance == provenance
            )
            for provenance in (EXPLICIT_BOX, DERIVED_FROM_POLYGON, CONFIRMED_EMPTY)
        },
    }
    specification_base: dict[str, Any] = {
        "schema_version": SNAPSHOT_SPECIFICATION_SCHEMA_VERSION,
        "specification_id": "",
        "draft_digest": current_draft_digest,
        "dataset_id": dataset_id,
        "model_family_id": family_id,
        "training_adapter_id": adapter_id,
        "annotation_source": annotation_source,
        "selected_candidate_ids": tuple(sorted(stable_ids)),
        "included_candidate_ids": tuple(sorted(item.stable_id for item in eligible)),
        "excluded_candidates": tuple(sorted(exclusions)),
        "split_policy": {
            "policy": split_policy,
            "version": SPLIT_POLICY_VERSION,
            "seed": int(normalized_parameters["seed"]),
            "validation_percent": int(normalized_parameters["validation_percent"]),
            "mixed_unsplit_behavior": "block_preserve_existing",
            "test_behavior": "exclude",
        },
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "class_map": tuple(asdict(item) for item in class_map),
        "parameters": normalized_parameters,
        "representation_summary": {
            "selected_count": len(stable_ids),
            "included_count": len(eligible),
            "excluded_count": len(exclusions),
            "compatible_with_warning_count": warning_count,
            "confirmed_empty_count": representation[CONFIRMED_EMPTY],
            "explicit_box_count": representation[EXPLICIT_BOX],
            "polygon_derived_box_count": representation[DERIVED_FROM_POLYGON],
        },
        "conversion_policy": conversion_policy,
        "base_checkpoint_reference": checkpoint.to_dict(),
        "estimated_storage": storage,
        "snapshot_root": {
            "policy_id": SNAPSHOT_ROOT_POLICY_ID,
            "relative_future_directory": relative_future_directory,
            "contained": True,
            "directory_created": False,
        },
        "integrity": {
            "canonical_serialization": CANONICAL_SERIALIZATION,
            "candidate_integrity": candidate_integrity,
            "class_map_digest": class_digest,
            "parameter_digest": parameter_digest,
            "split_manifest_digest": split_manifest_digest,
            "base_checkpoint_checksum": checkpoint.sha256,
            "specification_digest": "",
        },
        "state": "valid" if not blocking else "needs_review",
        "warnings": tuple(warnings),
        "blocking_reasons": tuple(blocking),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
    }
    specification_digest = canonical_digest(_semantic_payload(specification_base))
    specification_base["specification_id"] = (
        f"snapshot-spec-{specification_digest.removeprefix('sha256:')[:24]}"
    )
    specification_base["integrity"]["specification_digest"] = specification_digest
    if expected_specification_digest and expected_specification_digest != specification_digest:
        specification_base["state"] = "stale"
        specification_base["blocking_reasons"] = tuple(
            [
                *blocking,
                (
                    "SPECIFICATION_INPUTS_CHANGED",
                    "The finalized specification inputs changed; regenerate it explicitly.",
                ),
            ]
        )

    spec = SnapshotSpecification(
        schema_version=specification_base["schema_version"],
        specification_id=specification_base["specification_id"],
        draft_digest=specification_base["draft_digest"],
        dataset_id=specification_base["dataset_id"],
        model_family_id=family_id,
        training_adapter_id=adapter_id,
        annotation_source=annotation_source,
        selected_candidate_ids=tuple(specification_base["selected_candidate_ids"]),
        included_candidate_ids=tuple(specification_base["included_candidate_ids"]),
        excluded_candidates=tuple(specification_base["excluded_candidates"]),
        split_policy=_tuples(specification_base["split_policy"]),
        train_candidate_ids=tuple(train_ids),
        validation_candidate_ids=tuple(validation_ids),
        class_map=class_map,
        parameters=_tuples(normalized_parameters),
        representation_summary=_tuples(specification_base["representation_summary"]),
        conversion_policy=_tuples(conversion_policy),
        base_checkpoint_reference=checkpoint,
        estimated_storage=_tuples(storage),
        snapshot_root=_tuples(specification_base["snapshot_root"]),
        integrity=_tuples(specification_base["integrity"]),
        state=specification_base["state"],
        warnings=tuple(specification_base["warnings"]),
        blocking_reasons=tuple(specification_base["blocking_reasons"]),
        created_at=specification_base["created_at"],
    )
    spec_dict = spec.to_dict()
    # Tuple-of-pairs are an immutable internal representation; API consumers
    # receive ordinary JSON objects for named sections.
    for field in (
        "split_policy",
        "parameters",
        "representation_summary",
        "conversion_policy",
        "estimated_storage",
        "snapshot_root",
        "integrity",
    ):
        spec_dict[field] = dict(spec_dict[field])

    train_set = set(train_ids)
    validation_set = set(validation_ids)
    membership = [
        SplitMembership(
            stable_id=item.stable_id,
            original_split=item.original_split,
            planned_split="train" if item.stable_id in train_set else "validation",
            membership_source=membership_source,
            provenance=item.provenance,
        )
        for item in sorted(eligible, key=lambda value: value.stable_id)
    ]
    membership.extend(
        SplitMembership(
            stable_id=stable_id,
            original_split=next(
                (
                    candidate.original_split
                    for candidate in candidates
                    if candidate.stable_id == stable_id
                ),
                None,
            ),
            planned_split="excluded",
            membership_source="excluded",
            provenance=next(
                (
                    candidate.provenance
                    for candidate in candidates
                    if candidate.stable_id == stable_id
                ),
                None,
            ),
            exclusion_reason_code=reason,
        )
        for stable_id, reason in exclusions
    )
    membership.sort(key=lambda value: value.stable_id)
    start = (membership_page - 1) * membership_page_size
    train_empty = sum(item.confirmed_empty for item in eligible if item.stable_id in train_set)
    validation_empty = sum(
        item.confirmed_empty for item in eligible if item.stable_id in validation_set
    )
    existing_counts = Counter(item.original_split or "unsplit" for item in candidates)
    complete_validation_ms = (time.perf_counter() - complete_started) * 1000
    return {
        "schema_version": SNAPSHOT_SPECIFICATION_SCHEMA_VERSION,
        "specification_state": spec.state,
        "ready_for_materialization": spec.state == "valid",
        "status_message": (
            "Ready for immutable snapshot materialization."
            if spec.state == "valid"
            else "Snapshot specification needs review."
            if spec.state == "needs_review"
            else "Snapshot specification is stale; regenerate it explicitly."
        ),
        "recommended_policy": (
            RESPECT_EXISTING_SPLIT
            if existing_counts["train"] and existing_counts["validation"] and not existing_counts["unsplit"]
            else GENERATED_SPLIT
        ),
        "available_policies": [RESPECT_EXISTING_SPLIT, GENERATED_SPLIT],
        "existing_split_counts": dict(existing_counts),
        "split_summary": {
            "policy": split_policy,
            "seed": int(normalized_parameters["seed"]),
            "validation_percent": int(normalized_parameters["validation_percent"]),
            "training_images": len(train_ids),
            "validation_images": len(validation_ids),
            "excluded_images": len(exclusions),
            "test_split_excluded": preflight["test_split_excluded"],
            "duplicate_content_excluded": preflight["duplicate_content_excluded"],
            "usable_images": preflight["usable_images"],
            "exclusion_preview": preflight["exclusion_preview"],
            "exclusion_preview_truncated": preflight["exclusion_preview_truncated"],
            "confirmed_empty_train": train_empty,
            "confirmed_empty_validation": validation_empty,
        },
        "class_coverage": coverage,
        "warnings": [{"code": code, "message": message} for code, message in warnings],
        "blocking_reasons": [
            {"code": code, "message": message}
            for code, message in spec.blocking_reasons
        ],
        "membership_page": membership_page,
        "membership_page_size": membership_page_size,
        "membership_total": len(membership),
        "membership_total_pages": math.ceil(len(membership) / membership_page_size),
        "membership": [
            asdict(item) for item in membership[start : start + membership_page_size]
        ],
        "specification": spec_dict,
        "planning_metrics_ms": {
            "split_planning": round(split_planning_ms, 6),
            "class_summary": round(class_summary_ms, 6),
            "hash_resolution": round(hash_resolution_ms, 6),
            "checkpoint_checksum_validation": round(checkpoint_validation_ms, 6),
            "storage_estimate": round(storage_estimate_ms, 6),
            "complete_specification_validation": round(complete_validation_ms, 6),
        },
        "can_start_training": False,
        "snapshot_created": False,
        "run_created": False,
        "process_started": False,
    }


def validate_specification_staleness(
    finalized_specification: Mapping[str, Any],
    current_preview: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Compare semantic digests and expose bounded safe invalidation reasons."""
    finalized_integrity = finalized_specification.get("integrity", {})
    current_integrity = current_preview.get("integrity", {})
    reasons: list[str] = []
    comparisons = (
        ("class_map_digest", "CLASS_MAP_CHANGED"),
        ("parameter_digest", "PARAMETERS_CHANGED"),
        ("split_manifest_digest", "SPLIT_POLICY_CHANGED"),
        ("base_checkpoint_checksum", "BASE_CHECKPOINT_CHANGED"),
    )
    for key, reason in comparisons:
        if finalized_integrity.get(key) != current_integrity.get(key):
            reasons.append(reason)
    if finalized_specification.get("included_candidate_ids") != current_preview.get(
        "included_candidate_ids"
    ):
        reasons.append("CANDIDATE_SELECTION_OR_COMPATIBILITY_CHANGED")
    old_candidates = finalized_integrity.get("candidate_integrity", [])
    new_candidates = current_integrity.get("candidate_integrity", [])
    if old_candidates != new_candidates:
        reasons.append("CANDIDATE_CONTENT_OR_APPROVAL_CHANGED")
    if finalized_specification.get("training_adapter_id") != current_preview.get(
        "training_adapter_id"
    ):
        reasons.append("ADAPTER_CHANGED")
    old_conversion = finalized_specification.get("conversion_policy", {})
    new_conversion = current_preview.get("conversion_policy", {})
    if old_conversion.get("version") != new_conversion.get("version"):
        reasons.append("CONVERSION_POLICY_CHANGED")
    stale = (
        finalized_integrity.get("specification_digest")
        != current_integrity.get("specification_digest")
    )
    if stale and not reasons:
        reasons.append("SPECIFICATION_INPUTS_CHANGED")
    return stale, tuple(dict.fromkeys(reasons))

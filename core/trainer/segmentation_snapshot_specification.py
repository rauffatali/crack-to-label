"""Deterministic snapshot specification planning for YOLO11 segmentation.

This module shares the proven split/integrity primitives with the detection
Trainer while keeping segmentation conversion semantics separate. Polygon
vertices are preserved. Supported single-class binary masks are vectorized
into deterministic external contours and are never converted to boxes.

If the loaded dataset carries a verified dataset-local frozen split manifest,
that authority takes precedence over ad-hoc generated/folder membership. The
behavior is dataset-neutral: no dataset name is special-cased, and datasets
without such a manifest keep the existing split behavior unchanged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from PIL import Image

from .frozen_split import (
    FROZEN_MANIFEST_SPLIT,
    FrozenSplitError,
    discover_frozen_split_manifest,
    frozen_candidate_membership,
)
from .planning import (
    COMPATIBLE,
    COMPATIBLE_WITH_WARNING,
    CONFIRMED_EMPTY,
    DERIVED_FROM_INSTANCE_MASK,
    DERIVED_FROM_POLYGON,
    TrainingPlanningError,
    evaluate_candidate,
)
from .readiness import (
    APP_OUTPUT,
    SOURCE_DATASET,
    build_readiness_report,
    normalize_rel_path,
)
from .segmentation_checkpoints import validate_segmentation_checkpoint_reference
from .segmentation_geometry import SegmentationGeometryError, load_segmentation_objects
from .snapshot_specification import (
    CANONICAL_SERIALIZATION,
    GENERATED_SPLIT,
    MAX_MEMBERSHIP_PREVIEW,
    RESPECT_EXISTING_SPLIT,
    SNAPSHOT_ROOT_POLICY_ID,
    SNAPSHOT_SPECIFICATION_SCHEMA_VERSION,
    SPLIT_POLICIES,
    SPLIT_POLICY_VERSION,
    PlanningCandidate,
    SnapshotPlanningError,
    SplitMembership,
    _approval_digest,
    candidate_preflight_summary,
    _coverage,
    _generated_split,
    _preserved_split,
    _readiness_digest,
    _semantic_payload,
    _sha256_file,
    _storage_preflight,
    canonical_digest,
    detect_original_split,
    draft_digest,
    freeze_class_map,
)
from models.train.ultralytics import (
    SEGMENTATION_ADAPTER_ID,
    SEGMENTATION_FAMILY_ID,
    ParameterValidationError,
    UltralyticsYoloSegmentationAdapter,
)

SEGMENTATION_CONVERSION_POLICY_VERSION = 2


def _segmentation_candidate(
    *,
    dataset_root: Path,
    class_labels: Sequence[str],
    annotation_source: str,
    item,
    compatibility,
    file_hash_cache: dict[tuple[str, int, int], str],
) -> PlanningCandidate:
    image_path = (Path(dataset_root) / Path(normalize_rel_path(item.rel_path))).resolve()
    root = Path(dataset_root).resolve()
    try:
        image_path.relative_to(root)
    except ValueError as exc:
        raise SnapshotPlanningError("A selected image escapes the dataset root.") from exc
    if not image_path.is_file():
        raise SnapshotPlanningError("A selected image is missing.")
    try:
        with Image.open(image_path) as image:
            width, height = int(image.width), int(image.height)
    except Exception as exc:
        raise SnapshotPlanningError("A selected image has unreadable dimensions.") from exc

    try:
        objects, _source_kind, annotation_path = load_segmentation_objects(
            dataset_root=root,
            rel_path=item.rel_path,
            annotation_source=annotation_source,
            provenance=str(compatibility.provenance),
            class_labels=class_labels,
            width=width,
            height=height,
        )
    except SegmentationGeometryError as exc:
        raise SnapshotPlanningError(str(exc)) from exc

    counts: Counter[str] = Counter(obj.class_name for obj in objects)
    if compatibility.provenance == CONFIRMED_EMPTY:
        annotation_size = 0
        annotation_hash = canonical_digest(
            {"stable_id": item.stable_id, "confirmed_empty": True}
        )
    else:
        if annotation_path is None or not annotation_path.is_file():
            raise SnapshotPlanningError("A selected segmentation annotation is missing.")
        annotation_size = annotation_path.stat().st_size
        annotation_hash = _sha256_file(annotation_path, file_hash_cache)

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
        approval_digest=_approval_digest(root, item, annotation_source),
    )


def _segmentation_conversion_policy(candidates: Sequence[PlanningCandidate]) -> dict[str, Any]:
    return {
        "version": SEGMENTATION_CONVERSION_POLICY_VERSION,
        "task": "instance_segmentation",
        "polygons": "preserve_canonical_polygon_vertices",
        "binary_masks": "vectorize_external_contours_deterministically",
        "confirmed_empty": "preserve_negative_example",
        "boxes": "excluded_insufficient_segmentation_geometry",
        "mask_value_policy": "strict_binary_zero_background_no_silent_thresholding",
        "mask_hole_policy": "external_contours_only_yolo_polygon_labels_have_no_hole_channel",
        "candidate_ids_by_provenance": {
            provenance: sorted(
                item.stable_id for item in candidates if item.provenance == provenance
            )
            for provenance in (
                DERIVED_FROM_POLYGON,
                DERIVED_FROM_INSTANCE_MASK,
                CONFIRMED_EMPTY,
            )
        },
    }


def plan_segmentation_snapshot_specification(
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
    complete_started = time.perf_counter()
    if family_id != SEGMENTATION_FAMILY_ID or adapter_id != SEGMENTATION_ADAPTER_ID:
        raise SnapshotPlanningError("The selected segmentation planning adapter is unsupported.")
    if annotation_source not in {APP_OUTPUT, SOURCE_DATASET}:
        raise SnapshotPlanningError("The annotation source is invalid.")
    if split_policy not in SPLIT_POLICIES:
        raise SnapshotPlanningError("The split policy is invalid.")
    if membership_page < 1 or not 1 <= membership_page_size <= MAX_MEMBERSHIP_PREVIEW:
        raise SnapshotPlanningError("Split membership pagination is invalid.")

    stable_ids = [str(value) for value in selected_candidate_ids]
    duplicate_ids = sorted(
        stable_id for stable_id, count in Counter(stable_ids).items() if count > 1
    )
    if duplicate_ids:
        raise SnapshotPlanningError("Duplicate candidate IDs are not allowed.")

    adapter = UltralyticsYoloSegmentationAdapter()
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
    try:
        frozen_manifest = discover_frozen_split_manifest(Path(dataset_root), images)
    except FrozenSplitError as exc:
        raise SnapshotPlanningError(str(exc)) from exc

    compatibility = tuple(
        evaluate_candidate(
            Path(dataset_root),
            inventory.get(stable_id),
            stable_id,
            family_id=SEGMENTATION_FAMILY_ID,
            class_labels=class_labels,
        )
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
    if any(
        item.status not in {COMPATIBLE, COMPATIBLE_WITH_WARNING}
        for item in compatibility
    ):
        raise SnapshotPlanningError(
            "Selected incompatible candidates must be removed before segmentation split planning."
        )

    hash_started = time.perf_counter()
    file_hash_cache: dict[tuple[str, int, int], str] = {}
    candidates: list[PlanningCandidate] = []
    for compatible in sorted(compatibility, key=lambda value: value.stable_id):
        readiness = inventory.get(compatible.stable_id)
        if readiness is None:
            raise SnapshotPlanningError("A selected candidate is no longer available.")
        candidates.append(
            _segmentation_candidate(
                dataset_root=Path(dataset_root),
                class_labels=class_labels,
                annotation_source=annotation_source,
                item=readiness,
                compatibility=compatible,
                file_hash_cache=file_hash_cache,
            )
        )
    hash_resolution_ms = (time.perf_counter() - hash_started) * 1000

    exclusions: list[tuple[str, str]] = []
    eligible: list[PlanningCandidate] = []
    content_owner: dict[str, str] = {}
    for candidate in candidates:
        frozen_role = frozen_manifest.role(candidate.rel_path) if frozen_manifest else None
        if frozen_role == "test" or (frozen_manifest is None and candidate.original_split == "test"):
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
    effective_split_policy = split_policy
    if frozen_manifest is not None:
        try:
            train_ids, validation_ids = frozen_candidate_membership(
                frozen_manifest, eligible
            )
        except FrozenSplitError as exc:
            raise SnapshotPlanningError(str(exc)) from exc
        effective_split_policy = FROZEN_MANIFEST_SPLIT
        membership_source = "frozen_manifest"
    elif split_policy == RESPECT_EXISTING_SPLIT:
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

    class_started = time.perf_counter()
    coverage, coverage_warnings, coverage_blocking = _coverage(
        eligible, train_ids, validation_ids, class_map
    )
    class_summary_ms = (time.perf_counter() - class_started) * 1000

    checkpoint_started = time.perf_counter()
    checkpoint = validate_segmentation_checkpoint_reference(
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
            "No reliable grouping metadata is available; exact identity/content duplication remains constrained.",
        ),
        *coverage_warnings,
    ]
    if frozen_manifest is not None:
        warnings.append(
            (
                "AUTHORITATIVE_FROZEN_SPLIT_ENFORCED",
                "A verified dataset-local frozen split is authoritative; its train/validation membership is preserved and its test role is excluded from training.",
            )
        )
    if any(item.provenance == DERIVED_FROM_INSTANCE_MASK for item in eligible):
        warnings.append(
            (
                "BINARY_MASKS_VECTORIZED",
                "Binary masks will be converted to deterministic external polygon contours without bounding-box reduction.",
            )
        )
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
    warning_count = sum(item.status == COMPATIBLE_WITH_WARNING for item in compatibility)
    split_digest_payload: dict[str, Any] = {
        "version": SPLIT_POLICY_VERSION,
        "policy": effective_split_policy,
        "seed": int(normalized_parameters["seed"]),
        "validation_percent": int(normalized_parameters["validation_percent"]),
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "excluded_candidates": sorted(exclusions),
    }
    if frozen_manifest is not None:
        split_digest_payload["authoritative_manifest"] = frozen_manifest.provenance()
    split_manifest_digest = canonical_digest(split_digest_payload)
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
            "all_image_ids": sorted(item.stable_id for item in inventory.values()),
        }
    )
    relative_future_directory = f"spec-{current_draft_digest.removeprefix('sha256:')[:24]}"
    root_resolved = Path(snapshot_root).resolve()
    future_path = (root_resolved / relative_future_directory).resolve()
    try:
        future_path.relative_to(root_resolved)
    except ValueError as exc:
        raise SnapshotPlanningError("The future snapshot path escapes its managed root.") from exc

    conversion_policy = _segmentation_conversion_policy(eligible)
    confirmed_empty_candidate_ids = tuple(
        sorted(
            item.stable_id
            for item in eligible
            if item.provenance == CONFIRMED_EMPTY
        )
    )
    split_policy_payload: dict[str, Any] = {
        "policy": effective_split_policy,
        "version": SPLIT_POLICY_VERSION,
        "seed": int(normalized_parameters["seed"]),
        "validation_percent": int(normalized_parameters["validation_percent"]),
        "mixed_unsplit_behavior": "block_preserve_existing",
        "test_behavior": "exclude",
    }
    if frozen_manifest is not None:
        split_policy_payload.update(
            {
                "requested_policy": split_policy,
                "authoritative_manifest": frozen_manifest.provenance(),
            }
        )

    specification: dict[str, Any] = {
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
        "split_policy": split_policy_payload,
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "confirmed_empty_candidate_ids": confirmed_empty_candidate_ids,
        "class_map": tuple(asdict(item) for item in class_map),
        "parameters": normalized_parameters,
        "representation_summary": {
            "selected_count": len(stable_ids),
            "included_count": len(eligible),
            "excluded_count": len(exclusions),
            "compatible_with_warning_count": warning_count,
            "confirmed_empty_count": representation[CONFIRMED_EMPTY],
            "polygon_image_count": representation[DERIVED_FROM_POLYGON],
            "binary_mask_image_count": representation[DERIVED_FROM_INSTANCE_MASK],
            "segmentation_instance_count": sum(
                sum(count for _name, count in item.class_instance_counts)
                for item in eligible
            ),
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
    specification_digest = canonical_digest(_semantic_payload(specification))
    specification["specification_id"] = f"snapshot-spec-{specification_digest.removeprefix('sha256:')[:24]}"
    specification["integrity"]["specification_digest"] = specification_digest
    if expected_specification_digest and expected_specification_digest != specification_digest:
        specification["state"] = "stale"
        specification["blocking_reasons"] = tuple(
            [
                *blocking,
                (
                    "SPECIFICATION_INPUTS_CHANGED",
                    "The finalized specification inputs changed; regenerate it explicitly.",
                ),
            ]
        )

    train_members = set(train_ids)
    membership = [
        SplitMembership(
            stable_id=item.stable_id,
            original_split=item.original_split,
            planned_split="train" if item.stable_id in train_members else "validation",
            membership_source=membership_source,
            provenance=item.provenance,
        )
        for item in sorted(eligible, key=lambda value: value.stable_id)
    ]
    membership.extend(
        SplitMembership(
            stable_id=stable_id,
            original_split=next(
                (candidate.original_split for candidate in candidates if candidate.stable_id == stable_id),
                None,
            ),
            planned_split="excluded",
            membership_source="frozen_manifest" if frozen_manifest else "excluded",
            provenance=next(
                (candidate.provenance for candidate in candidates if candidate.stable_id == stable_id),
                None,
            ),
            exclusion_reason_code=reason,
        )
        for stable_id, reason in exclusions
    )
    membership.sort(key=lambda value: value.stable_id)
    start = (membership_page - 1) * membership_page_size
    existing_counts = Counter(item.original_split or "unsplit" for item in candidates)
    train_set, validation_set = set(train_ids), set(validation_ids)
    complete_validation_ms = (time.perf_counter() - complete_started) * 1000

    json_specification = {
        **specification,
        "selected_candidate_ids": list(specification["selected_candidate_ids"]),
        "included_candidate_ids": list(specification["included_candidate_ids"]),
        "excluded_candidates": [list(item) for item in specification["excluded_candidates"]],
        "train_candidate_ids": list(train_ids),
        "validation_candidate_ids": list(validation_ids),
        "confirmed_empty_candidate_ids": list(confirmed_empty_candidate_ids),
        "class_map": list(specification["class_map"]),
        "warnings": [list(item) for item in specification["warnings"]],
        "blocking_reasons": [list(item) for item in specification["blocking_reasons"]],
        "integrity": {
            **specification["integrity"],
            "candidate_integrity": list(candidate_integrity),
        },
    }
    state = str(specification["state"])
    split_summary: dict[str, Any] = {
        "policy": effective_split_policy,
        "requested_policy": split_policy,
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
        "confirmed_empty_train": sum(
            item.confirmed_empty for item in eligible if item.stable_id in train_set
        ),
        "confirmed_empty_validation": sum(
            item.confirmed_empty for item in eligible if item.stable_id in validation_set
        ),
    }
    if frozen_manifest is not None:
        split_summary["authoritative_manifest"] = frozen_manifest.provenance()

    return {
        "schema_version": SNAPSHOT_SPECIFICATION_SCHEMA_VERSION,
        "specification_state": state,
        "ready_for_materialization": state == "valid",
        "status_message": (
            "Ready for immutable segmentation snapshot materialization."
            if state == "valid"
            else "Segmentation snapshot specification needs review."
            if state == "needs_review"
            else "Segmentation snapshot specification is stale; regenerate it explicitly."
        ),
        "recommended_policy": (
            RESPECT_EXISTING_SPLIT
            if existing_counts["train"] and existing_counts["validation"] and not existing_counts["unsplit"]
            else GENERATED_SPLIT
        ),
        "available_policies": (
            [FROZEN_MANIFEST_SPLIT]
            if frozen_manifest is not None
            else [RESPECT_EXISTING_SPLIT, GENERATED_SPLIT]
        ),
        "existing_split_counts": dict(existing_counts),
        "split_summary": split_summary,
        "class_coverage": coverage,
        "warnings": [{"code": code, "message": message} for code, message in warnings],
        "blocking_reasons": [
            {"code": code, "message": message}
            for code, message in specification["blocking_reasons"]
        ],
        "membership_page": membership_page,
        "membership_page_size": membership_page_size,
        "membership_total": len(membership),
        "membership_total_pages": math.ceil(len(membership) / membership_page_size),
        "membership": [asdict(item) for item in membership[start:start + membership_page_size]],
        "specification": json_specification,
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

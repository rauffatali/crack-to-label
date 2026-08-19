"""Side-effect-free, backend-resolved Trainer draft planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .capabilities import create_operational_registries
from .families import build_model_family_registry
from .readiness import (
    APP_OUTPUT,
    SOURCE_DATASET,
    ReadinessItem,
    build_readiness_report,
    class_map_digest,
    load_content_record,
)
from models.train.ultralytics import (
    FAMILY_ID as DETECTION_FAMILY_ID,
    SEGMENTATION_FAMILY_ID,
    ParameterValidationError,
)

PLANNING_SCHEMA_VERSION = 2

COMPATIBLE = "compatible"
COMPATIBLE_WITH_WARNING = "compatible_with_warning"
INCOMPATIBLE = "incompatible"

# Detection provenance is preserved for backward compatibility.
EXPLICIT_BOX = "EXPLICIT_BOX"
DERIVED_FROM_POLYGON = "DERIVED_FROM_POLYGON"
DERIVED_FROM_INSTANCE_MASK = "DERIVED_FROM_INSTANCE_MASK"
# Segmentation provenance never implies box conversion.
EXPLICIT_POLYGON = "EXPLICIT_POLYGON"
DERIVED_FROM_BINARY_MASK = "DERIVED_FROM_BINARY_MASK"
CONFIRMED_EMPTY = "CONFIRMED_EMPTY"

SUPPORTED_PLANNING_FAMILIES = {
    DETECTION_FAMILY_ID,
    SEGMENTATION_FAMILY_ID,
}


class TrainingPlanningError(ValueError):
    """A bounded planning request is invalid."""


@dataclass(frozen=True)
class ClassMapItem:
    class_id: int
    name: str


@dataclass(frozen=True)
class CandidateCompatibility:
    stable_id: str
    image_id: int | None
    rel_path: str | None
    status: str
    provenance: str | None
    # Detection compatibility fields retained in the public contract.
    proposed_box_count: int
    explicit_box_count: int
    derived_box_count: int
    reason_codes: tuple[str, ...]
    reasons: tuple[str, ...]
    # Task-neutral/segmentation counters added without changing detection semantics.
    proposed_instance_count: int = 0
    explicit_polygon_count: int = 0
    mask_instance_count: int = 0


def build_class_map_preview(
    class_labels: Sequence[str],
) -> tuple[tuple[ClassMapItem, ...], tuple[str, ...]]:
    preview: list[ClassMapItem] = []
    errors: list[str] = []
    normalized_names: dict[str, int] = {}
    for class_id, raw_name in enumerate(class_labels):
        name = str(raw_name or "").strip()
        if not name:
            errors.append(f"Class ID {class_id} has an unresolved name.")
            continue
        normalized = name.casefold()
        if normalized in normalized_names:
            errors.append(
                f"Class name {name!r} duplicates class ID {normalized_names[normalized]}."
            )
            continue
        normalized_names[normalized] = class_id
        preview.append(ClassMapItem(class_id=class_id, name=name))
    return tuple(preview), tuple(errors)


def _canonical_digest(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def frozen_class_map_digest(class_labels: Sequence[str]) -> str:
    items, errors = build_class_map_preview(class_labels)
    if errors:
        return _canonical_digest({"errors": list(errors)})
    return _canonical_digest(
        {
            "ordering_policy": "application_class_id_ascending_v1",
            "items": [
                {
                    "training_index": index,
                    "application_class_id": item.class_id,
                    "name": item.name,
                    "normalized_name": item.name.casefold(),
                    "source_label_identity": f"application_class:{item.class_id}",
                }
                for index, item in enumerate(items)
            ],
        }
    )


def build_training_draft_digest(
    *,
    family_id: str,
    adapter_id: str,
    annotation_source: str,
    selected_candidate_ids: Sequence[str],
    compatibility: Sequence[CandidateCompatibility | Mapping[str, Any]],
    class_digest: str,
    parameters: Mapping[str, Any],
) -> str:
    statuses: list[dict[str, Any]] = []
    for item in compatibility:
        value = asdict(item) if isinstance(item, CandidateCompatibility) else dict(item)
        statuses.append(
            {
                "stable_id": value["stable_id"],
                "status": value["status"],
                "provenance": value.get("provenance"),
                "proposed_box_count": value.get("proposed_box_count", 0),
                "proposed_instance_count": value.get("proposed_instance_count", 0),
                "explicit_polygon_count": value.get("explicit_polygon_count", 0),
                "mask_instance_count": value.get("mask_instance_count", 0),
                "reason_codes": sorted(value.get("reason_codes", ())),
            }
        )
    return _canonical_digest(
        {
            "draft_schema_version": 2,
            "family_id": family_id,
            "adapter_id": adapter_id,
            "adapter_parameter_schema_version": 1,
            "conversion_policy_version": 2,
            "annotation_source": annotation_source,
            "selected_candidate_ids": sorted(
                str(value) for value in selected_candidate_ids
            ),
            "compatibility": sorted(statuses, key=lambda item: item["stable_id"]),
            "class_map_digest": class_digest,
            "parameters": dict(parameters),
        }
    )


def _empty_compatibility(
    item: ReadinessItem | None,
    stable_id: str,
    *,
    status: str,
    provenance: str | None,
    reason_codes: tuple[str, ...],
    reasons: tuple[str, ...],
) -> CandidateCompatibility:
    return CandidateCompatibility(
        stable_id=stable_id,
        image_id=item.image_id if item else None,
        rel_path=item.rel_path if item else None,
        status=status,
        provenance=provenance,
        proposed_box_count=0,
        explicit_box_count=0,
        derived_box_count=0,
        reason_codes=reason_codes,
        reasons=reasons,
        proposed_instance_count=0,
        explicit_polygon_count=0,
        mask_instance_count=0,
    )


def _incompatible(
    item: ReadinessItem | None,
    stable_id: str,
    code: str,
    reason: str,
) -> CandidateCompatibility:
    return _empty_compatibility(
        item,
        stable_id,
        status=INCOMPATIBLE,
        provenance=None,
        reason_codes=(code,),
        reasons=(reason,),
    )


def _counts_for_item(
    dataset_root: Path, item: ReadinessItem
) -> tuple[int, int, int]:
    if item.source_domain == APP_OUTPUT:
        content = load_content_record(dataset_root, item.rel_path) or {}
        return (
            max(0, int(content.get("box_count", 0) or 0)),
            max(0, int(content.get("polygon_count", 0) or 0)),
            0,
        )
    representations = set(item.representations)
    # Source readiness counts one source file only once even if alternate
    # representations coexist. Exact per-representation object counts are
    # revalidated when the frozen source file is materialized.
    box_count = item.annotation_count if "boxes" in representations and "polygons" not in representations else 0
    polygon_count = item.annotation_count if "polygons" in representations else 0
    mask_count = 1 if "masks" in representations else 0
    return box_count, polygon_count, mask_count


def _readiness_failure(
    item: ReadinessItem,
    stable_id: str,
) -> CandidateCompatibility:
    codes = tuple(
        {
            "approval_required": "UNAPPROVED_APP_OUTPUT",
            "annotations_changed": "STALE_APP_APPROVAL",
            "class_map_changed_since_approval": "STALE_APP_APPROVAL",
            "class_map_changed_since_save": "STALE_APP_APPROVAL",
            "invalid_geometry": "INVALID_GEOMETRY",
            "unresolved_labels": "UNRESOLVED_LABEL",
            "unresolved_source_label": "UNRESOLVED_LABEL",
        }.get(code, "GENERIC_READINESS_INCOMPATIBLE")
        for code in item.reason_codes
    ) or ("GENERIC_READINESS_INCOMPATIBLE",)
    return _empty_compatibility(
        item,
        stable_id,
        status=INCOMPATIBLE,
        provenance=None,
        reason_codes=tuple(dict.fromkeys(codes)),
        reasons=item.reasons or ("Generic readiness validation failed.",),
    )


def _evaluate_detection_candidate(
    dataset_root: Path,
    item: ReadinessItem,
    stable_id: str,
) -> CandidateCompatibility:
    representations = set(item.representations)
    explicit_count, polygon_count, _mask_count = _counts_for_item(dataset_root, item)
    if explicit_count > 0:
        warnings = representations - {"boxes"}
        return CandidateCompatibility(
            stable_id=stable_id,
            image_id=item.image_id,
            rel_path=item.rel_path,
            status=COMPATIBLE_WITH_WARNING if warnings else COMPATIBLE,
            provenance=EXPLICIT_BOX,
            proposed_box_count=explicit_count,
            explicit_box_count=explicit_count,
            derived_box_count=0,
            reason_codes=(
                ("EXPLICIT_BOXES_PREFERRED", "DUPLICATE_REPRESENTATIONS_DEDUPLICATED")
                if warnings
                else ("EXPLICIT_BOXES_VALID",)
            ),
            reasons=(
                (
                    "Valid explicit boxes are used; alternate representations are "
                    "not stacked as duplicate exports."
                )
                if warnings
                else "Valid class-resolved explicit boxes are directly compatible.",
            ),
            proposed_instance_count=explicit_count,
        )
    if polygon_count > 0:
        return CandidateCompatibility(
            stable_id=stable_id,
            image_id=item.image_id,
            rel_path=item.rel_path,
            status=COMPATIBLE_WITH_WARNING,
            provenance=DERIVED_FROM_POLYGON,
            proposed_box_count=polygon_count,
            explicit_box_count=0,
            derived_box_count=polygon_count,
            reason_codes=("BOXES_DERIVED_FROM_POLYGON",),
            reasons=(
                "Detection boxes will be deterministically derived from valid "
                "class-resolved instance polygons.",
            ),
            proposed_instance_count=polygon_count,
            explicit_polygon_count=polygon_count,
        )
    if "masks" in representations:
        return _incompatible(
            item,
            stable_id,
            "AMBIGUOUS_SEMANTIC_MASK",
            "Source mask has no resolved target class and instance-separation policy for detection.",
        )
    return _incompatible(
        item,
        stable_id,
        "UNSUPPORTED_ANNOTATION_TYPE",
        "No supported detection annotation representation is available.",
    )


def _evaluate_segmentation_candidate(
    dataset_root: Path,
    item: ReadinessItem,
    stable_id: str,
    class_labels: Sequence[str],
) -> CandidateCompatibility:
    representations = set(item.representations)
    box_count, polygon_count, mask_count = _counts_for_item(dataset_root, item)
    if polygon_count > 0:
        ignored = representations - {"polygons"}
        return CandidateCompatibility(
            stable_id=stable_id,
            image_id=item.image_id,
            rel_path=item.rel_path,
            status=COMPATIBLE_WITH_WARNING if ignored else COMPATIBLE,
            provenance=EXPLICIT_POLYGON,
            proposed_box_count=0,
            explicit_box_count=0,
            derived_box_count=0,
            reason_codes=(
                ("POLYGONS_PREFERRED", "ALTERNATE_REPRESENTATIONS_IGNORED")
                if ignored
                else ("INSTANCE_POLYGONS_VALID",)
            ),
            reasons=(
                "Valid class-resolved polygons are preserved as segmentation geometry; alternate representations are not stacked."
                if ignored
                else "Valid class-resolved instance polygons are directly compatible and will be preserved."
            ),
            proposed_instance_count=polygon_count,
            explicit_polygon_count=polygon_count,
        )
    if mask_count > 0 or "masks" in representations:
        resolved_classes = [str(value or "").strip() for value in class_labels if str(value or "").strip()]
        if len(resolved_classes) != 1:
            return _incompatible(
                item,
                stable_id,
                "AMBIGUOUS_SEMANTIC_MASK",
                "A binary source mask can be used for YOLO11 Segmentation only when the dataset has exactly one resolved foreground class.",
            )
        return CandidateCompatibility(
            stable_id=stable_id,
            image_id=item.image_id,
            rel_path=item.rel_path,
            status=COMPATIBLE_WITH_WARNING,
            provenance=DERIVED_FROM_BINARY_MASK,
            proposed_box_count=0,
            explicit_box_count=0,
            derived_box_count=0,
            reason_codes=("BINARY_MASK_VECTORIZATION_REQUIRED",),
            reasons=(
                "The single-class binary mask will be deterministically vectorized into segmentation polygons; it will not be reduced to a bounding box.",
            ),
            proposed_instance_count=1,
            mask_instance_count=1,
        )
    if box_count > 0 or "boxes" in representations:
        return _incompatible(
            item,
            stable_id,
            "SEGMENTATION_GEOMETRY_REQUIRED",
            "Bounding boxes alone do not contain enough geometry for YOLO11 Segmentation training.",
        )
    return _incompatible(
        item,
        stable_id,
        "UNSUPPORTED_ANNOTATION_TYPE",
        "No supported segmentation polygon or binary-mask representation is available.",
    )


def evaluate_candidate(
    dataset_root: Path,
    item: ReadinessItem | None,
    stable_id: str,
    *,
    family_id: str = DETECTION_FAMILY_ID,
    class_labels: Sequence[str] = (),
) -> CandidateCompatibility:
    if item is None:
        return _incompatible(
            None,
            stable_id,
            "UNKNOWN_CANDIDATE",
            "The candidate is not present in the current annotation-source inventory.",
        )
    if not item.selectable:
        return _readiness_failure(item, stable_id)
    if item.confirmed_empty:
        return _empty_compatibility(
            item,
            stable_id,
            status=COMPATIBLE,
            provenance=CONFIRMED_EMPTY,
            reason_codes=("CONFIRMED_EMPTY_NEGATIVE",),
            reasons=("Explicit confirmed-empty approval supplies a negative image.",),
        )
    if family_id == DETECTION_FAMILY_ID:
        return _evaluate_detection_candidate(dataset_root, item, stable_id)
    if family_id == SEGMENTATION_FAMILY_ID:
        return _evaluate_segmentation_candidate(
            dataset_root, item, stable_id, class_labels
        )
    return _incompatible(
        item,
        stable_id,
        "TRAINING_FAMILY_UNSUPPORTED",
        "The selected model family has no compatibility policy.",
    )


def _family_adapter(family_id: str):
    families = build_model_family_registry()
    family = families.get(family_id)
    if family is None or family_id not in SUPPORTED_PLANNING_FAMILIES or not family.training_adapter_id:
        raise TrainingPlanningError("The selected family has no planning adapter.")
    adapters, _executors = create_operational_registries()
    adapter = adapters.get(family.training_adapter_id)
    if adapter is None:
        raise TrainingPlanningError("The selected planning adapter is unavailable.")
    return family, adapter


def analyze_compatibility(
    *,
    dataset_root: Path,
    images: Sequence[str],
    class_labels: Sequence[str],
    family_id: str,
    annotation_source: str,
    selected_candidate_ids: Sequence[str],
    result_page: int = 1,
    result_page_size: int = 100,
) -> dict[str, Any]:
    family, adapter = _family_adapter(family_id)
    if annotation_source not in {APP_OUTPUT, SOURCE_DATASET}:
        raise TrainingPlanningError("Annotation source is invalid.")
    if result_page < 1 or not 1 <= result_page_size <= 500:
        raise TrainingPlanningError("Compatibility pagination is invalid.")
    stable_ids = list(dict.fromkeys(str(value) for value in selected_candidate_ids))
    report = build_readiness_report(
        dataset_root,
        images,
        class_labels,
        annotation_source=annotation_source,
        page=1,
        page_size=max(1, len(images)),
    )
    inventory = {item.stable_id: item for item in report.items}
    selected = set(stable_ids)
    ordered_ids = [
        item.stable_id for item in report.items if item.stable_id in selected
    ]
    ordered_ids.extend(value for value in stable_ids if value not in inventory)
    results = [
        evaluate_candidate(
            dataset_root,
            inventory.get(stable_id),
            stable_id,
            family_id=family_id,
            class_labels=class_labels,
        )
        for stable_id in ordered_ids
    ]
    compatible = sum(item.status == COMPATIBLE for item in results)
    warnings = sum(item.status == COMPATIBLE_WITH_WARNING for item in results)
    incompatible = sum(item.status == INCOMPATIBLE for item in results)
    provenance_images = {
        provenance: sum(item.provenance == provenance for item in results)
        for provenance in (
            EXPLICIT_BOX,
            DERIVED_FROM_POLYGON,
            DERIVED_FROM_INSTANCE_MASK,
            EXPLICIT_POLYGON,
            DERIVED_FROM_BINARY_MASK,
            CONFIRMED_EMPTY,
        )
    }
    class_map, class_errors = build_class_map_preview(class_labels)
    start = (result_page - 1) * result_page_size
    return {
        "schema_version": PLANNING_SCHEMA_VERSION,
        "family_id": family_id,
        "adapter_id": family.training_adapter_id,
        "annotation_source": annotation_source,
        "selection_digest_inputs": {
            "class_map_digest": class_map_digest(class_labels),
            "readiness_schema_version": report.schema_version,
            "readiness_ordering_version": report.ordering["version"],
        },
        "selected_candidates": len(results),
        "compatible_candidates": compatible + warnings,
        "directly_compatible_candidates": compatible,
        "warning_candidates": warnings,
        "incompatible_candidates": incompatible,
        "confirmed_empty_images": provenance_images[CONFIRMED_EMPTY],
        "class_map": [asdict(item) for item in class_map],
        "class_map_errors": list(class_errors),
        "representation_image_counts": {
            "explicit_boxes": provenance_images[EXPLICIT_BOX],
            "derived_from_polygons": provenance_images[DERIVED_FROM_POLYGON],
            "derived_from_instance_masks": provenance_images[DERIVED_FROM_INSTANCE_MASK],
            "explicit_polygons": provenance_images[EXPLICIT_POLYGON],
            "derived_from_binary_masks": provenance_images[DERIVED_FROM_BINARY_MASK],
            "confirmed_empty": provenance_images[CONFIRMED_EMPTY],
            "incompatible": incompatible,
        },
        "instance_counts": {
            "explicit_boxes": sum(item.explicit_box_count for item in results),
            "derived_boxes": sum(item.derived_box_count for item in results),
            "total_proposed_boxes": sum(item.proposed_box_count for item in results),
            "explicit_polygons": sum(item.explicit_polygon_count for item in results),
            "binary_masks": sum(item.mask_instance_count for item in results),
            "total_proposed_instances": sum(item.proposed_instance_count for item in results),
        },
        "result_page": result_page,
        "result_page_size": result_page_size,
        "result_total_pages": (
            (len(results) + result_page_size - 1) // result_page_size if results else 0
        ),
        "items": [asdict(item) for item in results[start : start + result_page_size]],
    }


def validate_training_draft(
    *,
    dataset_root: Path,
    images: Sequence[str],
    class_labels: Sequence[str],
    family_id: str,
    annotation_source: str,
    selected_candidate_ids: Sequence[str],
    parameters: Mapping[str, Any],
    result_page: int = 1,
    result_page_size: int = 100,
) -> dict[str, Any]:
    family, adapter = _family_adapter(family_id)
    try:
        validated_parameters = adapter.validate_parameters(parameters)
    except ParameterValidationError as exc:
        raise TrainingPlanningError(str(exc)) from exc
    compatibility = analyze_compatibility(
        dataset_root=dataset_root,
        images=images,
        class_labels=class_labels,
        family_id=family_id,
        annotation_source=annotation_source,
        selected_candidate_ids=selected_candidate_ids,
        result_page=result_page,
        result_page_size=result_page_size,
    )
    if not selected_candidate_ids:
        state = "needs_candidates"
    elif compatibility["class_map_errors"]:
        state = "error"
    elif compatibility["compatible_candidates"] == 0:
        state = "needs_review"
    elif compatibility["incompatible_candidates"]:
        state = "needs_review"
    else:
        state = "valid"
    warnings = [
        "A policy-approved local YOLO11 base checkpoint will be required before execution."
    ]
    if compatibility["warning_candidates"]:
        if family_id == SEGMENTATION_FAMILY_ID:
            warnings.append(
                "Some binary masks require deterministic polygon vectorization; segmentation geometry is preserved and never reduced to boxes."
            )
        else:
            warnings.append(
                "Some boxes will be derived or representations deduplicated; review provenance."
            )
    adapter.build_draft_specification(
        annotation_source=annotation_source,
        selected_candidate_ids=list(dict.fromkeys(selected_candidate_ids)),
        parameters=validated_parameters,
    )
    digest_report = build_readiness_report(
        dataset_root,
        images,
        class_labels,
        annotation_source=annotation_source,
        page=1,
        page_size=max(1, len(images)),
    )
    digest_inventory = {item.stable_id: item for item in digest_report.items}
    digest_compatibility = [
        evaluate_candidate(
            dataset_root,
            digest_inventory.get(stable_id),
            stable_id,
            family_id=family_id,
            class_labels=class_labels,
        )
        for stable_id in list(dict.fromkeys(selected_candidate_ids))
    ]
    current_draft_digest = build_training_draft_digest(
        family_id=family_id,
        adapter_id=str(family.training_adapter_id),
        annotation_source=annotation_source,
        selected_candidate_ids=selected_candidate_ids,
        compatibility=digest_compatibility,
        class_digest=frozen_class_map_digest(class_labels),
        parameters=validated_parameters,
    )
    return {
        **compatibility,
        "draft_digest": current_draft_digest,
        "draft_state": state,
        "parameters": validated_parameters,
        "base_checkpoint_local": False,
        "warnings": warnings,
        "errors": list(compatibility["class_map_errors"]),
        "can_start_training": False,
        "execution_available": False,
        "status_message": (
            "Draft is ready for split and snapshot planning."
            if state == "valid"
            else "Draft needs review before split and snapshot planning."
        ),
        "execution_message": "Training execution is not available yet.",
    }

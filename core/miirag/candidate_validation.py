"""Evaluate one registered MIIRAG candidate on the frozen baseline validation set.

This module intentionally performs validation-only comparison. The protected
baseline test split remains reporting-only and is not used for candidate design,
selection, or promotion decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from .lifecycle import ModelVersionRegistry, ModelVersionStatus
from .mask_metrics import (
    _default_model_factory,
    _load_json,
    _load_verified_binary_mask,
    _mask_by_stem,
    _normalise_rel,
    _prediction_union,
    _runtime_environment,
    compute_binary_mask_metrics,
    summarise_mask_metrics,
)
from .splits import load_split_manifest, split_manifest_digest
from .yolo_dataset import verify_binary_black_white_semantics


CANDIDATE_VALIDATION_SCHEMA_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CandidateValidationSpec:
    dataset_root: Path
    candidate_version: str
    baseline_mask_report: Path
    split_manifest: Path
    mask_semantics_report: Path
    output_path: Path
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not self.candidate_version.strip():
            raise ValueError("candidate_version must not be empty.")
        if not str(self.device or "").strip():
            raise ValueError("device must not be empty.")


def _validation_metrics(report: Mapping[str, Any]) -> Mapping[str, Any]:
    roles = report.get("roles")
    if not isinstance(roles, Mapping):
        raise ValueError("Baseline mask report is missing roles.")
    validation = roles.get("validation")
    if not isinstance(validation, Mapping):
        raise ValueError("Baseline mask report is missing validation metrics.")
    return validation


def _prediction_policy(report: Mapping[str, Any]) -> dict[str, Any]:
    raw = report.get("prediction_policy")
    if not isinstance(raw, Mapping):
        raise ValueError("Baseline mask report is missing prediction_policy.")
    required = ("confidence_threshold", "mask_threshold", "image_size")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(
            "Baseline mask report prediction_policy is missing: " + ", ".join(missing)
        )
    return {
        "confidence_threshold": float(raw["confidence_threshold"]),
        "mask_threshold": float(raw["mask_threshold"]),
        "image_size": int(raw["image_size"]),
        "retina_masks": True,
    }


def evaluate_candidate_validation(
    spec: CandidateValidationSpec,
    registry: ModelVersionRegistry,
    *,
    model_factory: Callable[[str], Any] | None = None,
    evaluated_at: datetime | None = None,
    progress_callback: Callable[[float, str, int | None, int | None], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate on the exact frozen baseline validation membership."""

    dataset_root = Path(spec.dataset_root).expanduser().resolve()
    if progress_callback is not None:
        progress_callback(0.0, "Preparing candidate validation", None, None)
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {dataset_root}")

    baseline_report_path = Path(spec.baseline_mask_report).expanduser().resolve()
    baseline_report = _load_json(baseline_report_path, "Baseline mask report")
    manifest = load_split_manifest(Path(spec.split_manifest).expanduser().resolve())
    semantics_report = _load_json(
        Path(spec.mask_semantics_report).expanduser().resolve(),
        "Mask semantics report",
    )

    baseline_version = str(baseline_report.get("version_id", "")).strip()
    if not baseline_version:
        raise ValueError("Baseline mask report is missing version_id.")
    if str(baseline_report.get("source_split_digest", "")).strip() != manifest.source_digest:
        raise ValueError(
            "Baseline mask report and frozen split manifest have different source digests."
        )
    assignment_digest = split_manifest_digest(manifest)
    report_assignment_digest = str(
        baseline_report.get("source_split_manifest_digest", "") or ""
    ).strip()
    if report_assignment_digest and report_assignment_digest != assignment_digest:
        raise ValueError(
            "Baseline mask report and frozen split manifest have different role assignments."
        )
    roles_evaluated = list(baseline_report.get("roles_evaluated") or [])
    if "validation" not in roles_evaluated:
        raise ValueError("Baseline mask report must include validation evaluation.")

    candidate = registry.get(spec.candidate_version)
    if candidate.status is not ModelVersionStatus.CANDIDATE:
        raise ValueError(
            f"Model '{candidate.version_id}' must be in candidate status for comparison."
        )
    if candidate.parent_version != baseline_version:
        raise ValueError(
            "Candidate parent does not match the baseline validation report: "
            f"parent={candidate.parent_version}, baseline={baseline_version}."
        )
    active = registry.active(candidate.model_family)
    if active is None or active.version_id != baseline_version:
        raise ValueError(
            "The baseline referenced by the candidate must still be the active model."
        )

    checkpoint = Path(candidate.checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Candidate checkpoint does not exist: {checkpoint}")

    verify_binary_black_white_semantics(
        semantics_report,
        expected_count=manifest.source_count,
    )
    mask_mapping = _mask_by_stem(semantics_report)
    policy = _prediction_policy(baseline_report)

    image_paths: list[Path] = []
    ground_truth: dict[str, Any] = {}
    for image_id in manifest.validation:
        image_path = dataset_root / _normalise_rel(image_id)
        if not image_path.is_file():
            raise FileNotFoundError(f"Frozen validation image does not exist: {image_path}")
        mask_rel = mask_mapping.get(image_path.stem)
        if mask_rel is None:
            raise ValueError(f"No verified ground-truth mask found for '{image_id}'.")
        ground_truth[_normalise_rel(image_id)] = _load_verified_binary_mask(
            dataset_root / mask_rel
        )
        image_paths.append(image_path)

    factory = model_factory or _default_model_factory
    model = factory(str(checkpoint))
    total_images = len(manifest.validation)
    if progress_callback is not None:
        progress_callback(10.0, "Candidate model loaded", 0, total_images)
    results = model.predict(
        source=[str(path) for path in image_paths],
        stream=True,
        conf=policy["confidence_threshold"],
        imgsz=policy["image_size"],
        device=spec.device,
        retina_masks=True,
        verbose=False,
    )

    per_image = []
    result_count = 0
    for expected_id, result in zip(manifest.validation, results):
        result_count += 1
        normalized_id = _normalise_rel(expected_id)
        truth = ground_truth[normalized_id]
        predicted = _prediction_union(
            result,
            truth.shape,
            mask_threshold=policy["mask_threshold"],
        )
        per_image.append(
            compute_binary_mask_metrics(normalized_id, truth, predicted)
        )
        if progress_callback is not None:
            fraction = result_count / max(1, total_images)
            progress_callback(
                10.0 + 85.0 * fraction,
                "Evaluating candidate validation images",
                result_count,
                total_images,
            )
    if result_count != len(manifest.validation):
        raise RuntimeError(
            f"Model returned {result_count} results for "
            f"{len(manifest.validation)} validation images."
        )

    candidate_metrics = summarise_mask_metrics(per_image)
    baseline_metrics = dict(_validation_metrics(baseline_report))

    delta_keys = (
        "mean_iou",
        "global_iou",
        "mean_dice",
        "global_dice",
        "mean_pixel_precision",
        "mean_pixel_recall",
    )
    deltas = {
        key: float(candidate_metrics[key]) - float(baseline_metrics[key])
        for key in delta_keys
        if key in candidate_metrics and key in baseline_metrics
    }
    if (
        "zero_prediction_count" in candidate_metrics
        and "zero_prediction_count" in baseline_metrics
    ):
        deltas["zero_prediction_count"] = (
            int(candidate_metrics["zero_prediction_count"])
            - int(baseline_metrics["zero_prediction_count"])
        )

    report = {
        "schema_version": CANDIDATE_VALIDATION_SCHEMA_VERSION,
        "evaluated_at": (evaluated_at or datetime.now(timezone.utc)).isoformat(),
        "baseline_version": baseline_version,
        "candidate_version": candidate.version_id,
        "candidate_parent_version": candidate.parent_version,
        "candidate_status": candidate.status.value,
        "source_split_digest": manifest.source_digest,
        "source_split_manifest_digest": assignment_digest,
        "validation_image_count": len(manifest.validation),
        "baseline_mask_report": str(baseline_report_path),
        "baseline_mask_report_sha256": _sha256_file(baseline_report_path),
        "candidate_checkpoint": str(checkpoint),
        "candidate_checkpoint_sha256": _sha256_file(checkpoint),
        "prediction_policy": {
            **policy,
            "device": spec.device,
            "policy_source": "baseline_mask_report",
        },
        "baseline_validation": baseline_metrics,
        "candidate_validation": candidate_metrics,
        "candidate_minus_baseline": deltas,
        "promotion_decision": "not_evaluated",
        "decision_note": (
            "Validation comparison only. No promotion/rejection rule is applied by "
            "this command; the protected test split is not evaluated."
        ),
        "runtime_environment": _runtime_environment(),
    }

    destination = Path(spec.output_path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"Candidate validation report already exists at '{destination}'. "
            "Use a new path or remove the disposable previous report explicitly."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(destination)
    if progress_callback is not None:
        progress_callback(100.0, "Candidate validation ready", total_images, total_images)
    return report

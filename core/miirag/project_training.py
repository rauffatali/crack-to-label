"""Configuration-driven baseline training for teammate MIIRAG experiments."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping

from .baseline_training import BaselineTrainingSpec, train_and_register_baseline
from .lifecycle import ModelVersionRegistry, ModelVersionStatus
from .mask_metrics import BaselineMaskEvaluationSpec, evaluate_baseline_masks
from .project_config import REPO_ROOT, resolve_project_config


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_component(value: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Unable to derive a model version identifier.")
    return cleaned


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return payload


def default_baseline_version(config: Mapping[str, Any]) -> str:
    dataset = dict(config.get("dataset") or {})
    model = dict(config.get("model") or {})
    profile = _safe_component(str(dataset.get("profile", "dataset")))
    checkpoint = _safe_component(Path(str(model.get("pretrained", "model"))).stem)
    return f"{profile}-{checkpoint}-v0"


def baseline_split_path(config: Mapping[str, Any], dataset: Path) -> Path:
    profile = dict(config.get("dataset_profile") or {})
    pinned = str(profile.get("baseline_split_manifest", "") or "").strip()
    if pinned:
        path = Path(pinned).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()
    return dataset / "output" / "miirag" / "baseline_split.json"


def _next_retrain_version(
    config: Mapping[str, Any],
    registry: ModelVersionRegistry,
    training_root: Path,
) -> str:
    """Return a never-overwriting V0 identifier for an explicit retraining run."""

    base = default_baseline_version(config)
    registered = {entry.version_id for entry in registry.versions()}

    def available(candidate: str) -> bool:
        return candidate not in registered and not (training_root / candidate).exists()

    if available(base):
        return base
    revision = 2
    while True:
        candidate = f"{base}-r{revision}"
        if available(candidate):
            return candidate
        revision += 1


@dataclass(frozen=True)
class ProjectBaselineResult:
    version_id: str
    checkpoint_path: Path
    report_path: Path
    mask_metrics_path: Path
    validation_metrics: Mapping[str, float]
    test_metrics: Mapping[str, float]
    validation_mask_metrics: Mapping[str, Any]
    test_mask_metrics: Mapping[str, Any]
    training_reused: bool
    mask_evaluation_reused: bool
    retrained: bool = False
    previous_active_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "checkpoint_path": str(self.checkpoint_path),
            "report_path": str(self.report_path),
            "mask_metrics_path": str(self.mask_metrics_path),
            "validation_metrics": dict(self.validation_metrics),
            "test_metrics": dict(self.test_metrics),
            "validation_mask_metrics": dict(self.validation_mask_metrics),
            "test_mask_metrics": dict(self.test_mask_metrics),
            "training_reused": self.training_reused,
            "mask_evaluation_reused": self.mask_evaluation_reused,
            "retrained": self.retrained,
            "previous_active_version": self.previous_active_version,
        }


def train_configured_baseline(
    config: Mapping[str, Any] | None = None,
    *,
    version_id: str | None = None,
    retrain: bool = False,
) -> ProjectBaselineResult:
    """Train/register V0 and produce the fixed raster IoU/Dice baseline report.

    Normal first-run behavior is restart-safe: if the same configured V0 is
    already active, training is reused and only a missing raster report is
    computed.

    When ``retrain=True`` and an active model already exists, MIIRAG deliberately
    starts a *new* baseline run from the configured pretrained checkpoint. The
    current active model stays untouched until the new training and raster
    evaluation both finish successfully. The new baseline is then registered as
    a candidate and promoted atomically through the normal lifecycle, so the
    previous active checkpoint is preserved as ``superseded`` and remains
    available for rollback. No existing checkpoint or training directory is
    overwritten.
    """

    resolved = dict(config or resolve_project_config())
    dataset_cfg = dict(resolved.get("dataset") or {})
    model_cfg = dict(resolved.get("model") or {})
    train_cfg = dict(resolved.get("baseline_training") or {})

    dataset_raw = str(dataset_cfg.get("path", "") or "").strip()
    if not dataset_raw:
        raise ValueError("Dataset path is not configured.")
    dataset = Path(dataset_raw).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")

    model_family = str(model_cfg.get("family", "yolo-segmentation") or "").strip()
    if model_family != "yolo-segmentation":
        raise ValueError(
            "The first MIIRAG trainable baseline currently supports model.family='yolo-segmentation'."
        )
    pretrained = str(model_cfg.get("pretrained", "yolo11n-seg.pt") or "").strip()
    if not pretrained:
        raise ValueError("model.pretrained must not be empty.")

    workspace = dataset / "output" / "miirag"
    prepared = workspace / "v0_yolo_seg"
    data_config = prepared / "data.yaml"
    preparation_report = prepared / "preparation_report.json"
    semantics_report = workspace / "mask_semantics.json"
    split_manifest = baseline_split_path(resolved, dataset)
    for required in (data_config, preparation_report, semantics_report, split_manifest):
        if not required.is_file():
            raise FileNotFoundError(
                f"The configured dataset is not fully prepared: missing {required}. "
                "Run `python -m miirag prepare` first."
            )

    epochs = int(train_cfg.get("epochs", 50))
    image_size = int(train_cfg.get("image_size", 640))
    batch_size = int(train_cfg.get("batch_size", 2))
    workers = int(train_cfg.get("workers", 0))
    seed = int(train_cfg.get("seed", 42))
    device = str(train_cfg.get("device", "cpu") or "").strip() or "cpu"
    if epochs <= 0 or image_size <= 0 or batch_size <= 0 or workers < 0:
        raise ValueError("Invalid baseline_training values in MIIRAG configuration.")

    training_root = workspace / "training"
    registry = ModelVersionRegistry(workspace / "models")
    active = registry.active(model_family)
    effective_retrain = bool(retrain and active is not None)
    previous_active_version = active.version_id if effective_retrain and active is not None else None

    if effective_retrain:
        selected_version = _safe_component(
            version_id or _next_retrain_version(resolved, registry, training_root)
        )
    else:
        selected_version = _safe_component(version_id or default_baseline_version(resolved))

    training_reused = False
    retrain_outcome = None
    staging_root: Path | None = None

    if effective_retrain:
        # Train against an isolated registry. This lets the proven baseline trainer
        # keep its "never overwrite an active model" invariant while the real
        # registry continues serving the current active checkpoint.
        staging_root = workspace / "models" / ".baseline-retrain-staging" / selected_version
        if staging_root.exists():
            shutil.rmtree(staging_root)
        staging_registry = ModelVersionRegistry(staging_root)
        try:
            retrain_outcome = train_and_register_baseline(
                BaselineTrainingSpec(
                    version_id=selected_version,
                    pretrained_checkpoint=pretrained,
                    data_config=data_config,
                    preparation_report=preparation_report,
                    output_dir=training_root,
                    epochs=epochs,
                    image_size=image_size,
                    batch_size=batch_size,
                    device=device,
                    seed=seed,
                    workers=workers,
                    model_family=model_family,
                ),
                staging_registry,
            )
            checkpoint_path = retrain_outcome.checkpoint_path
            report_path = retrain_outcome.report_path
            validation_metrics = retrain_outcome.validation_metrics
            test_metrics = retrain_outcome.test_metrics
        finally:
            if staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)
    elif active is None:
        outcome = train_and_register_baseline(
            BaselineTrainingSpec(
                version_id=selected_version,
                pretrained_checkpoint=pretrained,
                data_config=data_config,
                preparation_report=preparation_report,
                output_dir=training_root,
                epochs=epochs,
                image_size=image_size,
                batch_size=batch_size,
                device=device,
                seed=seed,
                workers=workers,
                model_family=model_family,
            ),
            registry,
        )
        checkpoint_path = outcome.checkpoint_path
        report_path = outcome.report_path
        validation_metrics = outcome.validation_metrics
        test_metrics = outcome.test_metrics
    else:
        if active.version_id != selected_version:
            raise ValueError(
                f"Model family '{model_family}' already has active version '{active.version_id}'. "
                "Use Retrain V0 to create a new versioned baseline, or keep the existing experiment."
            )
        checkpoint_path = Path(active.checkpoint_path).expanduser().resolve()
        report_path = training_root / selected_version / "miirag_baseline_report.json"
        baseline_payload = _load_json(report_path, "Existing V0 baseline report")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Registered V0 checkpoint does not exist: {checkpoint_path}")
        if str(baseline_payload.get("source_split_digest", "")) != str(active.metadata.get("source_split_digest", "")):
            raise ValueError("Existing V0 report and registry entry have different source split digests.")
        validation_metrics = dict(baseline_payload.get("validation_metrics") or {})
        test_metrics = dict(baseline_payload.get("untouched_test_metrics") or {})
        training_reused = True

    mask_metrics_path = training_root / selected_version / "miirag_mask_metrics.json"
    mask_evaluation_reused = mask_metrics_path.is_file()
    if mask_evaluation_reused:
        mask_report = _load_json(mask_metrics_path, "Existing V0 mask metrics report")
    else:
        mask_report = evaluate_baseline_masks(
            BaselineMaskEvaluationSpec(
                dataset_root=dataset,
                baseline_report=report_path,
                split_manifest=split_manifest,
                mask_semantics_report=semantics_report,
                output_path=mask_metrics_path,
                image_size=image_size,
                device=device,
            )
        )

    # Only after the new baseline and its raster evaluation are complete do we
    # touch the real registry. A failed retraining run therefore leaves the
    # currently active model untouched.
    if effective_retrain:
        assert retrain_outcome is not None
        candidate_metadata = {
            **dict(retrain_outcome.registry_entry.metadata),
            "baseline_retrain": True,
            "retrained_from": previous_active_version,
        }
        candidate_entry = replace(
            retrain_outcome.registry_entry,
            status=ModelVersionStatus.CANDIDATE,
            metadata=candidate_metadata,
        )
        registry.register(candidate_entry)
        registry.promote(
            selected_version,
            reason=f"V0 baseline retrained from {previous_active_version}",
        )

    roles = dict(mask_report.get("roles") or {})
    return ProjectBaselineResult(
        version_id=selected_version,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        mask_metrics_path=mask_metrics_path,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        validation_mask_metrics=dict(roles.get("validation") or {}),
        test_mask_metrics=dict(roles.get("test") or {}),
        training_reused=training_reused,
        mask_evaluation_reused=mask_evaluation_reused,
        retrained=effective_retrain,
        previous_active_version=previous_active_version,
    )

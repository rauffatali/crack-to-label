"""Reproducible V0 baseline training and protected evaluation for MIIRAG.

This module owns the first real model-training step in the Human Loop.  It keeps
checkpoint selection and formal testing separate: Ultralytics trains on the
prepared ``train`` split and selects ``best.pt`` using ``val``; only after that
checkpoint exists do we load it again and evaluate ``val`` and the protected
``test`` split explicitly.

Nothing is registered in the MIIRAG model lifecycle until training, validation,
test evaluation, and report persistence have all completed successfully.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from core.miirag.lifecycle import (
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)


BASELINE_REPORT_SCHEMA_VERSION = 1
DEFAULT_MODEL_FAMILY = "yolo-segmentation"
DEFAULT_ADAPTER_ID = "ultralytics-yolo-segmentation"


@dataclass(frozen=True)
class BaselineTrainingSpec:
    """Configuration for one reproducible V0 baseline training run."""

    version_id: str
    pretrained_checkpoint: str
    data_config: Path
    preparation_report: Path
    output_dir: Path
    epochs: int = 50
    image_size: int = 640
    batch_size: int | None = None
    device: str | None = None
    seed: int = 42
    workers: int = 0
    model_family: str = DEFAULT_MODEL_FAMILY
    adapter_id: str = DEFAULT_ADAPTER_ID

    def __post_init__(self) -> None:
        for field_name in ("version_id", "pretrained_checkpoint", "model_family", "adapter_id"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must not be empty.")
        if any(separator in self.version_id for separator in ("/", "\\")):
            raise ValueError("version_id must be a simple identifier, not a path.")
        if self.epochs <= 0:
            raise ValueError("epochs must be greater than zero.")
        if self.image_size <= 0:
            raise ValueError("image_size must be greater than zero.")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero when provided.")
        if self.workers < 0:
            raise ValueError("workers cannot be negative.")


@dataclass(frozen=True)
class BaselineTrainingOutcome:
    """Artifacts produced after a successful V0 baseline run."""

    checkpoint_path: Path
    report_path: Path
    validation_metrics: Mapping[str, float]
    test_metrics: Mapping[str, float]
    registry_entry: ModelVersionEntry


def _load_preparation_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Preparation report must be a JSON object.")
    return payload


def validate_prepared_dataset(spec: BaselineTrainingSpec) -> dict[str, Any]:
    """Validate the prepared YOLO view before starting any expensive training."""

    data_config = Path(spec.data_config).expanduser().resolve()
    preparation_report = Path(spec.preparation_report).expanduser().resolve()
    if not data_config.is_file():
        raise FileNotFoundError(f"YOLO data.yaml does not exist: {data_config}")
    if not preparation_report.is_file():
        raise FileNotFoundError(f"Dataset preparation report does not exist: {preparation_report}")

    report = _load_preparation_report(preparation_report)
    source_count = int(report.get("source_count", -1))
    source_digest = str(report.get("source_split_digest", "")).strip()
    roles = report.get("roles")
    if source_count <= 0 or not source_digest or not isinstance(roles, Mapping):
        raise ValueError("Preparation report is missing source count, split digest, or role summaries.")

    counts: dict[str, int] = {}
    for role in ("train", "validation", "test"):
        value = roles.get(role)
        if not isinstance(value, Mapping):
            raise ValueError(f"Preparation report is missing the '{role}' role.")
        count = int(value.get("image_count", -1))
        if count <= 0:
            raise ValueError(f"Prepared '{role}' split must contain at least one image.")
        counts[role] = count

    if sum(counts.values()) != source_count:
        raise ValueError("Prepared train/validation/test counts do not match source_count.")

    class_names = report.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Preparation report must contain at least one class name.")

    return report


def _numeric_metrics(result: Any) -> dict[str, float]:
    """Extract only numeric metrics from an Ultralytics validation result."""

    raw = getattr(result, "results_dict", None)
    if not isinstance(raw, Mapping):
        return {}

    metrics: dict[str, float] = {}
    for key, value in raw.items():
        try:
            metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return metrics


def _default_model_factory(checkpoint: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - full ML environment only
        raise ImportError(
            "Ultralytics is required for real V0 training. Install the Crack-to-Label "
            "project dependencies before running the baseline training command."
        ) from exc
    return YOLO(checkpoint)


def _write_report(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def train_and_register_baseline(
    spec: BaselineTrainingSpec,
    registry: ModelVersionRegistry,
    *,
    model_factory: Callable[[str], Any] | None = None,
    created_at: datetime | None = None,
) -> BaselineTrainingOutcome:
    """Train V0, evaluate the protected test split, then register it as active.

    The registry is intentionally updated last.  A failed training run, missing
    checkpoint, failed validation, failed untouched-test evaluation, or failed
    report write therefore cannot create a partially registered baseline.
    """

    preparation = validate_prepared_dataset(spec)

    if registry.active(spec.model_family) is not None:
        raise ValueError(
            f"Model family '{spec.model_family}' already has an active version; "
            "a baseline run must not overwrite it."
        )
    try:
        registry.get(spec.version_id)
    except KeyError:
        pass
    else:
        raise ValueError(f"Model version '{spec.version_id}' is already registered.")

    output_root = Path(spec.output_dir).expanduser().resolve()
    run_dir = output_root / spec.version_id
    if run_dir.exists():
        raise FileExistsError(
            f"Training output already exists at '{run_dir}'. Use a new version_id instead of overwriting it."
        )

    factory = model_factory or _default_model_factory
    model = factory(spec.pretrained_checkpoint)
    train_kwargs: dict[str, Any] = {
        "data": str(Path(spec.data_config).expanduser().resolve()),
        "epochs": spec.epochs,
        "imgsz": spec.image_size,
        "project": str(output_root),
        "name": spec.version_id,
        "exist_ok": False,
        "seed": spec.seed,
        "deterministic": True,
        "workers": spec.workers,
        "plots": True,
        "val": True,
    }
    if spec.batch_size is not None:
        train_kwargs["batch"] = spec.batch_size
    if spec.device:
        train_kwargs["device"] = spec.device

    train_result = model.train(**train_kwargs)
    actual_run_dir = Path(getattr(train_result, "save_dir", run_dir)).expanduser().resolve()
    checkpoint = actual_run_dir / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise RuntimeError(
            "YOLO training completed without producing the expected weights/best.pt checkpoint."
        )

    # Reload best.pt so formal evaluation cannot accidentally use last-epoch weights.
    best_model = factory(str(checkpoint))
    eval_kwargs: dict[str, Any] = {
        "data": str(Path(spec.data_config).expanduser().resolve()),
        "imgsz": spec.image_size,
        "workers": spec.workers,
        "plots": False,
    }
    if spec.device:
        eval_kwargs["device"] = spec.device

    validation_result = best_model.val(split="val", **eval_kwargs)
    test_result = best_model.val(split="test", **eval_kwargs)
    validation_metrics = _numeric_metrics(validation_result)
    test_metrics = _numeric_metrics(test_result)
    if not validation_metrics:
        raise RuntimeError("Validation completed without numeric metrics.")
    if not test_metrics:
        raise RuntimeError("Untouched-test evaluation completed without numeric metrics.")

    now = created_at or datetime.now(timezone.utc)
    roles = preparation["roles"]
    report_payload = {
        "schema_version": BASELINE_REPORT_SCHEMA_VERSION,
        "created_at": now.isoformat(),
        "version_id": spec.version_id,
        "model_family": spec.model_family,
        "adapter_id": spec.adapter_id,
        "pretrained_checkpoint": spec.pretrained_checkpoint,
        "checkpoint_path": str(checkpoint),
        "data_config": str(Path(spec.data_config).expanduser().resolve()),
        "preparation_report": str(Path(spec.preparation_report).expanduser().resolve()),
        "source_split_digest": preparation["source_split_digest"],
        "source_count": int(preparation["source_count"]),
        "roles": {
            role: {"image_count": int(roles[role]["image_count"])}
            for role in ("train", "validation", "test")
        },
        "training": {
            "epochs": spec.epochs,
            "image_size": spec.image_size,
            "batch_size": spec.batch_size,
            "device": spec.device,
            "seed": spec.seed,
            "workers": spec.workers,
            "checkpoint_selection_split": "validation",
            "untouched_test_used_during_training": False,
        },
        "validation_metrics": validation_metrics,
        "untouched_test_metrics": test_metrics,
    }
    report_path = _write_report(actual_run_dir / "miirag_baseline_report.json", report_payload)

    registry_metrics = {
        **{f"validation/{key}": value for key, value in validation_metrics.items()},
        **{f"test/{key}": value for key, value in test_metrics.items()},
    }
    entry = ModelVersionEntry(
        version_id=spec.version_id,
        model_family=spec.model_family,
        adapter_id=spec.adapter_id,
        checkpoint_path=str(checkpoint),
        parent_version=None,
        created_at=now,
        status=ModelVersionStatus.ACTIVE,
        metrics=registry_metrics,
        metadata={
            "baseline": True,
            "pretrained_checkpoint": spec.pretrained_checkpoint,
            "baseline_report": str(report_path),
            "source_split_digest": preparation["source_split_digest"],
            "train_count": int(roles["train"]["image_count"]),
            "validation_count": int(roles["validation"]["image_count"]),
            "test_count": int(roles["test"]["image_count"]),
        },
    )
    registry.register(entry)

    return BaselineTrainingOutcome(
        checkpoint_path=checkpoint,
        report_path=report_path,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        registry_entry=entry,
    )

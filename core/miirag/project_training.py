"""Configuration-driven baseline training for teammate MIIRAG experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping

from .baseline_training import BaselineTrainingSpec, train_and_register_baseline
from .lifecycle import ModelVersionRegistry
from .project_config import resolve_project_config


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_component(value: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Unable to derive a model version identifier.")
    return cleaned


def default_baseline_version(config: Mapping[str, Any]) -> str:
    dataset = dict(config.get("dataset") or {})
    model = dict(config.get("model") or {})
    profile = _safe_component(str(dataset.get("profile", "dataset")))
    checkpoint = _safe_component(Path(str(model.get("pretrained", "model"))).stem)
    return f"{profile}-{checkpoint}-v0"


@dataclass(frozen=True)
class ProjectBaselineResult:
    version_id: str
    checkpoint_path: Path
    report_path: Path
    validation_metrics: Mapping[str, float]
    test_metrics: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "checkpoint_path": str(self.checkpoint_path),
            "report_path": str(self.report_path),
            "validation_metrics": dict(self.validation_metrics),
            "test_metrics": dict(self.test_metrics),
        }


def train_configured_baseline(
    config: Mapping[str, Any] | None = None,
    *,
    version_id: str | None = None,
) -> ProjectBaselineResult:
    """Train/register V0 using the prepared dataset and shared/local MIIRAG config."""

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
    if not data_config.is_file() or not preparation_report.is_file():
        raise FileNotFoundError(
            "The configured dataset has not been prepared. Run `python -m miirag prepare` first."
        )

    epochs = int(train_cfg.get("epochs", 50))
    image_size = int(train_cfg.get("image_size", 640))
    batch_size = int(train_cfg.get("batch_size", 2))
    workers = int(train_cfg.get("workers", 0))
    seed = int(train_cfg.get("seed", 42))
    device = str(train_cfg.get("device", "cpu") or "").strip() or None
    if epochs <= 0 or image_size <= 0 or batch_size <= 0 or workers < 0:
        raise ValueError("Invalid baseline_training values in MIIRAG configuration.")

    selected_version = _safe_component(version_id or default_baseline_version(resolved))
    registry = ModelVersionRegistry(workspace / "models")
    spec = BaselineTrainingSpec(
        version_id=selected_version,
        pretrained_checkpoint=pretrained,
        data_config=data_config,
        preparation_report=preparation_report,
        output_dir=workspace / "training",
        epochs=epochs,
        image_size=image_size,
        batch_size=batch_size,
        device=device,
        seed=seed,
        workers=workers,
        model_family=model_family,
    )
    outcome = train_and_register_baseline(spec, registry)
    return ProjectBaselineResult(
        version_id=selected_version,
        checkpoint_path=outcome.checkpoint_path,
        report_path=outcome.report_path,
        validation_metrics=outcome.validation_metrics,
        test_metrics=outcome.test_metrics,
    )

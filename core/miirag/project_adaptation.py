"""Configuration-driven Human Loop adaptation preparation.

MIIRAG owns feedback selection, freezing and lineage.  Trainer owns training.
The public Human Loop workflow therefore calls ``prepare_configured_adaptation``
and hands the resulting immutable feedback dataset and parent checkpoint to the
standalone Trainer.  ``create_configured_candidate`` remains as a legacy helper
for backwards-compatible tests/scripts but is no longer used by the UI.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .feedback_dataset import prepare_feedback_yolo_dataset
from .feedback_split import (
    FeedbackSplitConfig,
    build_feedback_split_manifest,
    load_feedback_split_manifest,
    save_feedback_split_manifest,
)
from .project_config import resolve_project_config
from .service import HumanLoopService
from .store import FrozenFeedbackBatch
from .training import CandidateTrainingCoordinator, CandidateTrainingSpec

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(value: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Unable to derive a safe MIIRAG identifier.")
    return cleaned


def _next_candidate_version(service: HumanLoopService, parent_version: str) -> str:
    existing = {entry.version_id for entry in service.model_registry.versions()}
    base = f"{_safe(parent_version)}-adapt"
    for index in range(1, 1000):
        candidate = f"{base}-{index:03d}"
        if candidate not in existing:
            return candidate
    raise ValueError("Unable to allocate a new candidate version identifier.")


def _batch_used(service: HumanLoopService, batch_id: str) -> bool:
    return any(
        str(entry.metadata.get("feedback_batch_id", "") or "") == batch_id
        for entry in service.model_registry.versions()
    )


def _recoverable_batch(service: HumanLoopService, model_version: str) -> FrozenFeedbackBatch | None:
    unused = [
        batch
        for batch in service.feedback_store.frozen_batches(model_version)
        if not _batch_used(service, batch.batch_id)
    ]
    return unused[-1] if unused else None


def _write_snapshot(path: Path, config: Mapping[str, Any], batch: FrozenFeedbackBatch) -> None:
    payload = {
        "schema_version": 2,
        "batch": batch.to_dict(),
        "project_config": dict(config),
        "training_owner": "standalone-trainer",
        "note": (
            "Frozen before Trainer hand-off. MIIRAG owns feedback membership and "
            "evaluation policy; Trainer owns execution parameters and checkpoints."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_batch = dict(existing.get("batch") or {}) if isinstance(existing, dict) else {}
        if str(existing_batch.get("batch_id", "")) != batch.batch_id:
            raise ValueError("Existing experiment snapshot belongs to a different feedback batch.")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class PreparedAdaptationResult:
    """Immutable MIIRAG-to-Trainer hand-off before any model training starts."""

    parent_version: str
    parent_checkpoint: Path
    batch_id: str
    experiment_snapshot: Path
    feedback_split: Path
    feedback_dataset: Path
    candidate_version: str
    train_count: int
    validation_count: int
    feedback_outcomes: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_version": self.parent_version,
            "parent_checkpoint": str(self.parent_checkpoint),
            "batch_id": self.batch_id,
            "experiment_snapshot": str(self.experiment_snapshot),
            "feedback_split": str(self.feedback_split),
            "feedback_dataset": str(self.feedback_dataset),
            "candidate_version": self.candidate_version,
            "train_count": self.train_count,
            "validation_count": self.validation_count,
            "feedback_outcomes": dict(self.feedback_outcomes),
        }


@dataclass(frozen=True)
class ProjectAdaptationResult:
    parent_version: str
    batch_id: str
    experiment_snapshot: Path
    feedback_split: Path
    feedback_dataset: Path
    candidate_version: str
    checkpoint_path: Path
    train_count: int
    validation_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_version": self.parent_version,
            "batch_id": self.batch_id,
            "experiment_snapshot": str(self.experiment_snapshot),
            "feedback_split": str(self.feedback_split),
            "feedback_dataset": str(self.feedback_dataset),
            "candidate_version": self.candidate_version,
            "checkpoint_path": str(self.checkpoint_path),
            "train_count": self.train_count,
            "validation_count": self.validation_count,
        }


def prepare_configured_adaptation(
    config: Mapping[str, Any] | None = None,
    *,
    candidate_version: str | None = None,
    batch_id: str | None = None,
) -> PreparedAdaptationResult:
    """Freeze/reuse feedback and build a Trainer-ready dataset without training.

    This is the authoritative Human Loop preparation boundary. It is safe to
    call before opening Trainer because it performs no model deserialization,
    optimisation or checkpoint registration.
    """
    resolved = dict(config or resolve_project_config())
    dataset_cfg = dict(resolved.get("dataset") or {})
    profile = dict(resolved.get("dataset_profile") or {})
    adaptation = dict(resolved.get("adaptation") or {})
    dataset_raw = str(dataset_cfg.get("path", "") or "").strip()
    if not dataset_raw:
        raise ValueError("Dataset path is not configured.")
    dataset = Path(dataset_raw).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")
    service = HumanLoopService(dataset / "output" / "miirag")
    active = service.model_registry.active("yolo-segmentation")
    if active is None:
        raise ValueError("No active YOLO segmentation baseline is registered.")
    base_checkpoint = Path(active.checkpoint_path).expanduser().resolve()
    if not base_checkpoint.is_file():
        raise FileNotFoundError(f"Active checkpoint does not exist: {base_checkpoint}")

    batches = service.feedback_store.frozen_batches(active.version_id)
    if batch_id:
        batch = next((item for item in batches if item.batch_id == batch_id), None)
        if batch is None:
            raise ValueError(f"Frozen feedback batch '{batch_id}' does not exist for {active.version_id}.")
        if _batch_used(service, batch.batch_id):
            raise ValueError(f"Frozen feedback batch '{batch.batch_id}' is already attached to a model version.")
    else:
        batch = _recoverable_batch(service, active.version_id)
        if batch is None:
            status = service.feedback_status(active.version_id)
            if not status.ready:
                raise ValueError(
                    "Human Loop feedback is not ready: "
                    f"eligible={status.eligible_records}/{status.threshold}, "
                    f"corrected={status.corrected_records}/{status.minimum_corrected}."
                )
            batch = service.freeze_feedback_batch(active.version_id)

    snapshot_path = service.root / "experiments" / f"{_safe(batch.batch_id)}.json"
    _write_snapshot(snapshot_path, resolved, batch)
    split_path = service.root / "feedback" / "splits" / f"{_safe(batch.batch_id)}-split.json"
    if split_path.exists():
        feedback_split = load_feedback_split_manifest(split_path)
        feedback_split.verify_batch(batch)
    else:
        feedback_split = build_feedback_split_manifest(
            batch,
            FeedbackSplitConfig(
                train_fraction=0.80,
                validation_fraction=0.20,
                seed=int(adaptation.get("seed", 42)),
            ),
        )
        save_feedback_split_manifest(split_path, feedback_split)

    feedback_dataset = service.root / "feedback_datasets" / _safe(batch.batch_id)
    class_names = tuple(str(item) for item in (profile.get("class_names") or ["crack"]))
    if len(class_names) != 1:
        raise ValueError("The current MIIRAG YOLO feedback adapter supports one foreground class.")
    if not (feedback_dataset / "data.yaml").is_file():
        prepare_feedback_yolo_dataset(
            dataset,
            service.feedback_store,
            batch,
            feedback_split,
            feedback_dataset,
            class_names=class_names,
        )

    selected_version = _safe(candidate_version or _next_candidate_version(service, active.version_id))
    selected_records = {
        record.feedback_session_id: record
        for record in service.feedback_store.records(active.version_id)
        if record.feedback_session_id in set(batch.feedback_session_ids)
    }
    outcome_counts: dict[str, int] = {}
    for session_id in batch.feedback_session_ids:
        record = selected_records.get(session_id)
        if record is None:
            continue
        key = record.outcome.value
        outcome_counts[key] = outcome_counts.get(key, 0) + 1

    return PreparedAdaptationResult(
        parent_version=active.version_id,
        parent_checkpoint=base_checkpoint,
        batch_id=batch.batch_id,
        experiment_snapshot=snapshot_path,
        feedback_split=split_path,
        feedback_dataset=feedback_dataset,
        candidate_version=selected_version,
        train_count=len(feedback_split.train_session_ids),
        validation_count=len(feedback_split.validation_session_ids),
        feedback_outcomes=outcome_counts,
    )


def create_configured_candidate(
    config: Mapping[str, Any] | None = None,
    *,
    candidate_version: str | None = None,
    batch_id: str | None = None,
) -> ProjectAdaptationResult:
    """Legacy script/test path: prepare feedback, then train directly.

    New product flows MUST use ``prepare_configured_adaptation`` and the
    standalone Trainer. Keeping this helper avoids breaking existing scripted
    experiments while the user-facing architecture has one training owner.
    """
    resolved = dict(config or resolve_project_config())
    adaptation = dict(resolved.get("adaptation") or {})
    prepared = prepare_configured_adaptation(
        resolved,
        candidate_version=candidate_version,
        batch_id=batch_id,
    )
    dataset_cfg = dict(resolved.get("dataset") or {})
    dataset = Path(str(dataset_cfg.get("path", ""))).expanduser().resolve()
    service = HumanLoopService(dataset / "output" / "miirag")
    active = service.model_registry.get(prepared.parent_version)
    batch = next(
        item
        for item in service.feedback_store.frozen_batches(active.version_id)
        if item.batch_id == prepared.batch_id
    )
    feedback_split = load_feedback_split_manifest(prepared.feedback_split)
    outcome = CandidateTrainingCoordinator(
        service.adapter_registry,
        service.model_registry,
    ).train_candidate(
        CandidateTrainingSpec(
            model_family=active.model_family,
            candidate_version=prepared.candidate_version,
            parent_version=active.version_id,
            base_checkpoint=prepared.parent_checkpoint,
            data_config=prepared.feedback_dataset / "data.yaml",
            output_dir=service.root / "training",
            epochs=int(adaptation.get("epochs", 10)),
            image_size=int(adaptation.get("image_size", 640)),
            batch_size=int(adaptation.get("batch_size", 2)),
            device=str(adaptation.get("device", "cpu") or "").strip() or None,
            extra_args={
                "workers": int(adaptation.get("workers", 0)),
                "seed": int(adaptation.get("seed", 42)),
            },
        ),
        batch,
        feedback_split,
    )
    return ProjectAdaptationResult(
        parent_version=prepared.parent_version,
        batch_id=prepared.batch_id,
        experiment_snapshot=prepared.experiment_snapshot,
        feedback_split=prepared.feedback_split,
        feedback_dataset=prepared.feedback_dataset,
        candidate_version=outcome.model_entry.version_id,
        checkpoint_path=Path(outcome.model_entry.checkpoint_path),
        train_count=prepared.train_count,
        validation_count=prepared.validation_count,
    )

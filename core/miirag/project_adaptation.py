"""Configuration-driven Human Loop adaptation preparation.

MIIRAG owns feedback selection, freezing and lineage. Trainer owns training.
Task Barbosa makes the preparation boundary campaign-aware: one model-bound
campaign may contribute reviewed examples from several compatible datasets, but
only the exact frozen records are materialized for Trainer and every record keeps
its source provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .campaigns import ReviewCampaignStore
from .feedback_dataset_multisource import (
    feedback_signals_for_record,
    prepare_multisource_feedback_yolo_dataset,
)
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
from .workspace_lock import shared_workspace_lock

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


def _cancelled_campaign_ids(service: HumanLoopService) -> set[str]:
    """Return cancellation markers used to exclude retired campaign batches."""

    loader = getattr(service.feedback_store, "_cancelled_campaign_ids", None)
    if not callable(loader):
        return set()
    return {str(value) for value in loader() if str(value).strip()}


def _recoverable_batch(service: HumanLoopService, model_version: str) -> FrozenFeedbackBatch | None:
    cancelled = _cancelled_campaign_ids(service)
    unused = [
        batch
        for batch in service.feedback_store.frozen_batches(model_version)
        if not _batch_used(service, batch.batch_id)
        and (batch.campaign_id is None or str(batch.campaign_id) not in cancelled)
    ]
    return unused[-1] if unused else None


def _write_snapshot(path: Path, config: Mapping[str, Any], batch: FrozenFeedbackBatch) -> None:
    payload = {
        "schema_version": 3,
        "batch": batch.to_dict(),
        "project_config": dict(config),
        "training_owner": "standalone-trainer",
        "campaign_id": batch.campaign_id,
        "note": (
            "Frozen before Trainer hand-off. MIIRAG owns exact feedback membership, "
            "dataset provenance and evaluation policy; Trainer owns execution "
            "parameters and checkpoints."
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
    feedback_signal_contract: dict[str, Any] = field(default_factory=dict)
    campaign_id: str | None = None
    source_dataset_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_version": self.parent_version,
            "parent_checkpoint": str(self.parent_checkpoint),
            "batch_id": self.batch_id,
            "campaign_id": self.campaign_id,
            "source_dataset_ids": list(self.source_dataset_ids),
            "experiment_snapshot": str(self.experiment_snapshot),
            "feedback_split": str(self.feedback_split),
            "feedback_dataset": str(self.feedback_dataset),
            "candidate_version": self.candidate_version,
            "train_count": self.train_count,
            "validation_count": self.validation_count,
            "feedback_outcomes": dict(self.feedback_outcomes),
            "feedback_signal_contract": dict(self.feedback_signal_contract),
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
    """Prepare one adaptation while holding the canonical workspace transition lock."""

    resolved = dict(config or resolve_project_config())
    dataset_raw = str(dict(resolved.get("dataset") or {}).get("path", "") or "").strip()
    if not dataset_raw:
        raise ValueError("Dataset path is not configured.")
    dataset = Path(dataset_raw).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")
    workspace = dataset / "output" / "miirag"
    with shared_workspace_lock(workspace):
        return _prepare_configured_adaptation_locked(
            resolved,
            candidate_version=candidate_version,
            batch_id=batch_id,
        )


def _prepare_configured_adaptation_locked(
    config: Mapping[str, Any],
    *,
    candidate_version: str | None = None,
    batch_id: str | None = None,
) -> PreparedAdaptationResult:
    """Implementation executed under the workspace transition lock."""

    resolved = dict(config)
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

    campaign_store = ReviewCampaignStore(service.root)
    active_campaign = campaign_store.active()
    if active_campaign is not None and active_campaign.model_version != active.version_id:
        raise ValueError(
            "The active Human Loop campaign belongs to a different model version; "
            "resolve that campaign before preparing adaptation."
        )
    campaign_id = None if active_campaign is None else active_campaign.campaign_id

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
            status = service.feedback_status(active.version_id, campaign_id=campaign_id)
            if not status.ready:
                raise ValueError(
                    "Human Loop feedback is not ready: "
                    f"eligible={status.eligible_records}/{status.threshold}, "
                    f"corrected={status.corrected_records}/{status.minimum_corrected}."
                )
            batch = service.freeze_feedback_batch(active.version_id, campaign_id=campaign_id)

    if batch.campaign_id is not None and str(batch.campaign_id) in _cancelled_campaign_ids(service):
        raise ValueError(
            f"Frozen feedback batch '{batch.batch_id}' belongs to cancelled Human Loop campaign "
            f"'{batch.campaign_id}' and cannot be used for adaptation."
        )

    # A supplied/recovered Barbosa batch remains authoritative even after the
    # active campaign has already been archived by an earlier preparation step.
    campaign_id = batch.campaign_id or campaign_id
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

    selected_records = {
        record.feedback_session_id: record
        for record in service.feedback_store.records(active.version_id)
        if record.feedback_session_id in set(batch.feedback_session_ids)
    }
    if set(selected_records) != set(batch.feedback_session_ids):
        missing = sorted(set(batch.feedback_session_ids) - set(selected_records))
        raise ValueError("Frozen feedback records are missing: " + ", ".join(missing))
    if campaign_id and any(record.campaign_id != campaign_id for record in selected_records.values()):
        raise ValueError("Frozen feedback batch contains records outside its Human Loop campaign.")

    class_names = tuple(str(item) for item in (profile.get("class_names") or ["crack"]))
    if active_campaign is not None and active_campaign.campaign_id == campaign_id:
        class_names = active_campaign.class_names

    feedback_dataset = service.root / "feedback_datasets" / _safe(batch.batch_id)
    preparation_report_path = feedback_dataset / "preparation_report.json"
    if not (feedback_dataset / "data.yaml").is_file():
        preparation_report = prepare_multisource_feedback_yolo_dataset(
            dataset,
            service.feedback_store,
            batch,
            feedback_split,
            feedback_dataset,
            class_names=class_names,
        )
    elif preparation_report_path.is_file():
        preparation_report = json.loads(preparation_report_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(
            "Prepared feedback dataset is missing its provenance report; "
            "remove the incomplete dataset and prepare the adaptation again."
        )

    source_dataset_ids = tuple(sorted(str(key) for key in dict(preparation_report.get("datasets") or {})))
    adapter = service.adapter_registry.adapter_for(active.model_family)
    observed_feedback_signals = {
        str(key)
        for key in dict(preparation_report.get("feedback_signal_counts") or {})
        if str(key).strip()
    }
    if not observed_feedback_signals:
        # Prepared datasets from the previous schema remain valid. Reconstruct
        # their signal inventory from the immutable frozen records rather than
        # forcing a destructive re-preparation.
        for record in selected_records.values():
            annotation = dict(record.training_annotation)
            observed_feedback_signals.update(
                feedback_signals_for_record(
                    record,
                    has_training_geometry=bool(list(annotation.get("polygons") or [])),
                )
            )
    feedback_signal_contract = {
        "adapter_id": adapter.adapter_id,
        **adapter.feedback_signal_capabilities().report(sorted(observed_feedback_signals)),
    }
    if campaign_id and not source_dataset_ids:
        raise ValueError("Campaign feedback preparation did not preserve source dataset provenance.")

    # Only archive the active campaign after its exact batch, split, snapshot and
    # multi-source Trainer dataset are all durable. Any earlier failure remains
    # retryable in FEEDBACK_READY rather than stranding the lifecycle.
    if active_campaign is not None and active_campaign.campaign_id == campaign_id:
        campaign_store.freeze(active_campaign.campaign_id)

    selected_version = _safe(candidate_version or _next_candidate_version(service, active.version_id))
    outcome_counts: dict[str, int] = {}
    for session_id in batch.feedback_session_ids:
        key = selected_records[session_id].outcome.value
        outcome_counts[key] = outcome_counts.get(key, 0) + 1

    return PreparedAdaptationResult(
        parent_version=active.version_id,
        parent_checkpoint=base_checkpoint,
        batch_id=batch.batch_id,
        campaign_id=campaign_id,
        source_dataset_ids=source_dataset_ids,
        experiment_snapshot=snapshot_path,
        feedback_split=split_path,
        feedback_dataset=feedback_dataset,
        candidate_version=selected_version,
        train_count=len(feedback_split.train_session_ids),
        validation_count=len(feedback_split.validation_session_ids),
        feedback_outcomes=outcome_counts,
        feedback_signal_contract=feedback_signal_contract,
    )


def create_configured_candidate(
    config: Mapping[str, Any] | None = None,
    *,
    candidate_version: str | None = None,
    batch_id: str | None = None,
) -> ProjectAdaptationResult:
    """Legacy script/test path: prepare feedback, then train directly."""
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

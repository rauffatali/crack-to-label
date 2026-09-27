"""Fail-closed lifecycle guards for Trainer <-> Human Loop orchestration.

This dispatch router is mounted before the legacy MIIRAG/Trainer routers. It
keeps compatibility code importable for tests and migration scripts while
ensuring production HTTP traffic cannot bypass the Barbosa workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.project_config import resolve_project_config
from gui.web.backend.services.miirag_campaign_context import experiment_service
from gui.web.backend.services.trainer_dataset_context import (
    bind_trainer_dataset,
    clear_trainer_dataset,
    current_trainer_dataset,
)
from . import miirag, miirag_jobs, miirag_project, miirag_trainer_bridge, trainer
from ..schemas import TrainingRunCreateRequest, TrainingRunRecord


router = APIRouter(tags=["workflow-guard"])
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class GuardedTrainerDatasetBindRequest(BaseModel):
    """Compatibility payload; durable handoff data remains authoritative."""

    handoff_id: str = Field(min_length=1, max_length=160)
    path: str | None = None
    source_dataset_path: str | None = None
    role: str | None = None


def _safe(value: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise HTTPException(status_code=409, detail="Human Loop handoff identity is invalid.")
    return cleaned[:160]


def _normalise_path(value: str | Path | None) -> str:
    if value is None:
        return ""
    try:
        return str(Path(value).expanduser().resolve(strict=False)).casefold()
    except (OSError, RuntimeError):
        return str(value).strip().replace("\\", "/").rstrip("/").casefold()


def _configured_dataset() -> Path:
    try:
        config = resolve_project_config()
    except Exception as exc:
        raise HTTPException(status_code=409, detail="The Human Loop project configuration is unavailable.") from exc
    raw = str(dict(config.get("dataset") or {}).get("path", "") or "").strip()
    if not raw:
        raise HTTPException(status_code=409, detail="No Human Loop experiment dataset is configured.")
    path = Path(raw).expanduser().resolve(strict=False)
    if not path.is_dir():
        raise HTTPException(status_code=409, detail="The Human Loop experiment dataset is unavailable.")
    return path


def _handoff_path(handoff_id: str) -> Path:
    dataset = _configured_dataset()
    return dataset / "output" / "miirag" / "trainer_handoffs" / f"{_safe(handoff_id)}.json"


def _load_handoff(handoff_id: str) -> tuple[dict[str, Any], Path]:
    path = _handoff_path(handoff_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The Human Loop Trainer handoff was not found.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="The Human Loop Trainer handoff is unreadable.") from exc
    if not isinstance(payload, dict) or payload.get("handoff_id") != handoff_id:
        raise HTTPException(status_code=409, detail="The Human Loop Trainer handoff identity is invalid.")
    if payload.get("purpose") != "human-loop-adaptation":
        raise HTTPException(status_code=409, detail="The requested handoff is not a Human Loop adaptation.")
    if payload.get("status") == "candidate_registered":
        raise HTTPException(status_code=409, detail="This Human Loop handoff has already been consumed.")
    return payload, path


def _write_handoff(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _active_cycle_reason() -> str | None:
    """Return why lineage/policy mutation must be rejected server-side."""

    service = experiment_service()
    if service is None:
        return None
    try:
        campaign = ReviewCampaignStore(service.root).active()
        if campaign is not None:
            return f"review campaign {campaign.campaign_id} is active"
    except (OSError, ValueError):
        return "the review campaign state cannot be verified"

    handoff_root = service.root / "trainer_handoffs"
    if handoff_root.is_dir():
        for path in handoff_root.glob("handoff-*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("status") != "candidate_registered":
                return f"Trainer handoff {payload.get('handoff_id') or path.stem} is pending"

    try:
        candidate = next(
            (entry for entry in service.model_registry.versions() if entry.status.value == "candidate"),
            None,
        )
    except (OSError, ValueError):
        return "the model lifecycle cannot be verified"
    if candidate is not None:
        return f"candidate {candidate.version_id} is awaiting a decision"
    return None


def _active_evaluation_job() -> dict[str, Any] | None:
    """Return the running authoritative candidate evaluation, if any."""

    try:
        jobs = list(miirag_jobs.list_jobs().get("jobs") or [])
    except Exception:
        # Fail closed for decision mutations if job state itself cannot be read.
        return {"kind": "unknown", "status": "unknown"}
    return next(
        (
            job
            for job in jobs
            if str(job.get("kind") or "") == "evaluate-v1-candidate"
            and str(job.get("status") or "") in {"queued", "running"}
        ),
        None,
    )


def _reject_legacy(message: str) -> None:
    raise HTTPException(status_code=410, detail=message)


@router.post("/api/miirag/jobs/prepare")
def reject_legacy_prepare() -> None:
    _reject_legacy("Legacy MIIRAG dataset preparation is disabled. Use Setup and Trainer workflows instead.")


@router.post("/api/miirag/jobs/train-v0")
def reject_legacy_v0_training() -> None:
    _reject_legacy("Human Loop cannot train a baseline directly. Train V0 in Trainer and adopt the verified run.")


@router.post("/api/miirag/jobs/create-candidate")
def reject_legacy_candidate_training() -> None:
    _reject_legacy("Human Loop cannot train a candidate directly. Freeze feedback, create a handoff, and train in Trainer.")


@router.post("/api/miirag/models/baseline")
def reject_arbitrary_baseline_registration() -> None:
    _reject_legacy("Direct baseline registration is disabled. Human Loop baselines must come from verified Trainer runs.")


@router.post("/api/miirag/feedback")
def reject_arbitrary_feedback_submission() -> None:
    _reject_legacy("Direct feedback submission is disabled. Human Loop feedback is captured from an active review session.")


@router.put("/api/miirag/config")
def reject_legacy_human_loop_config() -> None:
    _reject_legacy("Legacy Human Loop config mutation is disabled. Use the guarded project configuration workflow.")


@router.post("/api/miirag/models/{candidate_version}/evaluate")
def reject_client_supplied_evaluation(candidate_version: str) -> None:
    _reject_legacy(
        f"Client-supplied evaluation for {candidate_version} is disabled. Candidate metrics must be computed by the authoritative Human Loop evaluation job."
    )


@router.post("/api/miirag/feedback/{model_version}/freeze")
def reject_legacy_feedback_freeze(model_version: str) -> None:
    _reject_legacy(
        f"Legacy model-level feedback freeze for {model_version} is disabled. Freeze the active campaign through Prepare next model."
    )


@router.post("/api/miirag/campaign/complete")
def reject_manual_campaign_completion() -> None:
    _reject_legacy("Review campaigns are closed only by authoritative lifecycle transitions; manual completion is disabled.")


@router.put("/api/miirag/project-config")
def guarded_project_config_update(body: miirag_project.ProjectConfigPatch) -> dict[str, Any]:
    policy_fields = (
        body.enabled,
        body.threshold,
        body.minimum_corrected,
        body.eligible_outcomes,
        body.manual_promotion,
    )
    if any(value is not None for value in policy_fields):
        reason = _active_cycle_reason()
        if reason:
            raise HTTPException(
                status_code=409,
                detail=f"Human Loop policy cannot change while {reason}. Finish or resolve the current cycle first.",
            )
    return miirag_project.update_project_config(body)


@router.post("/api/miirag/models/{candidate_version}/promote")
def guarded_promote(candidate_version: str, body: miirag.LifecycleActionPayload) -> dict[str, Any]:
    if _active_evaluation_job() is not None:
        raise HTTPException(status_code=409, detail="Candidate promotion is blocked while evaluation is still running.")
    return miirag.promote_candidate_model(candidate_version, body)


@router.post("/api/miirag/models/{candidate_version}/reject")
def guarded_reject(candidate_version: str, body: miirag.LifecycleActionPayload) -> dict[str, Any]:
    if _active_evaluation_job() is not None:
        raise HTTPException(status_code=409, detail="Candidate rejection is blocked while evaluation is still running.")
    return miirag.reject_candidate_model(candidate_version, body)


@router.post("/api/miirag/models/{model_family}/rollback")
def guarded_rollback(model_family: str, body: miirag.RollbackPayload) -> dict[str, Any]:
    reason = _active_cycle_reason()
    if reason:
        raise HTTPException(
            status_code=409,
            detail=f"Rollback is blocked while {reason}. Resolve the current Human Loop cycle first.",
        )
    return miirag.rollback_model_family(model_family, body)


@router.post("/api/trainer/dataset-context")
def guarded_bind_trainer_dataset(body: GuardedTrainerDatasetBindRequest) -> dict[str, Any]:
    handoff, _path = _load_handoff(body.handoff_id)
    training_path = Path(str(handoff.get("training_dataset_path") or "")).expanduser().resolve(strict=False)
    source_path = Path(str(handoff.get("source_dataset_path") or "")).expanduser().resolve(strict=False)
    if not training_path.is_dir():
        raise HTTPException(status_code=409, detail="The frozen Human Loop training dataset is unavailable.")
    if not source_path.is_dir():
        raise HTTPException(status_code=409, detail="The Human Loop source dataset is unavailable.")
    if body.path and _normalise_path(body.path) != _normalise_path(training_path):
        raise HTTPException(status_code=409, detail="Trainer dataset path does not match the durable Human Loop handoff.")
    if body.source_dataset_path and _normalise_path(body.source_dataset_path) != _normalise_path(source_path):
        raise HTTPException(status_code=409, detail="Trainer source dataset does not match the durable Human Loop handoff.")
    try:
        context = bind_trainer_dataset(
            training_path,
            handoff_id=body.handoff_id,
            source_dataset_path=source_path,
            role="human-loop-feedback",
        )
    except (ValueError, OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"active": True, "context": context.to_dict()}


@router.delete("/api/trainer/dataset-context")
def guarded_clear_trainer_dataset(handoff_id: str = Query(min_length=1, max_length=160)) -> dict[str, Any]:
    current = current_trainer_dataset()
    if current is not None and current.handoff_id != handoff_id:
        raise HTTPException(status_code=409, detail="The active Trainer dataset belongs to a different Human Loop handoff.")
    cleared = clear_trainer_dataset(handoff_id=handoff_id)
    return {"active": current_trainer_dataset() is not None, "cleared": cleared}


@router.post("/api/trainer/runs", response_model=TrainingRunRecord, status_code=201)
def guarded_create_training_run(body: TrainingRunCreateRequest) -> TrainingRunRecord:
    """Create a Trainer run and durably bind it to the active handoff, if any."""

    context = current_trainer_dataset()
    handoff: dict[str, Any] | None = None
    handoff_path: Path | None = None
    if context is not None:
        handoff, handoff_path = _load_handoff(context.handoff_id)
        expected = _normalise_path(handoff.get("training_dataset_path"))
        actual = _normalise_path(context.dataset_path)
        if not expected or expected != actual:
            raise HTTPException(status_code=409, detail="Trainer context no longer matches the frozen Human Loop dataset.")
        existing_run = str(handoff.get("trainer_run_id") or "").strip()
        if existing_run:
            raise HTTPException(status_code=409, detail="This Human Loop handoff is already bound to a Trainer run.")

    record = trainer.trainer_create_run(body)
    if handoff is None or handoff_path is None:
        return record

    handoff["trainer_run_id"] = record.run_id
    handoff["status"] = "trainer_run_created"
    _write_handoff(handoff_path, handoff)
    return record


@router.post("/api/miirag/models/candidate/from-trainer")
def guarded_candidate_adoption(body: miirag_trainer_bridge.AdoptCandidatePayload) -> dict[str, Any]:
    handoff, _path = _load_handoff(body.handoff_id)
    bound_run = str(handoff.get("trainer_run_id") or "").strip()
    if not bound_run:
        raise HTTPException(status_code=409, detail="The Human Loop handoff is not durably bound to a Trainer run.")
    if bound_run != body.run_id:
        raise HTTPException(status_code=409, detail="The selected Trainer run does not belong to this Human Loop handoff.")
    return miirag_trainer_bridge.adopt_candidate_from_trainer(body)

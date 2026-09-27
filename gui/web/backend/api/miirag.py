"""MIIRAG Human Loop API endpoints.

The router exposes the tested MIIRAG domain/service layer through the existing
Crack-to-Label FastAPI backend. All state is stored locally below the currently
loaded dataset's ``output/miirag`` directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from statistics import median
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag import (
    FeedbackOutcome,
    FeedbackRecord,
    HumanLoopConfig,
    HumanLoopService,
    MetricDirection,
    MetricRule,
    ModelVersionEntry,
    ModelVersionStatus,
    evaluate_candidate,
    load_evaluation_report,
    save_evaluation_report,
)
from ..session import get_session


router = APIRouter(prefix="/api/miirag", tags=["miirag"])
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class HumanLoopConfigPayload(BaseModel):
    """API representation of the persisted Human Loop configuration."""

    enabled: bool = False
    threshold: int = Field(default=50, ge=1)
    eligible_outcomes: list[FeedbackOutcome] = Field(
        default_factory=lambda: [
            FeedbackOutcome.ACCEPTED,
            FeedbackOutcome.CORRECTED,
            FeedbackOutcome.REJECTED,
            FeedbackOutcome.REDRAWN,
        ]
    )
    minimum_corrected: int = Field(default=1, ge=0)
    manual_promotion: bool = True

    def to_domain(self) -> HumanLoopConfig:
        """Convert the validated HTTP payload into the core domain object."""

        return HumanLoopConfig(
            enabled=self.enabled,
            threshold=self.threshold,
            eligible_outcomes=frozenset(self.eligible_outcomes),
            minimum_corrected=self.minimum_corrected,
            manual_promotion=self.manual_promotion,
        )

    @classmethod
    def from_domain(cls, config: HumanLoopConfig) -> "HumanLoopConfigPayload":
        """Build an API payload from the persisted core configuration."""

        return cls(**config.to_dict())


class FeedbackRecordPayload(BaseModel):
    """Completed annotation-review record submitted to the Human Loop."""

    feedback_session_id: str = Field(min_length=1)
    proposal_id: str = Field(min_length=1)
    image_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    outcome: FeedbackOutcome
    initial_proposal: dict[str, Any]
    final_annotation: dict[str, Any] | None = None
    started_at: datetime
    completed_at: datetime
    edit_count: int | None = Field(default=None, ge=0)
    interaction_rounds: int | None = Field(default=None, ge=0)
    annotator_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_domain(self) -> FeedbackRecord:
        """Convert the HTTP payload into the validated core feedback record."""

        return FeedbackRecord(
            feedback_session_id=self.feedback_session_id,
            proposal_id=self.proposal_id,
            image_id=self.image_id,
            model_version=self.model_version,
            outcome=self.outcome,
            initial_proposal=self.initial_proposal,
            final_annotation=self.final_annotation,
            started_at=self.started_at,
            completed_at=self.completed_at,
            edit_count=self.edit_count,
            interaction_rounds=self.interaction_rounds,
            annotator_id=self.annotator_id,
            metadata=self.metadata,
        )


class FreezeBatchPayload(BaseModel):
    """Optional explicit identifier for a threshold batch freeze."""

    batch_id: str | None = None


class RegisterBaselinePayload(BaseModel):
    """Register an already-trained V0 checkpoint as the active baseline."""

    version_id: str = Field(min_length=1)
    model_family: str = Field(default="yolo-segmentation", min_length=1)
    checkpoint_path: str = Field(min_length=1)
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LifecycleActionPayload(BaseModel):
    """Optional audit reason for a lifecycle transition."""

    reason: str | None = None


class RollbackPayload(BaseModel):
    """Select a superseded target or use the most recent one."""

    target_version: str | None = None
    reason: str | None = None


class MetricRulePayload(BaseModel):
    """HTTP representation of one configurable candidate-evaluation rule."""

    metric: str = Field(min_length=1)
    direction: MetricDirection
    minimum_improvement: float = 0.0
    required: bool = True

    def to_domain(self) -> MetricRule:
        return MetricRule(
            metric=self.metric,
            direction=self.direction,
            minimum_improvement=self.minimum_improvement,
            required=self.required,
        )


class CandidateEvaluationPayload(BaseModel):
    """Metrics and rules used to evaluate one candidate against its baseline."""

    baseline_version: str = Field(min_length=1)
    baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    rules: list[MetricRulePayload] = Field(min_length=1)


def _service_for_current_dataset() -> HumanLoopService:
    """Return the local MIIRAG service for the loaded Crack-to-Label dataset."""

    session = get_session()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        raise HTTPException(
            status_code=409,
            detail="Load a dataset before using the MIIRAG Human Loop.",
        )
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _safe_name(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Version identifier must contain at least one safe character.")
    return cleaned[:120]


def _evaluation_path(service: HumanLoopService, candidate_version: str) -> Path:
    return service.root / "evaluations" / f"{_safe_name(candidate_version)}.json"


@router.get("/config", response_model=HumanLoopConfigPayload)
def get_human_loop_config() -> HumanLoopConfigPayload:
    """Return Human Loop settings for the currently loaded dataset."""

    service = _service_for_current_dataset()
    try:
        return HumanLoopConfigPayload.from_domain(service.load_config())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Unable to load Human Loop config: {exc}") from exc


@router.put("/config", response_model=HumanLoopConfigPayload)
def update_human_loop_config(body: HumanLoopConfigPayload) -> HumanLoopConfigPayload:
    """Validate and persist Human Loop settings for the current dataset."""

    service = _service_for_current_dataset()
    try:
        saved = service.save_config(body.to_domain())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to save Human Loop config: {exc}") from exc
    return HumanLoopConfigPayload.from_domain(saved)


@router.get("/capabilities")
def get_human_loop_capabilities() -> dict[str, Any]:
    """Return model families that currently have a MIIRAG training adapter."""

    return _service_for_current_dataset().capabilities()


@router.post("/feedback", status_code=201)
def submit_feedback(body: FeedbackRecordPayload) -> dict[str, Any]:
    """Persist one completed review and return updated threshold progress."""

    service = _service_for_current_dataset()
    try:
        record = body.to_domain()
        status = service.append_feedback(record)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to persist feedback: {exc}") from exc
    return {"record": record.to_dict(), "status": status.to_dict()}


@router.get("/feedback/{model_version}/status")
def get_feedback_status(model_version: str) -> dict[str, Any]:
    """Return feedback-buffer progress for one model version."""

    try:
        return _service_for_current_dataset().feedback_status(model_version).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to read feedback status: {exc}") from exc


@router.get("/feedback/{model_version}/analytics")
def get_feedback_analytics(model_version: str) -> dict[str, Any]:
    """Return lifetime persisted feedback analytics for one model version.

    Current-cycle progress is intentionally campaign-scoped elsewhere. This
    endpoint is the audit/history view: it includes persisted records from the
    current and earlier review cycles so lifetime totals can never appear lower
    than an already-persisted active-cycle count.
    """

    service = _service_for_current_dataset()
    try:
        records = service.feedback_store.records(model_version)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to read feedback analytics: {exc}") from exc

    counts = {outcome.value: 0 for outcome in FeedbackOutcome}
    for record in records:
        counts[record.outcome.value] = counts.get(record.outcome.value, 0) + 1

    total = len(records)
    durations = [
        float(record.review_duration_seconds)
        for record in records
        if record.review_duration_seconds is not None
        and record.review_duration_seconds >= 0
    ]
    recent = sorted(records, key=lambda record: record.completed_at, reverse=True)[:50]

    return {
        "model_version": model_version,
        "counts": counts,
        "acceptance_rate": counts.get(FeedbackOutcome.ACCEPTED.value, 0) / total if total else 0.0,
        "correction_rate": counts.get(FeedbackOutcome.CORRECTED.value, 0) / total if total else 0.0,
        "redraw_rate": counts.get(FeedbackOutcome.REDRAWN.value, 0) / total if total else 0.0,
        "median_review_seconds": median(durations) if durations else None,
        "recent": [record.to_dict() for record in recent],
    }


@router.post("/feedback/{model_version}/freeze", status_code=201)
def freeze_feedback_batch(model_version: str, body: FreezeBatchPayload) -> dict[str, Any]:
    """Freeze the next training batch when the configured threshold gate passes."""

    try:
        batch = _service_for_current_dataset().freeze_feedback_batch(
            model_version,
            batch_id=body.batch_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to freeze feedback batch: {exc}") from exc
    return batch.to_dict()


@router.get("/models")
def list_model_versions() -> dict[str, Any]:
    """Return the local model registry and lifecycle audit history."""

    service = _service_for_current_dataset()
    return {
        "versions": [entry.to_dict() for entry in service.model_registry.versions()],
        "history": [event.to_dict() for event in service.model_registry.history()],
    }


@router.post("/models/baseline", status_code=201)
def register_baseline_model(body: RegisterBaselinePayload) -> dict[str, Any]:
    """Register V0 as active without replacing an existing active family model."""

    service = _service_for_current_dataset()
    try:
        adapter = service.adapter_registry.adapter_for(body.model_family)
        if service.model_registry.active(body.model_family) is not None:
            raise ValueError(
                f"Model family '{body.model_family}' already has an active version. "
                "Register new trained versions as candidates instead of replacing it."
            )
        entry = ModelVersionEntry(
            version_id=body.version_id,
            model_family=body.model_family.strip().lower().replace("_", "-"),
            adapter_id=adapter.adapter_id,
            checkpoint_path=body.checkpoint_path,
            parent_version=None,
            created_at=datetime.now(timezone.utc),
            status=ModelVersionStatus.ACTIVE,
            metrics=body.metrics,
            metadata={**body.metadata, "role": "baseline"},
        )
        service.model_registry.register(entry)
        return entry.to_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to register baseline: {exc}") from exc


@router.post("/models/{candidate_version}/evaluate", status_code=201)
def evaluate_candidate_model(
    candidate_version: str,
    body: CandidateEvaluationPayload,
) -> dict[str, Any]:
    """Evaluate and persist a promotion-gate report for a registered candidate."""

    service = _service_for_current_dataset()
    try:
        baseline = service.model_registry.get(body.baseline_version)
        candidate = service.model_registry.get(candidate_version)
        if baseline.status is not ModelVersionStatus.ACTIVE:
            raise ValueError("The evaluation baseline must be the currently active model version.")
        if candidate.status is not ModelVersionStatus.CANDIDATE:
            raise ValueError("Only a registered candidate model can be evaluated for promotion.")
        if candidate.parent_version != baseline.version_id:
            raise ValueError("Candidate parent version does not match the requested evaluation baseline.")
        if candidate.model_family != baseline.model_family:
            raise ValueError("Baseline and candidate model families do not match.")

        report = evaluate_candidate(
            baseline.version_id,
            candidate.version_id,
            body.baseline_metrics,
            body.candidate_metrics,
            [rule.to_domain() for rule in body.rules],
        )
        path = _evaluation_path(service, candidate.version_id)
        save_evaluation_report(path, report, overwrite=True)
        return {"report": report.to_dict(), "report_path": str(path)}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to evaluate candidate: {exc}") from exc


@router.post("/models/{candidate_version}/promote")
def promote_candidate_model(
    candidate_version: str,
    body: LifecycleActionPayload,
) -> dict[str, Any]:
    """Promote a candidate only when its latest persisted evaluation passed."""

    service = _service_for_current_dataset()
    try:
        candidate = service.model_registry.get(candidate_version)
        if candidate.status is not ModelVersionStatus.CANDIDATE:
            raise ValueError("Only a candidate model can be promoted.")
        path = _evaluation_path(service, candidate_version)
        if not path.exists():
            raise ValueError("Candidate has no persisted evaluation report and cannot be promoted.")
        report = load_evaluation_report(path)
        if report.candidate_version != candidate_version:
            raise ValueError("Stored evaluation report belongs to a different candidate.")
        if not report.passed:
            raise ValueError("Candidate failed the evaluation gate and cannot be promoted.")
        active = service.model_registry.active(candidate.model_family)
        if active is None or active.version_id != report.baseline_version:
            raise ValueError("Candidate evaluation is stale because the active baseline has changed.")
        promoted = service.model_registry.promote(
            candidate_version,
            reason=body.reason or "candidate passed persisted MIIRAG evaluation gate",
        )
        return promoted.to_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to promote candidate: {exc}") from exc


@router.post("/models/{candidate_version}/reject")
def reject_candidate_model(
    candidate_version: str,
    body: LifecycleActionPayload,
) -> dict[str, Any]:
    """Reject a candidate after failed evaluation or manual review."""

    service = _service_for_current_dataset()
    try:
        rejected = service.model_registry.reject(candidate_version, reason=body.reason)
        return rejected.to_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to reject candidate: {exc}") from exc


@router.post("/models/{model_family}/rollback")
def rollback_model_family(model_family: str, body: RollbackPayload) -> dict[str, Any]:
    """Reactivate a superseded checkpoint and preserve the current model in history."""

    service = _service_for_current_dataset()
    try:
        restored = service.model_registry.rollback(
            model_family.strip().lower().replace("_", "-"),
            target_version=body.target_version,
            reason=body.reason,
        )
        return restored.to_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to roll back model: {exc}") from exc

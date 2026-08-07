"""MIIRAG Human Loop API endpoints.

The router exposes the already-tested MIIRAG domain/service layer through the
existing Crack-to-Label FastAPI backend.  All state is stored locally below the
currently loaded dataset's ``output/miirag`` directory.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag import FeedbackOutcome, FeedbackRecord, HumanLoopConfig, HumanLoopService
from ..session import get_session


router = APIRouter(prefix="/api/miirag", tags=["miirag"])


class HumanLoopConfigPayload(BaseModel):
    """API representation of the persisted Human Loop configuration."""

    enabled: bool = False
    threshold: int = Field(default=50, ge=1)
    eligible_outcomes: list[FeedbackOutcome] = Field(
        default_factory=lambda: [
            FeedbackOutcome.ACCEPTED,
            FeedbackOutcome.CORRECTED,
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

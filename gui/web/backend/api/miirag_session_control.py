"""Explicit user controls for cancelling Human Loop review and detaching Setup data.

These endpoints deliberately preserve experiment evidence. Cancelling a review
closes the short-lived review session and active campaign, while detaching a
dataset clears only the live backend/browser binding and the machine-local
configured dataset path. Images, labels, feedback, models and Trainer artifacts
remain on disk.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.project_config import DATASET_ENV_VAR, resolve_project_config, update_local_config
from core.miirag.review_session import complete_review_session, load_active_review_session
from ..session import get_session
from ..services.miirag_campaign_context import experiment_service
from .miirag_workflow import get_workflow_state


router = APIRouter(tags=["miirag-session-control"])

_LOCKED_DETACH_STATES = frozenset({
    "TRAINING_IN_PROGRESS",
    "CANDIDATE_READY",
    "DECISION_REQUIRED",
})


class CancelReviewPayload(BaseModel):
    reason: str = Field(default="Cancelled by user", min_length=1, max_length=500)


class DetachDatasetPayload(BaseModel):
    cancel_human_loop_review: bool = False
    reason: str = Field(default="Dataset detached by user", min_length=1, max_length=500)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cancel_review_state(*, reason: str, root: Path | None = None) -> dict[str, Any]:
    """Close the active review session/campaign while preserving audit evidence."""

    if root is None:
        service = experiment_service()
        if service is None:
            return {
                "cancelled": False,
                "review_session_cancelled": False,
                "campaign_cancelled": False,
                "message": "No Human Loop experiment is currently attached.",
            }
        root = Path(service.root)
    else:
        root = Path(root)

    store = ReviewCampaignStore(root)
    review_session = load_active_review_session(root)
    campaign = store.active()

    completed_session = complete_review_session(root, reason="cancelled-by-user")
    completed_campaign = None
    if campaign is not None:
        try:
            completed_campaign = store.complete(campaign.campaign_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        audit_dir = root / "campaign_cancellations"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit = {
            "schema_version": 1,
            "campaign_id": campaign.campaign_id,
            "model_version": campaign.model_version,
            "cancelled_at": _now(),
            "reason": str(reason),
            "preserved_campaign": completed_campaign.to_dict(),
        }
        destination = audit_dir / f"{campaign.campaign_id}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(destination)

    cancelled = review_session is not None or campaign is not None
    return {
        "cancelled": cancelled,
        "review_session_cancelled": review_session is not None,
        "campaign_cancelled": campaign is not None,
        "review_session_id": None if completed_session is None else completed_session.get("review_session_id"),
        "campaign_id": None if completed_campaign is None else completed_campaign.campaign_id,
        "message": (
            "Current Human Loop review cancelled. Feedback and model evidence were preserved for audit."
            if cancelled
            else "There is no active Human Loop review session or campaign to cancel."
        ),
    }


def _resolved_configured_dataset() -> str:
    try:
        resolved = resolve_project_config()
    except Exception:
        return ""
    return str(dict(resolved.get("dataset") or {}).get("path", "") or "").strip()


@router.post("/api/miirag/workflow/cancel-review")
def cancel_human_loop_review(body: CancelReviewPayload) -> dict[str, Any]:
    """Cancel an active Human Loop review/campaign without deleting evidence."""

    reason = str(body.reason or "Cancelled by user").strip() or "Cancelled by user"
    return _cancel_review_state(reason=reason)


@router.post("/api/dataset/detach")
def detach_dataset(body: DetachDatasetPayload) -> dict[str, Any]:
    """Detach Setup's current dataset from backend state and machine-local config.

    A live/frozen Trainer candidate cycle must be cancelled through the existing
    Human Loop cycle cancellation first. Active review sessions/campaigns can be
    cancelled in the same request, but cancellation is deferred until the detach
    preconditions and live-session reset have succeeded so a failed detach never
    destroys an otherwise recoverable review state.
    """

    env_dataset = str(os.environ.get(DATASET_ENV_VAR, "") or "").strip()
    if env_dataset:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot detach while {DATASET_ENV_VAR} is set. Unset that environment variable and restart "
                "the app so the dataset is not immediately rebound."
            ),
        )

    workflow = get_workflow_state()
    state = str(workflow.get("state") or "")
    if state in _LOCKED_DETACH_STATES:
        raise HTTPException(
            status_code=409,
            detail="Cancel the current frozen Trainer/candidate cycle before detaching the dataset.",
        )

    has_review_state = bool(workflow.get("review_session") or workflow.get("campaign_id"))
    cancellation_root: Path | None = None
    if has_review_state:
        if not body.cancel_human_loop_review:
            raise HTTPException(
                status_code=409,
                detail="Cancel the current Human Loop review/campaign before detaching, or request both atomically.",
            )
        service = experiment_service()
        if service is None:
            raise HTTPException(
                status_code=409,
                detail="The active Human Loop review cannot be resolved safely for cancellation.",
            )
        cancellation_root = Path(service.root)

    session = get_session()
    previous_dataset = getattr(session, "dataset_path", None)
    previous_configured_dataset = _resolved_configured_dataset()

    try:
        update_local_config({"dataset": {"path": ""}})
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to clear the machine-local dataset binding: {exc}") from exc

    try:
        session.reset()
    except Exception as exc:
        # Restore the previous machine-local path if live session cleanup failed.
        # Crucially, no Human Loop cancellation has happened yet.
        try:
            update_local_config({"dataset": {"path": previous_configured_dataset}})
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"Unable to clear the live dataset session: {exc}") from exc

    cancellation = None
    if cancellation_root is not None:
        cancellation = _cancel_review_state(reason=str(body.reason), root=cancellation_root)

    return {
        "detached": True,
        "previous_dataset_path": None if previous_dataset is None else str(Path(previous_dataset)),
        "previous_configured_dataset_path": previous_configured_dataset or None,
        "human_loop_cancellation": cancellation,
        "message": "Dataset detached from Setup. Files and experiment evidence were not deleted.",
    }

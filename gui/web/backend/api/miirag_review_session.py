"""Review-session orchestration inside a model-bound Human Loop campaign."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag.campaigns import ReviewCampaign, ReviewCampaignStore
from core.miirag.dataset_roles import canonical_dataset_id
from core.miirag.domain import FeedbackOutcome, HumanLoopConfig
from core.miirag.proposals import PendingProposalStore
from core.miirag.review_session import (
    complete_review_session,
    load_active_review_session,
    start_review_session,
)
from core.miirag.service import HumanLoopService
from core.miirag.workspace_lock import shared_workspace_lock
from ..services.miirag_campaign_context import (
    experiment_service,
    loaded_class_names,
    loaded_dataset_path,
)


router = APIRouter(prefix="/api/miirag/review-session", tags=["miirag-review-session"])
_WINDOWS_ABSOLUTE_RE = re.compile(r"^[A-Za-z]:[\\/]")


class StartReviewSessionRequest(BaseModel):
    expected_dataset_path: str | None = Field(default=None, min_length=1, max_length=4096)


def _resolved_path(value: str | Path) -> Path:
    try:
        return Path(value).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        return Path(value).expanduser().absolute()


def _dataset_path_identity(value: str | Path) -> str:
    raw = str(value).strip()
    # A browser running on Windows can send a Windows absolute path even when a
    # unit test executes on Linux. Preserve Windows' case-insensitive semantics
    # for those paths without weakening case-sensitive POSIX dataset identity.
    if _WINDOWS_ABSOLUTE_RE.match(raw):
        return raw.replace("\\", "/").rstrip("/").casefold()
    normalized = str(_resolved_path(value)).replace("\\", "/").rstrip("/")
    return normalized.casefold() if os.name == "nt" else normalized


def _same_dataset(left: str | Path, right: str | Path) -> bool:
    return _dataset_path_identity(left) == _dataset_path_identity(right)


def _context() -> tuple[Path, tuple[str, ...], HumanLoopService, ReviewCampaignStore]:
    dataset = loaded_dataset_path()
    if dataset is None:
        raise HTTPException(status_code=409, detail="Load a dataset in Setup before starting a review session.")
    service = experiment_service()
    if service is None:
        raise HTTPException(status_code=409, detail="The Human Loop experiment workspace is unavailable.")
    classes = loaded_class_names()
    if not classes:
        raise HTTPException(status_code=409, detail="The loaded dataset has no class semantics for Human Loop review.")
    return dataset, classes, service, ReviewCampaignStore(service.root)


def _campaign_config(campaign: ReviewCampaign, service: HumanLoopService) -> HumanLoopConfig:
    current = service.load_config()
    return HumanLoopConfig(
        enabled=True,
        threshold=campaign.feedback_target,
        minimum_corrected=campaign.minimum_corrected,
        eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
        manual_promotion=current.manual_promotion,
    )


def _close_stale_campaign(
    service: HumanLoopService,
    store: ReviewCampaignStore,
    campaign: ReviewCampaign,
) -> None:
    """Archive a campaign that can no longer match the active model.

    This is a recovery path for repositories that were manually manipulated
    before the guarded baseline-replacement workflow existed. Completed feedback
    stays in history; only the active review pointer and unresolved proposals are
    cleared so the explicit Start/Continue Review action can bind a fresh campaign
    to the authoritative active model.
    """

    complete_review_session(service.root, reason="active-model-changed")
    store.complete(campaign.campaign_id)
    PendingProposalStore(service.root / "proposals").clear()


@router.get("")
def get_review_session() -> dict[str, Any]:
    """
    Retrieve the active Human Loop review session and its campaign status.
    
    The response includes dataset identity, campaign compatibility, model version,
    active session details, feedback progress, and remaining feedback required.
    Open sessions are completed when the campaign feedback target has been reached.
    
    Returns:
        dict[str, Any]: Review session and campaign status information.
    """
    dataset, classes, service, store = _context()
    current = load_active_review_session(service.root)
    campaign = store.active()
    compatibility = None if campaign is None else store.compatibility(
        campaign,
        dataset_path=dataset,
        class_names=classes,
        task="segmentation",
        model_family=campaign.model_family,
        annotation_format="polygon",
    )
    feedback = None
    remaining = None
    model_version = None
    if campaign is not None:
        model_version = campaign.model_version
        feedback_status = service.feedback_store.status(
            campaign.model_version,
            _campaign_config(campaign, service),
            campaign_id=campaign.campaign_id,
        )
        feedback = feedback_status.to_dict()
        remaining = max(0, feedback_status.threshold - feedback_status.eligible_records)
        # Repair a pre-fix session that remained open after reaching its target.
        # This is read-side reconciliation only; normal annotation can continue.
        if feedback_status.ready and current is not None:
            complete_review_session(service.root, reason="feedback-target-reached")
            PendingProposalStore(service.root / "proposals").clear()
            current = None
            try:
                store.mark_feedback_ready(campaign.campaign_id)
            except ValueError:
                pass
    return {
        "dataset_path": str(dataset),
        "dataset_id": canonical_dataset_id(dataset),
        "campaign_id": None if campaign is None else campaign.campaign_id,
        "model_version": model_version,
        "compatibility": compatibility,
        "active": current,
        "feedback": feedback,
        "remaining_feedback": remaining,
    }


@router.post("/start")
def start_current_review_session(
    body: StartReviewSessionRequest | None = None,
) -> dict[str, Any]:
    """
    Start a Human Loop review session for the active segmentation model and dataset.
    
    Parameters:
    	body (StartReviewSessionRequest | None): Optional request containing the expected dataset path.
    
    Returns:
    	dict[str, Any]: Session metadata with campaign dataset count, eligible feedback count, and remaining feedback.
    
    Raises:
    	HTTPException: If the dataset is stale, Human Loop is disabled, no active model exists, storage validation fails, or the feedback target has already been reached.
    """
    body = body or StartReviewSessionRequest()
    dataset, classes, service, store = _context()
    if body.expected_dataset_path and not _same_dataset(body.expected_dataset_path, dataset):
        # Fail before campaign enrollment/session mutation. The browser can
        # restore the exact Setup-owned dataset and retry; Human Loop must never
        # adopt a stale process-local Trainer/feedback dataset as review input.
        raise HTTPException(
            status_code=409,
            detail=(
                "The backend dataset does not match the dataset selected in Setup. "
                "Restore the Setup dataset before resuming Human Loop review."
            ),
        )
    config = service.load_config()
    if not config.enabled:
        raise HTTPException(status_code=409, detail="Enable Human Loop before starting a feedback review.")
    active = service.model_registry.active("yolo-segmentation")
    if active is None:
        raise HTTPException(status_code=409, detail="Choose or train a baseline model before starting feedback review.")

    # Campaign enrollment and review-session creation form one lifecycle
    # transition. Cancellation holds this same lock, so it cannot archive a
    # campaign between enrollment and the durable session write.
    with shared_workspace_lock(service.root):
        campaign = store.active()
        try:
            if campaign is not None and campaign.model_version != active.version_id:
                _close_stale_campaign(service, store, campaign)
                campaign = None
            if campaign is None:
                campaign = store.start(
                    model_version=active.version_id,
                    model_family=active.model_family,
                    feedback_target=config.threshold,
                    minimum_corrected=config.minimum_corrected,
                    eligible_outcomes=tuple(sorted(item.value for item in config.eligible_outcomes)),
                    class_names=classes,
                    dataset_path=dataset,
                    annotation_format="polygon",
                )
            else:
                campaign = store.enroll_dataset(
                    campaign.campaign_id,
                    dataset,
                    classes,
                    task="segmentation",
                    model_family=active.model_family,
                    annotation_format="polygon",
                )
            feedback = service.feedback_store.status(
                active.version_id,
                _campaign_config(campaign, service),
                campaign_id=campaign.campaign_id,
            )
            if feedback.ready:
                campaign = store.mark_feedback_ready(campaign.campaign_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if feedback.ready:
            complete_review_session(service.root, reason="feedback-target-reached")
            PendingProposalStore(service.root / "proposals").clear()
            raise HTTPException(status_code=409, detail="The feedback target is already reached. Prepare the next model instead of starting another review session.")

        dataset_id = canonical_dataset_id(dataset)
        session = start_review_session(
            service.root,
            dataset_path=dataset,
            dataset_id=dataset_id,
            campaign_id=campaign.campaign_id,
            model_version=active.version_id,
            feedback_target=feedback.threshold,
            starting_feedback_count=feedback.eligible_records,
        )
        return {
            **session,
            "campaign_dataset_count": len(campaign.datasets),
            "eligible_feedback": feedback.eligible_records,
            "remaining_feedback": max(0, feedback.threshold - feedback.eligible_records),
        }


@router.post("/complete")
def complete_current_review_session() -> dict[str, Any]:
    """
    Complete the active Human Loop review session manually.
    
    Returns:
    	dict[str, Any]: A mapping containing whether a review session was completed.
    """
    _dataset, _classes, service, _store = _context()
    completed = complete_review_session(service.root, reason="manual")
    PendingProposalStore(service.root / "proposals").clear()
    return {"completed": completed}
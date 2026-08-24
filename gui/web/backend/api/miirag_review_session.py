"""Review-session orchestration inside a model-bound Human Loop campaign."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.dataset_roles import canonical_dataset_id
from core.miirag.review_session import (
    complete_review_session,
    load_active_review_session,
    start_review_session,
)
from core.miirag.service import HumanLoopService
from ..services.miirag_campaign_context import (
    experiment_service,
    loaded_class_names,
    loaded_dataset_path,
)


router = APIRouter(prefix="/api/miirag/review-session", tags=["miirag-review-session"])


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


@router.get("")
def get_review_session() -> dict[str, Any]:
    dataset, classes, service, store = _context()
    current = load_active_review_session(service.root)
    campaign = store.active()
    compatibility = None if campaign is None else store.compatibility(
        campaign,
        dataset_path=dataset,
        class_names=classes,
        task="segmentation",
        model_family=campaign.model_family,
    )
    return {
        "dataset_path": str(dataset),
        "dataset_id": canonical_dataset_id(dataset),
        "campaign_id": None if campaign is None else campaign.campaign_id,
        "compatibility": compatibility,
        "active": current,
    }


@router.post("/start")
def start_current_review_session() -> dict[str, Any]:
    dataset, classes, service, store = _context()
    config = service.load_config()
    if not config.enabled:
        raise HTTPException(status_code=409, detail="Enable Human Loop before starting a feedback review.")
    active = service.model_registry.active("yolo-segmentation")
    if active is None:
        raise HTTPException(status_code=409, detail="Choose or train a baseline model before starting feedback review.")

    campaign = store.active()
    try:
        if campaign is None:
            campaign = store.start(
                model_version=active.version_id,
                model_family=active.model_family,
                feedback_target=config.threshold,
                class_names=classes,
                dataset_path=dataset,
            )
        else:
            if campaign.model_version != active.version_id:
                raise ValueError(
                    f"The active campaign belongs to {campaign.model_version}, but {active.version_id} is currently active."
                )
            campaign = store.enroll_dataset(
                campaign.campaign_id,
                dataset,
                classes,
                task="segmentation",
                model_family=active.model_family,
            )
        feedback = service.feedback_status(active.version_id, campaign_id=campaign.campaign_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if feedback.ready:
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
    _dataset, _classes, service, _store = _context()
    completed = complete_review_session(service.root, reason="manual")
    return {"completed": completed}

"""Model-bound, multi-dataset Human Loop review campaign endpoints."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from core.miirag.campaigns import ReviewCampaign, ReviewCampaignStore, feedback_counts_by_dataset
from core.miirag.dataset_roles import canonical_dataset_id
from core.miirag.domain import FeedbackOutcome, HumanLoopConfig
from core.miirag.service import HumanLoopService
from ..services.miirag_campaign_context import (
    experiment_service,
    loaded_class_names,
    loaded_dataset_path,
)


router = APIRouter(prefix="/api/miirag/campaign", tags=["miirag-campaign"])


def _context() -> tuple[Path, tuple[str, ...], HumanLoopService, ReviewCampaignStore]:
    dataset = loaded_dataset_path()
    if dataset is None:
        raise HTTPException(status_code=409, detail="Load a dataset in Setup before starting or continuing Human Loop review.")
    service = experiment_service()
    if service is None:
        raise HTTPException(status_code=409, detail="The Human Loop experiment workspace is unavailable.")
    classes = loaded_class_names()
    if not classes:
        raise HTTPException(status_code=409, detail="The loaded dataset has no class semantics to validate for Human Loop review.")
    return dataset, classes, service, ReviewCampaignStore(service.root)


def _campaign_config(campaign: ReviewCampaign, service: HumanLoopService) -> HumanLoopConfig:
    """Use the policy frozen when the campaign started, not mutable settings."""
    current = service.load_config()
    return HumanLoopConfig(
        enabled=True,
        threshold=campaign.feedback_target,
        minimum_corrected=campaign.minimum_corrected,
        eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
        manual_promotion=current.manual_promotion,
    )


def _payload(campaign: ReviewCampaign, service: HumanLoopService) -> dict[str, Any]:
    # Raw JSONL remains append-only for audit, but campaign UI/state must never
    # count two outcomes for the same dataset image. Latest review wins.
    """
    Build the campaign state payload for the review interface.
    
    Parameters:
    	campaign (ReviewCampaign): Campaign whose state is being reported.
    
    Returns:
    	dict[str, Any]: Serialized campaign data with per-dataset feedback counts, review status, outcome totals, and remaining feedback required.
    """
    campaign_records = service.feedback_store.authoritative_records(
        campaign.model_version,
        campaign_id=campaign.campaign_id,
        include_assigned=True,
    )
    counts = feedback_counts_by_dataset(campaign, campaign_records)
    outcomes = Counter(record.outcome.value for record in campaign_records)
    status = service.feedback_store.status(
        campaign.model_version,
        _campaign_config(campaign, service),
        campaign_id=campaign.campaign_id,
    )
    datasets = []
    for item in campaign.datasets:
        value = item.to_dict()
        value["feedback_count"] = counts.get(item.dataset_id, 0)
        datasets.append(value)
    return {
        **campaign.to_dict(),
        "datasets": datasets,
        "feedback": status.to_dict(),
        "outcomes": dict(sorted(outcomes.items())),
        "remaining": max(0, int(campaign.feedback_target) - int(status.eligible_records)),
    }


@router.get("")
def get_campaign() -> dict[str, Any]:
    dataset, classes, service, store = _context()
    campaign = store.active()
    compatibility = None
    if campaign is not None:
        compatibility = store.compatibility(
            campaign,
            dataset_path=dataset,
            class_names=classes,
            task="segmentation",
            model_family=campaign.model_family,
            annotation_format="polygon",
        )
    return {
        "active": None if campaign is None else _payload(campaign, service),
        "current_dataset": {
            "dataset_id": canonical_dataset_id(dataset),
            "path": str(dataset),
            "class_names": list(classes),
            "annotation_format": "polygon",
            "compatibility": compatibility,
        },
    }


@router.post("/start")
def start_campaign() -> dict[str, Any]:
    dataset, classes, service, store = _context()
    config = service.load_config()
    if not config.enabled:
        raise HTTPException(status_code=409, detail="Enable Human Loop before starting a review campaign.")
    active = service.model_registry.active("yolo-segmentation")
    if active is None:
        raise HTTPException(status_code=409, detail="Choose or train a baseline model before starting Human Loop review.")
    try:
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
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _payload(campaign, service)


@router.post("/enroll-current")
def enroll_current_dataset() -> dict[str, Any]:
    dataset, classes, service, store = _context()
    campaign = store.active()
    if campaign is None:
        raise HTTPException(status_code=409, detail="Start a Human Loop review campaign first.")
    active = service.model_registry.active("yolo-segmentation")
    if active is None or active.version_id != campaign.model_version:
        raise HTTPException(status_code=409, detail="The active model no longer matches this review campaign.")
    try:
        campaign = store.enroll_dataset(
            campaign.campaign_id,
            dataset,
            classes,
            task="segmentation",
            model_family=active.model_family,
            annotation_format="polygon",
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _payload(campaign, service)


@router.post("/complete")
def complete_campaign() -> dict[str, Any]:
    """Complete the active Human Loop review campaign.
    
    Returns:
    	dict[str, Any]: The completed campaign serialized as a dictionary.
    
    Raises:
    	HTTPException: If no campaign is active or the campaign cannot be completed.
    """
    _dataset, _classes, service, store = _context()
    campaign = store.active()
    if campaign is None:
        raise HTTPException(status_code=409, detail="There is no active Human Loop review campaign.")
    try:
        completed = store.complete(campaign.campaign_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return completed.to_dict()
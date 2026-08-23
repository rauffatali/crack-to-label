"""Dataset-scoped review-session orchestration for Human Loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from core.miirag.review_session import (
    complete_review_session,
    load_active_review_session,
    start_review_session,
)
from core.miirag.service import HumanLoopService
from ..session import get_session


router = APIRouter(prefix="/api/miirag/review-session", tags=["miirag-review-session"])


def _context() -> tuple[Path, HumanLoopService]:
    dataset_path = getattr(get_session(), "dataset_path", None)
    if dataset_path is None:
        raise HTTPException(status_code=409, detail="Load the project dataset in Setup before starting a review session.")
    dataset = Path(dataset_path).expanduser().resolve()
    if not dataset.is_dir():
        raise HTTPException(status_code=409, detail="The loaded project dataset is unavailable.")
    return dataset, HumanLoopService(dataset / "output" / "miirag")


@router.get("")
def get_review_session() -> dict[str, Any]:
    dataset, service = _context()
    current = load_active_review_session(service.root)
    return {
        "dataset_path": str(dataset),
        "active": current,
    }


@router.post("/start")
def start_current_review_session() -> dict[str, Any]:
    dataset, service = _context()
    config = service.load_config()
    if not config.enabled:
        raise HTTPException(status_code=409, detail="Enable Human Loop before starting a feedback review.")
    active = service.model_registry.active("yolo-segmentation")
    if active is None:
        raise HTTPException(status_code=409, detail="Choose or train a baseline model before starting feedback review.")
    try:
        feedback = service.feedback_status(active.version_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if feedback.ready:
        raise HTTPException(status_code=409, detail="The feedback target is already reached. Prepare the next model instead of starting another review session.")
    session = start_review_session(
        service.root,
        dataset_path=dataset,
        model_version=active.version_id,
        feedback_target=feedback.threshold,
        starting_feedback_count=feedback.eligible_records,
    )
    return session


@router.post("/complete")
def complete_current_review_session() -> dict[str, Any]:
    _dataset, service = _context()
    completed = complete_review_session(service.root, reason="manual")
    return {"completed": completed}

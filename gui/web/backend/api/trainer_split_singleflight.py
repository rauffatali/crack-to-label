"""Compatibility route for Trainer split planning.

This module remains mounted first for backwards-compatible router ordering, but all
split behavior now lives in trainer_fast_finalize_dispatch. Keeping one authoritative
implementation prevents duplicate locks, duplicate caches, and competing progress
state machines.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..schemas import TrainingSnapshotPlanRequest, TrainingSnapshotPlanResponse
from . import trainer_fast_finalize_dispatch as authoritative


router = APIRouter(prefix="/api/trainer", tags=["trainer"])


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
async def trainer_split_plan_singleflight(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    """Delegate to and await the authoritative guarded/cached split coordinator."""
    return await authoritative.trainer_prepare_split_once(body)

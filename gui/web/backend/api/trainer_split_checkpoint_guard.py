"""Guard expensive Trainer split planning until pretrained checkpoint identity is stable.

The legacy Trainer can request a split plan as soon as the draft becomes valid, before
its asynchronously loaded local checkpoint registry has selected the compatible base
checkpoint. That first request performs the full image/mask scan, then checkpoint
selection changes the request and triggers the same expensive scan a second time.

This route is mounted before the progress-aware split route. For pretrained training,
it refuses to start the CPU-heavy planner until a concrete checkpoint registry id is
present. Once the checkpoint is resolved, the existing progress-aware planner runs
normally. Training from scratch is unaffected.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..schemas import TrainingSnapshotPlanRequest, TrainingSnapshotPlanResponse
from . import trainer_preparation_progress as preparation_progress


router = APIRouter(prefix="/api/trainer", tags=["trainer"])


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_split_plan_after_checkpoint_resolution(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    pretrained = body.parameters.get("pretrained", True) is not False
    if pretrained and not body.base_checkpoint_registry_id:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "BASE_CHECKPOINT_PENDING",
                "message": (
                    "Waiting for the compatible local base checkpoint to be resolved. "
                    "The training split has not been rescanned."
                ),
            },
        )
    return preparation_progress._run(body, "Preparing training split")

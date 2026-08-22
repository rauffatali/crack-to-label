"""Progress-aware snapshot materialization entrypoint.

Snapshot creation performs an expensive safety revalidation before the durable
snapshot worker can be submitted. This route is mounted before the task-aware
Trainer router and instruments that pre-copy validation with the existing
Trainer preparation progress registry, so the frontend can report real
image-by-image progress instead of showing only a timer.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.trainer.checkpoints import CheckpointReferenceError
from core.trainer.snapshot_materialization import SnapshotMaterializationError
from core.trainer.snapshot_specification import SnapshotPlanningError

from ..schemas import (
    TrainingSnapshotMaterializeRequest,
    TrainingSnapshotPlanRequest,
    TrainingSnapshotRecord,
)
from . import trainer as legacy
from . import trainer_preparation_progress as preparation_progress
from . import trainer_task_dispatch as task_dispatch


router = APIRouter(prefix="/api/trainer", tags=["trainer"])


@router.post(
    "/snapshots/materialize",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_materialize_snapshot_with_progress(
    body: TrainingSnapshotMaterializeRequest,
) -> TrainingSnapshotRecord:
    """Validate the frozen plan with real progress, then start the snapshot worker."""
    plan_body = TrainingSnapshotPlanRequest.model_validate(
        {
            **body.model_dump(),
            "expected_specification_digest": body.specification_digest,
        }
    )
    try:
        preview = preparation_progress._instrumented_planner(
            plan_body,
            "Preparing training snapshot",
        )
        specification = preview["specification"]
        if (
            preview["specification_state"] != "valid"
            or not preview["ready_for_materialization"]
            or specification["specification_id"] != body.specification_id
            or specification["integrity"]["specification_digest"]
            != body.specification_digest
        ):
            raise SnapshotMaterializationError(
                "SPECIFICATION_STALE",
                "The finalized specification changed; regenerate it explicitly.",
            )

        record = task_dispatch._task_materializer().submit(
            finalized_specification=specification,
            planning_request=plan_body.model_dump(mode="json"),
            context_provider=lambda: task_dispatch._materialization_context(
                body.annotation_source
            ),
            revalidate=lambda: task_dispatch._snapshot_plan_payload(plan_body),
        )
        return TrainingSnapshotRecord.model_validate(record)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SPECIFICATION_STALE", "message": str(exc)},
        ) from exc
    except SnapshotMaterializationError as exc:
        raise legacy._materialization_error(exc) from exc

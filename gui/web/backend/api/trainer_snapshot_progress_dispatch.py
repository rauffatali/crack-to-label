"""Progress-aware snapshot materialization entrypoint.

The finalized specification is persisted by the finalization endpoint. Snapshot
creation therefore does not repeat the expensive full-data validation inside the
HTTP request. The durable snapshot record is created immediately and the worker
performs the mandatory live revalidation in the background, where progress can be
polled and recovered after a browser refresh.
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
    """Create the durable snapshot job immediately, then revalidate in its worker."""
    plan_body = TrainingSnapshotPlanRequest.model_validate(
        {
            **body.model_dump(),
            "expected_specification_digest": body.specification_digest,
        }
    )
    try:
        try:
            specification = preparation_progress.load_finalized_specification(
                body.specification_id,
                body.specification_digest,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "FINALIZED_SPECIFICATION_NOT_PERSISTED",
                    "message": (
                        "This finalized training plan predates the recoverable snapshot workflow. "
                        "Finalize the current plan once more, then create the snapshot again."
                    ),
                },
            ) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "FINALIZED_SPECIFICATION_INVALID",
                    "message": "The saved finalized training plan is unavailable or inconsistent. Finalize it again.",
                },
            ) from exc

        if (
            specification.get("specification_id") != body.specification_id
            or specification.get("integrity", {}).get("specification_digest")
            != body.specification_digest
            or specification.get("model_family_id") != body.family_id
            or specification.get("training_adapter_id") != body.adapter_id
            or specification.get("annotation_source") != body.annotation_source
        ):
            raise SnapshotMaterializationError(
                "SPECIFICATION_STALE",
                "The saved finalized specification does not match this snapshot request.",
            )

        # submit() writes the durable registry record before returning. From this
        # point onward browser refreshes can always rediscover the operation.
        record = task_dispatch._task_materializer().submit(
            finalized_specification=specification,
            planning_request=plan_body.model_dump(mode="json"),
            context_provider=lambda: task_dispatch._materialization_context(
                body.annotation_source
            ),
            # The safety revalidation still happens, but now inside the durable
            # worker. Instrument it so the UI can show real image X / Y progress.
            revalidate=lambda: preparation_progress._instrumented_planner(
                plan_body,
                "Checking snapshot data",
            ),
        )
        return TrainingSnapshotRecord.model_validate(record)
    except HTTPException:
        raise
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SPECIFICATION_STALE", "message": str(exc)},
        ) from exc
    except SnapshotMaterializationError as exc:
        raise legacy._materialization_error(exc) from exc

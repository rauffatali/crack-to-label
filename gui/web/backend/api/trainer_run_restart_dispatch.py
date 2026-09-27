"""Safe restart endpoint for interrupted real Trainer runs.

A restart reuses the same immutable READY snapshot and durable run identity,
while creating a new attempt. The previous interrupted/failed attempt remains
in the run history. This route keeps retry + start server-side so the browser
cannot leave a real run stranded in CREATED between two separate requests.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.trainer.local_execution import (
    CREATED,
    FAILED,
    REAL_EXECUTION_MODE,
    RETRYABLE_RUN_STATES,
    LocalExecutionError,
)

from ..schemas import TrainingRunRecord, TrainingRunStartRequest
from . import trainer as legacy
from .trainer_task_dispatch import _task_run_service


router = APIRouter(prefix="/api/trainer", tags=["trainer"])


@router.post(
    "/runs/{run_id}/restart-local-training",
    response_model=TrainingRunRecord,
    status_code=202,
)
def trainer_restart_local_training(
    run_id: str,
    body: TrainingRunStartRequest,
) -> TrainingRunRecord:
    """Restart one retryable real-training run against its sealed snapshot."""
    service = _task_run_service()
    try:
        run = service.registry.get_run(run_id)
        if run.get("execution_mode") != REAL_EXECUTION_MODE:
            raise LocalExecutionError(
                "EXECUTION_MODE_REJECTED",
                "Only a real local training run can be restarted here.",
            )
        if run.get("status") not in RETRYABLE_RUN_STATES:
            raise LocalExecutionError(
                "RUN_NOT_RETRYABLE",
                "This training run is not currently restartable.",
            )

        # retry() preserves the run identity/history and resets real training to
        # CREATED. start() then performs the normal immutable-snapshot,
        # checkpoint, inference, and client-safety validation before creating a
        # new attempt.
        service.retry(run_id)
        try:
            started = service.start(
                run_id,
                confirm_inference_unload=body.confirm_inference_unload,
                client_safety=body.model_dump(
                    exclude={"confirm_inference_unload"}
                ),
            )
        except LocalExecutionError as exc:
            # Never leave a failed restart looking like an idle, newly-created
            # run. If start rejected before it could transition, make the
            # recovery failure explicit and retryable again.
            current = service.registry.get_run(run_id)
            if current.get("status") == CREATED:
                service.registry.transition(
                    run_id,
                    FAILED,
                    current_stage="restart_preflight",
                    error_code=exc.code,
                    error_message=exc.safe_message,
                )
            raise

        return TrainingRunRecord.model_validate(service.public_run(started))
    except LocalExecutionError as exc:
        raise legacy._execution_error(exc) from exc
    except HTTPException:
        raise

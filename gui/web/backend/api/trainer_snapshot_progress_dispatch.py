"""Progress-aware snapshot materialization entrypoint.

The finalized specification is persisted by the finalization endpoint. Snapshot
creation therefore does not repeat the expensive full-data validation inside the
HTTP request. The durable snapshot record is created immediately and the worker
performs the mandatory live revalidation in the background, where progress can be
polled and recovered after a browser refresh.

Snapshot materialization is also idempotent by specification digest. If the exact
snapshot already exists, Trainer recovers it before doing any new CPU-heavy work.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.trainer.checkpoints import CheckpointReferenceError
from core.trainer.snapshot_materialization import (
    ACTIVE_STATES,
    READY,
    SnapshotMaterializationError,
    contained_path,
    snapshot_id_for_digest,
    verify_snapshot_directory,
)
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


def _recover_exact_snapshot(body: TrainingSnapshotMaterializeRequest) -> dict | None:
    """Return the exact existing snapshot without recreating it when safe.

    READY snapshots are integrity-checked before reuse. Active snapshots are
    returned directly so a refreshed browser can reconnect to the same durable
    operation instead of starting a duplicate worker.
    """
    service = task_dispatch._task_materializer()
    snapshot_id = snapshot_id_for_digest(body.specification_digest)
    existing = service.registry.get_internal(snapshot_id)
    if existing is None:
        return None

    if (
        existing.get("specification_id") != body.specification_id
        or existing.get("specification_digest") != body.specification_digest
        or existing.get("model_family_id") != body.family_id
        or existing.get("training_adapter_id") != body.adapter_id
        or existing.get("annotation_source") != body.annotation_source
    ):
        return None

    state = str(existing.get("state") or "")
    if state in ACTIVE_STATES:
        return service.registry.public_record(existing)

    if state != READY:
        return None

    snapshot_dir = contained_path(service.snapshots_root, snapshot_id, must_exist=True)
    verification = verify_snapshot_directory(snapshot_dir)
    if (
        not verification.get("verified")
        or verification.get("content_digest") != existing.get("content_digest")
    ):
        raise SnapshotMaterializationError(
            "READY_SNAPSHOT_CORRUPT",
            "The existing training snapshot failed its integrity check and cannot be reused.",
        )

    return service.registry.public_record(existing)


@router.post(
    "/snapshots/materialize",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_materialize_snapshot_with_progress(
    body: TrainingSnapshotMaterializeRequest,
) -> TrainingSnapshotRecord:
    """Recover an exact snapshot or create a durable job immediately."""
    plan_body = TrainingSnapshotPlanRequest.model_validate(
        {
            **body.model_dump(),
            "expected_specification_digest": body.specification_digest,
        }
    )
    try:
        # First check the durable registry. This deliberately happens before
        # loading the newly persisted finalization artifact so snapshots created
        # by earlier Trainer versions can still be recovered and reused.
        recovered = _recover_exact_snapshot(body)
        if recovered is not None:
            return TrainingSnapshotRecord.model_validate(recovered)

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

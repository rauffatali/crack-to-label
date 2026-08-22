"""Recoverable snapshot materialization entrypoint.

The expensive dataset traversal happens while preparing the training specification.
Snapshot creation must not repeat that full traversal before copying. The finalized
specification already contains the exact candidate/file digests produced during
Configure, and the materializer verifies source image bytes against those digests
while it physically copies them into the snapshot.

Snapshot materialization is idempotent by specification digest. If the exact
snapshot already exists, Trainer recovers it before doing any new work.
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
from . import trainer_snapshot_fast_io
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


def _finalized_preview(specification: dict) -> dict:
    """Return the already-reviewed frozen specification without rescanning sources.

    The materializer still enforces source safety during copy: each source image is
    SHA-256 hashed as its bytes are copied and must match the digest frozen during
    Configure. Candidate availability/geometry is also rebuilt while annotations
    are emitted, and the completed snapshot receives its normal integrity pass.
    """
    return {
        "specification": specification,
        "specification_state": "valid",
        "ready_for_materialization": True,
    }


@router.post(
    "/snapshots/materialize",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_materialize_snapshot_with_progress(
    body: TrainingSnapshotMaterializeRequest,
) -> TrainingSnapshotRecord:
    """Recover an exact snapshot or start copy-time verification immediately."""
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

        # Stage files are temporary and are fully SHA-256 verified before READY.
        # Install staging-only I/O optimizations before the materializer is used:
        # source bytes are still hashed while copying, but we avoid an immediate
        # second destination read and hundreds of per-file Windows fsync calls.
        trainer_snapshot_fast_io.install_snapshot_fast_io()

        # submit() writes the durable registry record before returning. No second
        # full dataset planner is run here. The worker begins staging/copying and
        # verifies the source image digest in the same physical read used to copy it.
        record = task_dispatch._task_materializer().submit(
            finalized_specification=specification,
            planning_request=plan_body.model_dump(mode="json"),
            context_provider=lambda: task_dispatch._materialization_context(
                body.annotation_source
            ),
            revalidate=lambda: _finalized_preview(specification),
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

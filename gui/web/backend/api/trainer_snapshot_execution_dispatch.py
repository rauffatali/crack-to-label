"""Snapshot-bound overrides for real Trainer execution.

These routes are mounted before the task/legacy Trainer routers.  They make a
READY immutable snapshot authoritative for real-training parameters and the
base-checkpoint identity, so mutable browser state cannot alter a sealed run.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.trainer.local_execution import LocalExecutionError, REAL_EXECUTION_MODE
from core.trainer.snapshot_execution import load_snapshot_execution_configuration
from core.trainer.snapshot_materialization import READY, contained_path, verify_snapshot_directory
from core.trainer.segmentation_checkpoints import SEGMENTATION_FAMILY_ID
from core.models.weights import get_weights_dir
from models.train.ultralytics import real_training_preflight
from models.train.ultralytics.ultralytics_segmentation_training import (
    segmentation_training_preflight,
)

from ..schemas import (
    TrainingRealPreflightRequest,
    TrainingRealPreflightResponse,
    TrainingRunCreateRequest,
    TrainingRunRecord,
)
from . import trainer as legacy
from . import trainer_task_dispatch as task


router = APIRouter(prefix="/api/trainer", tags=["trainer"])


def _ready_snapshot_execution(snapshot_id: str) -> tuple[dict, dict]:
    service = task._task_materializer()
    record = service.registry.get_internal(snapshot_id)
    if not record or record.get("state") != READY:
        raise LocalExecutionError(
            "SNAPSHOT_NOT_READY",
            "Only a verified READY snapshot may be used for real training.",
        )
    snapshot_dir = contained_path(service.snapshots_root, snapshot_id, must_exist=True)
    verification = verify_snapshot_directory(snapshot_dir)
    if (
        not verification["verified"]
        or verification["content_digest"] != record.get("content_digest")
    ):
        raise LocalExecutionError(
            "SNAPSHOT_INTEGRITY_FAILED",
            "Snapshot integrity verification failed.",
        )
    configuration = load_snapshot_execution_configuration(
        snapshot_dir=snapshot_dir,
        snapshot_record=record,
    )
    return record, configuration


@router.get("/snapshots/{snapshot_id}/execution-configuration")
def trainer_snapshot_execution_configuration(snapshot_id: str) -> dict:
    """Expose only the bounded, sealed execution fields needed by the UI."""
    try:
        _record, configuration = _ready_snapshot_execution(snapshot_id)
        return configuration
    except LocalExecutionError as exc:
        raise legacy._execution_error(exc) from exc


@router.post(
    "/local-training-preflight",
    response_model=TrainingRealPreflightResponse,
)
def trainer_real_training_preflight(
    body: TrainingRealPreflightRequest,
) -> TrainingRealPreflightResponse:
    """Preflight the immutable snapshot's sealed configuration, not draft state."""
    try:
        record, configuration = _ready_snapshot_execution(body.snapshot_id)
        inference = {
            **legacy._active_inference_summary(),
            "unsaved_annotation_work": body.unsaved_annotation_work,
            "annotation_save_in_progress": body.annotation_save_in_progress,
            "unresolved_preview": body.unresolved_preview,
        }
        family_id = str(record.get("model_family_id") or "")
        preflight = (
            segmentation_training_preflight
            if family_id == SEGMENTATION_FAMILY_ID
            else real_training_preflight
        )
        payload = preflight(
            run_root=legacy._training_root() / "runs",
            snapshot_root=legacy._snapshot_root(),
            weights_root=get_weights_dir(),
            parameters=dict(configuration["parameters"]),
            checkpoint_registry_id=str(configuration["checkpoint_reference_id"]),
            active_inference=inference,
            snapshot_record=record,
        )
        return TrainingRealPreflightResponse.model_validate(payload)
    except LocalExecutionError as exc:
        raise legacy._execution_error(exc) from exc


@router.post("/runs", response_model=TrainingRunRecord, status_code=201)
def trainer_create_run(body: TrainingRunCreateRequest) -> TrainingRunRecord:
    """Create runs; real execution is always bound to the sealed snapshot config."""
    try:
        payload = body.model_dump()
        if body.execution_mode == REAL_EXECUTION_MODE:
            record, configuration = _ready_snapshot_execution(body.snapshot_id)
            if (
                body.model_family_id != record.get("model_family_id")
                or body.training_adapter_id != record.get("training_adapter_id")
            ):
                raise LocalExecutionError(
                    "SNAPSHOT_ADAPTER_MISMATCH",
                    "Snapshot does not match the selected model and adapter.",
                )
            payload["parameters"] = dict(configuration["parameters"])
            payload["checkpoint_reference_id"] = str(
                configuration["checkpoint_reference_id"]
            )
        service = task._task_run_service()
        run = service.create_run(**payload)
        return TrainingRunRecord.model_validate(service.public_run(run))
    except LocalExecutionError as exc:
        raise legacy._execution_error(exc) from exc

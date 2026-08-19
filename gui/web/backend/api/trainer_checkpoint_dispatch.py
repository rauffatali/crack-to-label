"""Task-aware checkpoint endpoints for the shared Trainer workspace."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from core.models.weights import get_weights_dir
from core.trainer.checkpoints import CheckpointReferenceError
from core.trainer.nonblocking_segmentation_checkpoint_acquisition import (
    NonBlockingSegmentationCheckpointAcquisitionService,
)
from core.trainer.segmentation_checkpoint_acquisition import (
    SegmentationCheckpointAcquisitionError,
)
from core.trainer.segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    list_local_segmentation_checkpoints,
    validate_segmentation_checkpoint_reference,
)

from ..schemas import TrainingBaseCheckpointAcquisitionRequest, TrainingBaseCheckpointRequest
from . import trainer as legacy


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
DETECTION_FAMILY_ID = "yolo11-detection"
_ACTIVE_ACQUISITION_STATES = frozenset({"downloading", "cancelling"})


class TaskCheckpointAcquireRequest(BaseModel):
    family_id: Literal["yolo11-detection", "yolo11-segmentation"]
    model_size: Literal["nano", "small"]


class TaskCheckpointValidateRequest(BaseModel):
    family_id: Literal["yolo11-detection", "yolo11-segmentation"]
    model_size: Literal["nano", "small", "medium"]
    pretrained: bool = True
    registry_id: str | None = Field(default=None, max_length=160)


_SERVICE_LOCK = threading.RLock()
_SERVICE: NonBlockingSegmentationCheckpointAcquisitionService | None = None
_SERVICE_ROOT: str | None = None


def _service() -> NonBlockingSegmentationCheckpointAcquisitionService:
    global _SERVICE, _SERVICE_ROOT
    root = Path(get_weights_dir()).absolute()
    key = str(root)
    with _SERVICE_LOCK:
        if _SERVICE is None or _SERVICE_ROOT != key:
            if _SERVICE is not None:
                _SERVICE.close()
            _SERVICE = NonBlockingSegmentationCheckpointAcquisitionService(root)
            _SERVICE_ROOT = key
        return _SERVICE


def shutdown_checkpoint_acquisition() -> None:
    global _SERVICE, _SERVICE_ROOT
    with _SERVICE_LOCK:
        service = _SERVICE
        _SERVICE = None
        _SERVICE_ROOT = None
    if service is not None:
        service.close()


@router.get("/base-checkpoints")
def trainer_base_checkpoints(
    family_id: str = Query(default=DETECTION_FAMILY_ID, min_length=1, max_length=120),
):
    if family_id != SEGMENTATION_FAMILY_ID:
        return legacy.trainer_base_checkpoints(family_id)
    checkpoints = list_local_segmentation_checkpoints(
        weights_root=get_weights_dir(), family_id=family_id
    )
    acquisitions = _service().list_states(family_id)
    return {
        "schema_version": 1,
        "family_id": family_id,
        "checkpoints": [item.to_dict() for item in checkpoints],
        "download_available": True,
        "acquisitions": list(acquisitions),
    }


@router.post("/base-checkpoint/validate")
def trainer_validate_base_checkpoint(body: TaskCheckpointValidateRequest):
    if body.family_id != SEGMENTATION_FAMILY_ID:
        return legacy.trainer_validate_base_checkpoint(
            TrainingBaseCheckpointRequest.model_validate(body.model_dump())
        )
    try:
        return validate_segmentation_checkpoint_reference(
            weights_root=get_weights_dir(),
            registry_id=body.registry_id,
            family_id=body.family_id,
            model_size=body.model_size,
            pretrained=body.pretrained,
        ).to_dict()
    except CheckpointReferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/base-checkpoints/acquire", status_code=202)
def trainer_acquire_base_checkpoint(body: TaskCheckpointAcquireRequest):
    if body.family_id != SEGMENTATION_FAMILY_ID:
        return legacy.trainer_acquire_base_checkpoint(
            TrainingBaseCheckpointAcquisitionRequest.model_validate(body.model_dump())
        )
    try:
        return _service().start(body.model_size)
    except SegmentationCheckpointAcquisitionError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


def _cancel_base_checkpoint_acquisition(model_size: str, family_id: str):
    if model_size not in {"nano", "small"}:
        raise HTTPException(
            status_code=422,
            detail="Only Nano and Small checkpoint acquisitions are supported.",
        )
    if family_id != SEGMENTATION_FAMILY_ID:
        return legacy.trainer_cancel_base_checkpoint_acquisition(model_size)
    try:
        return _service().cancel(model_size)
    except SegmentationCheckpointAcquisitionError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


def _active_for_model(states, model_size: str) -> bool:
    return any(
        str(state.get("model_size")) == model_size
        and str(state.get("status")) in _ACTIVE_ACQUISITION_STATES
        for state in states
    )


def _resolve_cancel_family(model_size: str, family_id: str | None) -> str:
    if family_id:
        if family_id not in {DETECTION_FAMILY_ID, SEGMENTATION_FAMILY_ID}:
            raise HTTPException(
                status_code=422,
                detail="Checkpoint acquisition family is not supported.",
            )
        return family_id

    # Backward compatibility for pre-Step-2 clients that only sent model size.
    # Infer only when one family has the matching active transfer. If both do,
    # fail closed instead of cancelling the wrong family's download.
    segmentation_active = _active_for_model(
        _service().list_states(SEGMENTATION_FAMILY_ID), model_size
    )
    detection_active = _active_for_model(
        legacy._checkpoint_acquisition_service().list_states(DETECTION_FAMILY_ID),
        model_size,
    )
    if segmentation_active and detection_active:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "CHECKPOINT_ACQUISITION_FAMILY_REQUIRED",
                "message": "More than one matching checkpoint download is active; select the model family before cancelling.",
            },
        )
    if segmentation_active:
        return SEGMENTATION_FAMILY_ID
    return DETECTION_FAMILY_ID


@router.delete("/base-checkpoints/acquire/{model_size}")
def trainer_cancel_base_checkpoint_acquisition(
    model_size: str,
    family_id: str | None = Query(default=None, min_length=1, max_length=120),
):
    """Cancel the selected family's acquisition through the legacy public URL."""
    return _cancel_base_checkpoint_acquisition(
        model_size,
        _resolve_cancel_family(model_size, family_id),
    )


@router.post("/base-checkpoints/acquisitions/{model_size}/cancel")
def trainer_cancel_base_checkpoint_acquisition_compat(model_size: str):
    """Compatibility alias for the first segmentation integration prototype."""
    return _cancel_base_checkpoint_acquisition(model_size, SEGMENTATION_FAMILY_ID)

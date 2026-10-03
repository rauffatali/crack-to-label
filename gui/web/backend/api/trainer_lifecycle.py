"""Per-image app-output adoption and approval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core.trainer.app_output_identity import RawOutputValidationError
from core.trainer.readiness import (
    AppOutputLifecycle,
    LifecycleConflictError,
    LifecycleError,
)
from ..schemas import (
    TrainerAdoptionRequest,
    TrainerApprovalRequest,
    TrainerApprovalRevocationRequest,
    TrainerLifecycleResponse,
)
from ..session import get_session


router = APIRouter(prefix="/api/trainer", tags=["trainer-lifecycle"])


def _target(image_id: int):
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    if image_id < 0 or image_id >= len(session.images):
        raise HTTPException(status_code=404, detail="Image id is out of range.")
    return session, session.images[image_id]


def _service_for(session) -> AppOutputLifecycle:
    if session.dataset_path is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    return AppOutputLifecycle(session.dataset_path, list(session.labels or []))


def _response(status) -> TrainerLifecycleResponse:
    payload = status.to_dict()
    payload.pop("normalized_rel_path", None)
    return TrainerLifecycleResponse(**payload)


def _raise_lifecycle_error(exc: Exception) -> None:
    if isinstance(exc, LifecycleConflictError):
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    if isinstance(exc, RawOutputValidationError):
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    if isinstance(exc, LifecycleError):
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    raise exc


@router.get("/images/{image_id}", response_model=TrainerLifecycleResponse)
def get_image_lifecycle(image_id: int) -> TrainerLifecycleResponse:
    session, rel_path = _target(image_id)
    try:
        return _response(_service_for(session).status(rel_path))
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)


@router.post("/images/{image_id}/adoption", response_model=TrainerLifecycleResponse)
def adopt_image_output(
    image_id: int,
    body: TrainerAdoptionRequest,
) -> TrainerLifecycleResponse:
    session, rel_path = _target(image_id)
    try:
        status = _service_for(session).adopt(
            rel_path,
            expected_raw_identity=body.expected_raw_identity,
        )
        return _response(status)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)


@router.put("/images/{image_id}/approval", response_model=TrainerLifecycleResponse)
def approve_image_output(
    image_id: int,
    body: TrainerApprovalRequest,
) -> TrainerLifecycleResponse:
    session, rel_path = _target(image_id)
    try:
        status = _service_for(session).approve(
            rel_path,
            expected_raw_identity=body.expected_raw_identity,
            state=body.state,
            reviewer=body.reviewer,
            note=body.note,
        )
        return _response(status)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)


@router.delete("/images/{image_id}/approval", response_model=TrainerLifecycleResponse)
def revoke_image_approval(
    image_id: int,
    body: TrainerApprovalRevocationRequest,
) -> TrainerLifecycleResponse:
    session, rel_path = _target(image_id)
    try:
        status = _service_for(session).revoke(
            rel_path,
            expected_raw_identity=body.expected_raw_identity,
        )
        return _response(status)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)

"""Per-image app-output adoption and approval endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from core.trainer.output_identity import RawOutputValidationError
from core.trainer.readiness import (
    AppOutputLifecycle,
    LifecycleConflictError,
    LifecycleError,
)
from core.trainer.output_inventory import (
    InventoryError,
    build_inventory,
    filter_and_page,
    select_from_inventory,
)
from core.trainer.snapshot_spec import SnapshotSpecError, create_snapshot_spec
from ..schemas import (
    TrainerAdoptionRequest,
    TrainerApprovalRequest,
    TrainerApprovalRevocationRequest,
    TrainerLifecycleResponse,
    TrainerInventoryResponse,
    TrainerSelectionRequest,
    TrainerSelectionResponse,
    TrainerSnapshotSpecRequest,
    TrainerSnapshotSpecResponse,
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


def _raise_inventory_error(exc: InventoryError) -> None:
    status_code = (
        400
        if exc.code == "no_dataset"
        else 409
        if exc.code in {"dataset_changed", "input_changed", "stale_inventory"}
        else 422
    )
    raise HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": str(exc)},
    ) from exc


def _raise_snapshot_spec_error(exc: SnapshotSpecError) -> None:
    raise HTTPException(
        status_code=422,
        detail={"code": exc.code, "message": str(exc)},
    ) from exc


@router.get("/inventory", response_model=TrainerInventoryResponse)
def get_trainer_inventory(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    state: Literal["invalid", "requires_adoption", "awaiting_approval", "stale", "approved"] | None = None,
    eligible: bool | None = None,
    annotation_mode: Literal["empty", "nonempty", "unknown"] | None = None,
    path_contains: str | None = None,
) -> TrainerInventoryResponse:
    try:
        inventory = build_inventory(get_session())
        return TrainerInventoryResponse(
            **filter_and_page(
                inventory,
                page=page,
                page_size=page_size,
                state=state,
                eligible=eligible,
                annotation_mode=annotation_mode,
                path_contains=path_contains,
            )
        )
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.post("/selection", response_model=TrainerSelectionResponse)
def select_trainer_images(body: TrainerSelectionRequest) -> TrainerSelectionResponse:
    if body.mode == "all_eligible" and (body.count is not None or body.stable_image_ids is not None):
        raise HTTPException(status_code=422, detail="all_eligible does not accept count or stable_image_ids.")
    if body.mode == "first_n_eligible" and (body.count is None or body.stable_image_ids is not None):
        raise HTTPException(status_code=422, detail="first_n_eligible requires count and does not accept stable_image_ids.")
    if body.mode == "explicit_ids" and (body.stable_image_ids is None or body.count is not None):
        raise HTTPException(status_code=422, detail="explicit_ids requires stable_image_ids and does not accept count.")
    try:
        return TrainerSelectionResponse(
            **select_from_inventory(
                get_session(),
                inventory_token=body.inventory_token,
                mode=body.mode,
                count=body.count,
                stable_image_ids=body.stable_image_ids,
            )
        )
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.post(
    "/snapshot-specifications",
    response_model=TrainerSnapshotSpecResponse,
)
def create_trainer_snapshot_specification(
    body: TrainerSnapshotSpecRequest,
) -> TrainerSnapshotSpecResponse:
    try:
        spec = create_snapshot_spec(
            get_session(),
            inventory_token=body.inventory_token,
            stable_image_ids=body.stable_image_ids,
        )
        return TrainerSnapshotSpecResponse(**spec.to_dict())
    except InventoryError as exc:
        _raise_inventory_error(exc)
    except SnapshotSpecError as exc:
        _raise_snapshot_spec_error(exc)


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

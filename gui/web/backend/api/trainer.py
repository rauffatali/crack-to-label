"""Per-image app-output adoption and approval endpoints."""

from __future__ import annotations

import logging
from typing import Annotated, Literal
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from core.trainer.dataset_split_plan import DatasetSplitPlanError, create_dataset_split_plan
from core.trainer.checkpoint_identity import CheckpointIdentityError, identify_managed_checkpoint, strict_json
from ..services.custom_model_uploads import managed_weights_root, resolve_managed_checkpoint_reference

from core.trainer.materialization import materialize_snapshot
from core.trainer.materialized_snapshot import MaterializationError, load_materialized_snapshot
from core.trainer.paths import TrainerPathError, resolve_training_root, prepare_training_project
from core.storage import ApplicationStorage, StorageError
from core.storage import paths as storage_paths
from ..services.annotation_persistence.save_coordination import dataset_export_lock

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
from core.trainer.snapshot_spec import SnapshotSpecError, create_snapshot_spec, snapshot_spec_from_dict
from ..schemas import (
    TrainerAdoptionRequest,
    TrainerApprovalRequest,
    TrainerApprovalRevocationRequest,
    TrainerReviewedApprovalRequest,
    TrainerPartitionAnalysisRequest, TrainerPartitionFreezeRequest, TrainerCompositionRequest,
    TrainerLifecycleResponse,
    TrainerInventoryResponse,
    TrainerSelectionRequest,
    TrainerSelectionResponse,
    TrainerSnapshotSpecRequest,
    TrainerSelectedSnapshotRequest,
    TrainerHeldOutSnapshotRequest,
    TrainerSnapshotSpecResponse,
    TrainerMaterializationRequest,
    TrainerMaterializedSnapshotResponse,
    TrainerDatasetSplitPlanRequest,
    TrainerDatasetSplitPlanResponse,
    TrainerCheckpointIdentityRequest,
    TrainerCheckpointIdentityResponse,
)
from ..session import get_session


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/trainer", tags=["trainer-lifecycle"])


class _CheckpointIdentityRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def validate_request(request):
            try:
                request._json = strict_json(await request.body())
                return await handler(request)
            except (CheckpointIdentityError, RequestValidationError) as exc:
                raise HTTPException(422, detail={"code": "invalid_checkpoint_reference",
                                                "message": "The managed checkpoint request is invalid."}) from exc

        return validate_request


def create_checkpoint_identity(body: TrainerCheckpointIdentityRequest):
    try:
        root = managed_weights_root()
    except OSError as exc:
        raise HTTPException(422, detail={"code": "unsafe_path",
                                        "message": "Managed checkpoint storage cannot be inspected safely."}) from exc
    try:
        identity = identify_managed_checkpoint(
            body.managed_reference,
            resolve_reference=lambda reference: resolve_managed_checkpoint_reference(reference, root))
        return {"managed_reference": body.managed_reference, "content_identity": identity.to_dict()}
    except CheckpointIdentityError as exc:
        status = (404 if exc.code == "checkpoint_not_found" else
                  409 if exc.code in {"checkpoint_unreadable", "checkpoint_changed_during_identity"} else 422)
        raise HTTPException(status, detail={"code": exc.code, "message": str(exc)}) from exc


router.add_api_route("/checkpoint-identities", create_checkpoint_identity, methods=["POST"],
                     response_model=TrainerCheckpointIdentityResponse,
                     route_class_override=_CheckpointIdentityRoute)


class _DatasetSplitPlanRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def validate_request(request):
            try:
                # Cache parsed JSON before FastAPI converts parser failures to HTTP 400.
                await request.json()
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise HTTPException(422, detail={"code": "invalid_split_plan",
                                                "message": "The split plan request JSON is invalid."}) from exc
            try:
                return await handler(request)
            except RequestValidationError as exc:
                raise HTTPException(422, detail={"code": "invalid_split_plan",
                                                "message": "The split plan request is invalid."}) from exc

        return validate_request


def _project_training_root(project_scope):
    if project_scope is not None:
        storage_paths.validate_scope_id(project_scope)
    root = storage_paths.resolve_application_root()
    if storage_paths.inspect_path(root) is None:
        raise MaterializationError("snapshot_not_found", "Trainer project history was not found.")
    app = ApplicationStorage.open(root_override=root)
    if project_scope is None:
        project_scope = _current_project_scope()
    return resolve_training_root(project=app.open_project(project_scope))


def _dataset_scope(dataset):
    if dataset is None:
        raise MaterializationError("no_dataset", "No dataset loaded.")
    source = storage_paths.canonical_directory(dataset)
    platform = storage_paths.platform_name()
    return storage_paths.project_scope_id(storage_paths.canonical_path_text(str(source), platform), platform)


def _current_project_scope():
    return _dataset_scope(get_session().dataset_path)


def _raise_storage_error(exc):
    code = (exc.code if exc.code in {"storage_busy", "legacy_training_root_conflict"} else
            "storage_unavailable" if exc.code == "storage_unavailable" else
            "snapshot_not_found" if exc.code == "project_not_found" else "unsafe_path")
    _raise_materialization_error(MaterializationError(code, "Trainer project storage cannot be opened safely."))


def create_split_plan(body: TrainerDatasetSplitPlanRequest, project_scope: str | None = Query(None)):
    try:
        return create_dataset_split_plan(body.snapshot_id, body.split.model_dump(), root=_project_training_root(project_scope))
    except StorageError as exc:
        _raise_storage_error(exc)
    except DatasetSplitPlanError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc
    except TrainerPathError:
        _raise_materialization_error(MaterializationError("unsafe_path", "Trainer storage is unsafe or unsupported."))
    except MaterializationError as exc:
        _raise_materialization_error(exc)


router.add_api_route("/dataset-split-plans", create_split_plan, methods=["POST"],
                     response_model=TrainerDatasetSplitPlanResponse, response_model_exclude_none=True,
                     route_class_override=_DatasetSplitPlanRoute)


def _raise_materialization_error(exc):
    codes = {
        "invalid_spec": 422, "unsupported_spec_schema": 422, "spec_digest_mismatch": 422,
        "no_dataset": 400, "source_member_missing": 409, "source_changed": 409,
        "approval_changed": 409, "class_map_changed": 409, "dataset_changed": 409,
        "snapshot_conflict": 409, "snapshot_corrupt": 409, "unsupported_materialization_schema": 422,
        "snapshot_not_found": 404, "snapshot_reclaimed": 409, "unsafe_path": 422,
        "storage_busy": 409, "legacy_training_root_conflict": 409,
        "storage_unavailable": 503,
        "snapshot_write_failed": 500, "snapshot_verification_failed": 500,
    }
    raise HTTPException(status_code=codes[exc.code], detail={"code": exc.code, "message": str(exc)}) from exc


@router.post("/snapshots", response_model=TrainerMaterializedSnapshotResponse, status_code=201)
def create_materialized_snapshot(body: TrainerMaterializationRequest, response: Response,
                                 project_scope: Annotated[str | None, Query(pattern=r"^[a-f0-9]{64}$")] = None,
                                 dataset_binding: Annotated[str | None, Query(pattern=r"^[a-f0-9]{64}$")] = None):
    try:
        spec = snapshot_spec_from_dict(body.spec.model_dump(exclude_none=True))
        session = get_session()
        from core.trainer.output_inventory import capture_session_binding
        if (project_scope is None) != (dataset_binding is None):
            raise MaterializationError("invalid_spec", "Project scope and dataset binding must be supplied together.")
        if project_scope is None:
            if session.dataset_path is None:
                raise MaterializationError("no_dataset", "No dataset loaded.")
            project = prepare_training_project(session.dataset_path)
            snapshot = materialize_snapshot(session, spec, project=project, publication_guard=dataset_export_lock)
        else:
            binding = capture_session_binding(session)
            if (binding is None or binding.binding != dataset_binding
                    or _dataset_scope(binding.dataset_root) != project_scope):
                raise MaterializationError("dataset_changed", "The active source context changed.")
            project = prepare_training_project(binding.dataset_root)
            snapshot = materialize_snapshot(session, spec, project=project,
                                            publication_guard=dataset_export_lock, expected_binding=dataset_binding)
        response.status_code = 200 if snapshot.reused else 201
        scope_header = "X-Crack-To-Label-Project-Scope"
        response.headers[scope_header] = project.scope_id
        # Cross-origin browser clients need the operational locator for offline reads.
        response.headers["Access-Control-Expose-Headers"] = scope_header
        return snapshot.response()
    except StorageError as exc:
        _raise_storage_error(exc)
    except InventoryError as exc:
        _raise_inventory_error(exc)
    except SnapshotSpecError as exc:
        code = ("unsupported_spec_schema" if exc.code in {"unknown_schema", "unknown_raw_identity_schema"}
                else "spec_digest_mismatch" if exc.code == "digest_mismatch" else "invalid_spec")
        _raise_materialization_error(MaterializationError(code, "The snapshot specification is invalid."))
    except MaterializationError as exc:
        _raise_materialization_error(exc)


@router.get("/snapshots/{snapshot_id}", response_model=TrainerMaterializedSnapshotResponse)
def get_materialized_snapshot(snapshot_id: str, project_scope: str | None = Query(None)):
    try:
        return load_materialized_snapshot(_project_training_root(project_scope), snapshot_id).response()
    except StorageError as exc:
        _raise_storage_error(exc)
    except TrainerPathError as exc:
        _raise_materialization_error(MaterializationError("unsafe_path", "Trainer storage is unsafe or unsupported."))
    except MaterializationError as exc:
        _raise_materialization_error(exc)


def _target(image_id: int, session=None):
    if session is None:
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


def _lifecycle_target(image_id, project_scope):
    if project_scope is None:
        session, path = _target(image_id)
        return _service_for(session), path
    session = get_session()
    try:
        with session._lock:
            if _dataset_scope(session.dataset_path) != project_scope:
                raise HTTPException(404, detail={"code": "project_not_found"})
            _, path = _target(image_id, session)
            return _service_for(session), path
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except StorageError as exc:
        _raise_storage_error(exc)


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


@router.get("/training-candidates", response_model=TrainerInventoryResponse)
def get_training_candidates(response: Response) -> TrainerInventoryResponse:
    """One verified metadata inventory for the candidate gallery and bulk selection.

    Thumbnails are fetched separately, and final snapshot creation still verifies
    the inventory token and selected approved membership.
    """
    try:
        inventory = build_inventory(get_session())
        result = TrainerInventoryResponse(**filter_and_page(
            inventory, page=1, page_size=max(1, len(inventory.items))))
        response.headers["Cache-Control"] = "no-store"
        return result
    except InventoryError as exc:
        _raise_inventory_error(exc)


def _candidate_scan_owner(request):
    owner = getattr(request.app.state, "training_candidate_scans", None)
    if owner is None:
        raise HTTPException(503, detail={"code": "scan_unavailable"})
    return owner


def _candidate_scope(session, scope):
    try:
        if _dataset_scope(session.dataset_path) != scope:
            raise HTTPException(404, detail={"code": "project_not_found"})
    except StorageError as exc:
        _raise_storage_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)


@router.post("/training-candidates/scans")
def start_candidate_scan(request: Request, response: Response,
                         project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"), force: bool = False):
    session = get_session()
    response.headers["Cache-Control"] = "no-store"
    try:
        with session._lock:
            _candidate_scope(session, project_scope)
            return _candidate_scan_owner(request).start(session, project_scope, force=force)
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.get("/training-candidates/scans/{scan_id}")
def read_candidate_scan(request: Request, response: Response, scan_id: str,
                        project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"),
                        after: int = Query(default=0, ge=0)):
    session = get_session()
    response.headers["Cache-Control"] = "no-store"
    try:
        with session._lock:
            _candidate_scope(session, project_scope)
            return _candidate_scan_owner(request).read(session, project_scope, scan_id, after)
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.delete("/training-candidates/scans/{scan_id}", status_code=204)
def cancel_candidate_scan(request: Request, scan_id: str,
                          project_scope: str = Query(pattern=r"^[a-f0-9]{64}$")):
    session = get_session()
    try:
        with session._lock:
            _candidate_scope(session, project_scope)
            _candidate_scan_owner(request).cancel(session, project_scope, scan_id)
        return Response(status_code=204)
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.post("/selected-snapshot-specifications", response_model=TrainerSnapshotSpecResponse)
def selected_snapshot_specification(body: TrainerSelectedSnapshotRequest):
    from core.trainer.snapshot_spec import create_selected_snapshot_spec
    from core.trainer.output_inventory import capture_session_binding
    session = get_session()
    try:
        with session._lock:
            _candidate_scope(session, body.project_scope)
            binding = capture_session_binding(session)
            if binding is None or binding.binding != body.dataset_binding:
                raise InventoryError("dataset_changed", "The active source context changed.")
        spec = create_selected_snapshot_spec(session, dataset_binding=body.dataset_binding,
                                            members=[item.model_dump() for item in body.members])
        return TrainerSnapshotSpecResponse(**spec.to_dict())
    except InventoryError as exc:
        _raise_inventory_error(exc)
    except SnapshotSpecError as exc:
        _raise_snapshot_spec_error(exc)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)


@router.post("/held-out-snapshots", response_model=TrainerMaterializedSnapshotResponse, status_code=201)
def freeze_held_out_snapshot(body: TrainerHeldOutSnapshotRequest, response: Response):
    from core.trainer.materialization import materialize_held_out_selection
    from core.trainer.output_inventory import capture_session_binding
    session = get_session()
    response.headers["Cache-Control"] = "no-store"
    try:
        with session._lock:
            _candidate_scope(session, body.project_scope)
            binding = capture_session_binding(session)
            if binding is None or binding.binding != body.dataset_binding:
                raise MaterializationError("dataset_changed", "The active source context changed.")
        project = prepare_training_project(binding.dataset_root)
        snapshot = materialize_held_out_selection(session, dataset_binding=body.dataset_binding,
            members=[member.model_dump() for member in body.members],
            project=project, publication_guard=dataset_export_lock)
        response.status_code = 200 if snapshot.reused else 201
        response.headers["X-Crack-To-Label-Project-Scope"] = project.scope_id
        response.headers["Access-Control-Expose-Headers"] = "X-Crack-To-Label-Project-Scope"
        return snapshot.response()
    except StorageError as exc:
        _raise_storage_error(exc)
    except InventoryError as exc:
        _raise_inventory_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)


@router.get("/images/{image_id}/thumbnail")
def trainer_thumbnail(image_id: int,
                      project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"),
                      stable_image_id: str = Query(pattern=r"^[a-f0-9]{64}$"),
                      size: int = Query(default=256, ge=16, le=512)):
    from core.trainer.readiness import content_record_key
    from core.trainer.output_identity import normalize_rel_path
    from ..services.training_thumbnails import thumbnail
    session = get_session()
    try:
        with session._lock:
            _candidate_scope(session, project_scope)
            _, path = _target(image_id, session)
            path = normalize_rel_path(path)
            if content_record_key(path) != stable_image_id:
                raise HTTPException(404, detail={"code": "image_not_found"})
            root, active = Path(session.dataset_path), session.app_state
        encoded = thumbnail(root, path, size)
        with session._lock:
            if (session.dataset_path is None or Path(session.dataset_path) != root
                    or session.app_state is not active or image_id >= len(session.images)
                    or normalize_rel_path(session.images[image_id]) != path):
                raise HTTPException(404, detail={"code": "image_not_found"})
        return Response(encoded, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except (OSError, RawOutputValidationError, ValueError):
        raise HTTPException(404, detail={"code": "preview_unavailable"})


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


@router.get("/held-out-candidates")
def get_held_out_candidates(response: Response, project_scope: str = Query(pattern=r"^[a-f0-9]{64}$")):
    from core.trainer.held_out import read_candidates
    from core.trainer.output_inventory import capture_session_binding
    session = get_session()
    response.headers["Cache-Control"] = "no-store"
    try:
        with session._lock:
            _candidate_scope(session, project_scope)
            binding = capture_session_binding(session)
        return read_candidates(session, binding)
    except InventoryError as exc:
        _raise_inventory_error(exc)


@router.post("/reviewed-approvals")
def approve_reviewed_outputs(body: TrainerReviewedApprovalRequest, response: Response):
    from ..services.training_review_approval import approve_reviewed
    from core.trainer.output_inventory import capture_session_binding
    session = get_session()
    response.headers["Cache-Control"] = "no-store"
    try:
        # The service revalidates the captured binding at publication.
        with session._lock:
            _candidate_scope(session, body.project_scope)
            binding = capture_session_binding(session)
        return approve_reviewed(session, binding, body.dataset_binding, body.members, purpose=body.purpose)
    except InventoryError as exc:
        _raise_inventory_error(exc)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)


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
    project_scope: Annotated[str | None, Query()] = None,
) -> TrainerLifecycleResponse:
    try:
        lifecycle, rel_path = _lifecycle_target(image_id, project_scope)
        status = lifecycle.adopt(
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
    project_scope: Annotated[str | None, Query()] = None,
) -> TrainerLifecycleResponse:
    try:
        lifecycle, rel_path = _lifecycle_target(image_id, project_scope)
        status = lifecycle.approve(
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
    project_scope: Annotated[str | None, Query()] = None,
) -> TrainerLifecycleResponse:
    try:
        lifecycle, rel_path = _lifecycle_target(image_id, project_scope)
        status = lifecycle.revoke(
            rel_path,
            expected_raw_identity=body.expected_raw_identity,
        )
        return _response(status)
    except (RawOutputValidationError, LifecycleError) as exc:
        _raise_lifecycle_error(exc)

from ..services.training_run_reads import project_run, read_artifacts, read_runs, validate as validate_run_read
from ..schemas import (TrainerProjectScopeResponse, TrainerRunCancelRequest, TrainerRunDetailResponse,
                       TrainerReclamationRequest, TrainerHistoryArchiveRequest, TrainerDiscardPreparationRequest,
                       TrainerHistoryDeletionRequest, TrainerHistoryDeletionConfirmRequest,
                       TrainerRunRecoveryResponse, TrainerRetryRequest, TrainerSubmissionRecoveryRequest,
                       TrainerLiveMonitorResponse,
                       TrainerEvaluationRequest, TrainerTensorEvaluationRequest, TrainerRunEventsResponse, TrainerRunListResponse, TrainerStartRequest)
from ..services.training_submissions import SubmissionError, capabilities


def _trainer_local_peer(request):
    if request.client is None or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, detail={"code": "local_request_required"})


def _trainer_scope():
    try:
        return _current_project_scope()
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except StorageError as exc:
        _raise_storage_error(exc)


def _submission_control(request, token, scope):
    _trainer_local_peer(request)
    owner = getattr(request.app.state, "training_submissions", None)
    if owner is None or not owner.validate_token(scope, token):
        raise HTTPException(403, detail={"code": "trainer_control_token_required"})
    return owner


@router.get("/context")
def get_training_context(request: Request, response: Response):
    """Project authority is independent of advisory compute discovery."""
    _trainer_local_peer(request)
    scope = _trainer_scope()
    owner = getattr(request.app.state, "training_submissions", None)
    if owner is None:
        raise HTTPException(503, detail={"code": "trainer_unavailable"})
    response.headers["Cache-Control"] = "no-store"
    return {"project_scope": scope, "control_token": owner.token(scope), "history_version": 1,
            "linked_evaluations_version": 1, "evaluation_status_version": 1, "compute_labels_version": 1, "artifact_cleanup_version": 1}


@router.get("/compute-labels")
def get_compute_labels(request: Request, response: Response, project_scope: str = Query(...),
                       x_trainer_control: str = Header(default="")):
    from ..services.training_submissions import compute_labels
    validate_run_read(project_scope)
    _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    devices = compute_labels()
    if _trainer_scope() != project_scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    return {"project_scope": project_scope, "devices": devices}


@router.get("/evaluation-status")
def get_evaluation_status(request: Request, response: Response, project_scope: str = Query(...),
                          source_run_id: str | None = Query(None), x_trainer_control: str = Header(default="")):
    validate_run_read(project_scope, run_id=source_run_id)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    activity = owner.evaluation_activity(project_scope, source_run_id)
    return {"project_scope": project_scope, "evaluation_pending": activity is not None, "evaluation": activity}


@router.get("/capabilities")
def get_training_capabilities(request: Request, response: Response, checkpoint_reference: str | None = Query(
        None, pattern=r"^managed:[0-9a-f]{32}\.(pt|pth)$")):
    _trainer_local_peer(request)
    scope = _trainer_scope()
    owner = getattr(request.app.state, "training_submissions", None)
    if owner is None:
        raise HTTPException(503, detail={"code": "trainer_unavailable"})
    response.headers["Cache-Control"] = "no-store"
    return {"project_scope": scope, "control_token": owner.token(scope),
            "candidate_scan_version": 1 if getattr(request.app.state, "training_candidate_scans", None) is not None else None,
            "reviewed_approval_version": 1,
            "held_out_evaluation_version": 1,
            "held_out_approval_batch_limit": 95,
            "held_out_freeze_version": 1,
            "evaluation_geometry_version": 1,
            "shape_evaluation_version": 1,
            "partition_planner_version": 1,
            **capabilities(checkpoint_reference)}


@router.post("/checkpoints/acquire")
def acquire_training_checkpoint(request: Request, response: Response,
                                project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"),
                                model: str = Query(max_length=64, pattern=r"^[a-z0-9-]+[.]pt$"),
                                x_trainer_control: str = Header(default="")):
    from core.models.weights import get_weights_dir
    from core.storage import StorageError
    from ..services import training_checkpoint_acquisition as acquisition

    _submission_control(request, x_trainer_control, project_scope)
    if _trainer_scope() != project_scope:
        raise HTTPException(404, detail={"code": "project_not_found"})
    try:
        # Validate the catalog target before initializing persistent storage.
        if model not in acquisition.CHECKPOINTS:
            raise acquisition.AcquisitionError("checkpoint_model_unsupported")
        managed_root = managed_weights_root(create=True)
        reference = acquisition.acquire(model, weights_root=get_weights_dir(),
            managed_root=managed_root)
    except acquisition.AcquisitionError as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc
    except (OSError, StorageError) as exc:
        raise HTTPException(409, detail={"code": "checkpoint_storage_unavailable"}) from exc
    if _trainer_scope() != project_scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    response.headers["Cache-Control"] = "no-store"
    return {"project_scope": project_scope, "model": model, "reference": reference}


@router.post("/evaluations", status_code=202)
def submit_evaluation(body: TrainerEvaluationRequest | TrainerTensorEvaluationRequest, request: Request,
                      x_trainer_control: str = Header(default="")):
    return _submit_provider_job(body, request, x_trainer_control)


@router.post("/submissions", status_code=202)
def submit_training(body: TrainerStartRequest, request: Request, x_trainer_control: str = Header(default="")):
    return _submit_provider_job(body, request, x_trainer_control)


@router.post("/runs/{run_id}/retry", status_code=202)
def retry_training(run_id: str, body: TrainerRetryRequest, request: Request,
                   x_trainer_control: str = Header(default="")):
    """Create a linked attempt from the original initialization checkpoint."""
    if run_id != body.source_run_id:
        raise HTTPException(422, detail={"code": "invalid_run_query"})
    return _submit_provider_job(body, request, x_trainer_control)


def _submission_project(scope, *, allow_unregistered=False):
    if _trainer_scope() != scope:
        raise HTTPException(404, detail={"code": "project_not_found"})
    root = storage_paths.resolve_application_root()
    if allow_unregistered and storage_paths.inspect_path(root) is None:
        return None
    application = ApplicationStorage.open(root_override=root)
    try:
        return application.open_project(scope)
    except StorageError as exc:
        # A first-use history read must not create storage. Existing incomplete
        # or unsafe storage is not equivalent to an unregistered project.
        if allow_unregistered and exc.code == "project_not_found":
            return None
        raise


def _storage_resource_call(request, response, scope, token, operation, *args, allow_unregistered=False):
    from core.trainer.model_lake import ModelLakeError
    from core.trainer.provider_dataset_publication import PublicationError
    from core.trainer.storage_resources import StorageResourceError
    from core.trainer.training_run import TrainingRunError

    validate_run_read(scope)
    _submission_control(request, token, scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return operation(_submission_project(scope, allow_unregistered=allow_unregistered), *args)
    except StorageError as exc:
        _raise_storage_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except (StorageResourceError, PublicationError, TrainingRunError, ModelLakeError, OSError) as exc:
        raise HTTPException(409, detail={"code": getattr(exc, "code", "storage_unavailable")}) from exc


def _partition_call(request, response, scope, token, operation, *, optional=False, freeze=False):
    from ..services import training_partition_planner as planner
    from core.trainer.partition_planning import PartitionError
    from core.trainer.training_run import TrainingRunError
    owner = _submission_control(request, token, scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(scope, allow_unregistered=optional)
        if freeze:
            # Prevent freezing reservations while this application is actively
            # preparing/executing a model. The actual admission guard also
            # rechecks immutable partitions before creating a new run.
            with owner._lock:
                if owner._active_key() is not None:
                    raise PartitionError("partition_busy", "Finish the active Trainer job before freezing a partition.")
                return operation(planner, project)
        return operation(planner, project)
    except PartitionError as exc:
        raise HTTPException(404 if exc.code=="partition_not_found" else 409 if exc.code in
                            ("partition_stale","partition_busy","partition_membership_conflict","partition_corrupt") else 422,
                            detail={"code":exc.code,"message":str(exc)}) from exc
    except StorageError as exc:
        _raise_storage_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except (TrainerPathError, TrainingRunError):
        raise HTTPException(409, detail={"code":"partition_corrupt","message":"Partition storage could not be verified safely."})


@router.get("/partitions")
def list_partitions(request: Request, response: Response, project_scope: str=Query(pattern=r"^[a-f0-9]{64}$"),
                    x_trainer_control: str=Header(default="")):
    return _partition_call(request,response,project_scope,x_trainer_control,
        lambda planner,project: planner.listing(project,project_scope),optional=True)


@router.post("/partitions/analyze")
def analyze_partition(body: TrainerPartitionAnalysisRequest, request: Request, response: Response,
                      project_scope: str=Query(pattern=r"^[a-f0-9]{64}$"), x_trainer_control: str=Header(default="")):
    data=body.model_dump()
    review={key:data[key] for key in ("merges","dismissed","manual_roles","manual_groups")}
    return _partition_call(request,response,project_scope,x_trainer_control,
        lambda planner,project: planner.analyze(project,body.snapshot_id,body.settings,review))


@router.post("/partitions/freeze", status_code=201)
def freeze_partition(body: TrainerPartitionFreezeRequest, request: Request, response: Response,
                     project_scope: str=Query(pattern=r"^[a-f0-9]{64}$"), x_trainer_control: str=Header(default="")):
    return _partition_call(request,response,project_scope,x_trainer_control,
        lambda planner,project: planner.freeze(project,body.analysis_id,body.review_confirmed),freeze=True)


@router.get("/partitions/analysis/{analysis_id}/preview/{member_id}")
def partition_preview(analysis_id: str, member_id: str, request: Request, response: Response,
                      project_scope: str=Query(pattern=r"^[a-f0-9]{64}$"), x_trainer_control: str=Header(default="")):
    value=_partition_call(request,response,project_scope,x_trainer_control,
        lambda planner,project: planner.thumbnail(project,analysis_id,member_id))
    return Response(content=value,media_type="image/jpeg",headers={"Cache-Control":"no-store"})


@router.get("/partitions/{partition_id}")
def get_partition(partition_id: str, request: Request, response: Response,
                  project_scope: str=Query(pattern=r"^[a-f0-9]{64}$"), x_trainer_control: str=Header(default="")):
    return _partition_call(request,response,project_scope,x_trainer_control,
        lambda planner,project: planner.get_plan(project,partition_id))


@router.get("/adaptation-sources")
def list_adaptation_sources(request: Request, response: Response,
                            project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"),
                            x_trainer_control: str = Header(default="")):
    from core.trainer import partition_store
    from core.storage.paths import directory_identity

    def listing(project):
        app = ApplicationStorage.open()
        catalog, unavailable = [], []
        for path in sorted((app.root / "projects" / "v1").iterdir()):
            if len(path.name) != 64 or any(c not in "0123456789abcdef" for c in path.name):
                continue
            try:
                source = app.open_project(path.name)
                directory_identity(source.project_root)
                plans = partition_store.list_plans(source)
            except (StorageError, ValueError, OSError):
                unavailable.append(path.name)
                continue
            for partition in plans:
                catalog.append({"scope": source.scope_id, "dataset": source.project_root.name,
                                "partition_id": partition["partition_id"], "counts": partition["proposal"]["counts"]})
        return {"project_scope": project.scope_id, "sources": catalog, "unavailable_scopes": unavailable}

    return _partition_call(request, response, project_scope, x_trainer_control, lambda _, project: listing(project))


@router.post("/adaptation-compositions")
def create_adaptation_composition(body: TrainerCompositionRequest, request: Request, response: Response,
                                  project_scope: str = Query(pattern=r"^[a-f0-9]{64}$"),
                                  x_trainer_control: str = Header(default="")):
    from core.trainer.adaptation import compose
    from core.trainer.dataset_composition import CompositionError
    from core.trainer.model_lake import ModelLakeError
    from ..services.annotation_feedback import read_state

    def prepare(_, project):
        try:
            return compose(ApplicationStorage.open(), project, **body.model_dump(),
                           state_reader=read_state, dataset_guard=dataset_export_lock)
        except CompositionError as exc:
            raise HTTPException(409, detail={"code": "composition_conflict", "message": str(exc)}) from exc
        except ModelLakeError as exc:
            raise HTTPException(409, detail={"code": exc.code, "message": "The registered parent could not be verified."}) from exc
        except (OSError, ValueError) as exc:
            if isinstance(exc, (StorageError, MaterializationError, TrainerPathError)):
                raise
            raise HTTPException(409, detail={"code": "composition_unavailable",
                                            "message": "Source evidence or snapshot publication could not be verified."}) from exc

    return _partition_call(request, response, project_scope, x_trainer_control, prepare, freeze=True)


@router.get("/storage")
def read_training_storage(request: Request, response: Response, project_scope: str = Query(...),
                          x_trainer_control: str = Header(default="")):
    from core.trainer.storage_resources import empty_inventory, inventory

    return _storage_resource_call(request, response, project_scope, x_trainer_control,
        lambda project: inventory(project) if project is not None else
            empty_inventory(project_scope, storage_paths.resolve_application_root()),
        allow_unregistered=True)


@router.get("/snapshot-library/{snapshot_id}")
def inspect_training_snapshot(snapshot_id: str, request: Request, response: Response,
                              project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.storage_resources import snapshot_details

    return _storage_resource_call(request, response, project_scope, x_trainer_control, snapshot_details, snapshot_id)


@router.get("/evaluation-geometry")
def check_evaluation_geometry(request: Request, response: Response, project_scope: str = Query(...),
                              source_run_id: str = Query(...), snapshot_id: str = Query(..., pattern=r"^[0-9a-f]{64}$"),
                              x_trainer_control: str = Header(default="")):
    from core.trainer.training_run_store import TrainingRunStore
    from core.trainer.training_plan import training_plan_from_dict
    from core.trainer.training_history_archive import assert_retained, HistoryArchiveError
    from core.trainer import training_run as domain
    from models.ultralytics.train.dataset_preparation import inspect_evaluation_geometry

    validate_run_read(project_scope, run_id=source_run_id)

    def inspect(project):
        store = TrainingRunStore.open(project=project)
        source = store.get(source_run_id).to_dict()
        if source["state"] != "SUCCEEDED" or source["execution_kind"] != domain.PROVIDER_KIND or source.get("evaluation"):
            domain._fail("run_not_found")
        assert_retained(store, run_id=source_run_id)
        value = inspect_evaluation_geometry(training_plan_from_dict(source["plan"]), project=project,
                                            snapshot_id=snapshot_id)
        assert_retained(store, run_id=source_run_id)
        return {**value, "source_run_id": source_run_id}

    try:
        return _storage_resource_call(request, response, project_scope, x_trainer_control, inspect)
    except HistoryArchiveError as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


@router.get("/storage/publications/{publication_id}/reclaim")
def preview_training_reclamation(publication_id: str, request: Request, response: Response,
                                 project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.storage_reclamation import preview

    return _storage_resource_call(request, response, project_scope, x_trainer_control, preview, publication_id)


@router.post("/storage/publications/{publication_id}/reclaim")
def confirm_training_reclamation(publication_id: str, body: TrainerReclamationRequest, request: Request,
                                 response: Response, x_trainer_control: str = Header(default="")):
    from core.trainer.storage_reclamation import confirm
    return _storage_resource_call(request, response, body.project_scope, x_trainer_control,
                                  _apply_reclamation, confirm, publication_id, body.preview_token)


def _apply_reclamation(project, confirm, resource_id, preview_token):
    from ..services.annotation_loading import LOAD_SLOT

    if not LOAD_SLOT.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_loading"})
    try:
        return confirm(project, resource_id, preview_token)
    finally:
        LOAD_SLOT.release()


@router.get("/storage/snapshots/{snapshot_id}/reclaim")
def preview_snapshot_reclamation(snapshot_id: str, request: Request, response: Response,
                                 project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.snapshot_reclamation import preview

    return _storage_resource_call(request, response, project_scope, x_trainer_control, preview, snapshot_id)


@router.post("/storage/snapshots/{snapshot_id}/reclaim")
def confirm_snapshot_reclamation(snapshot_id: str, body: TrainerReclamationRequest, request: Request,
                                 response: Response, x_trainer_control: str = Header(default="")):
    from core.trainer.snapshot_reclamation import confirm
    return _storage_resource_call(request, response, body.project_scope, x_trainer_control,
                                  _apply_reclamation, confirm, snapshot_id, body.preview_token)


@router.get("/storage/workspaces/{run_id}/reclaim")
def preview_workspace_reclamation(run_id: str, request: Request, response: Response,
                                  project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.training_workspace_reclamation import preview

    return _storage_resource_call(request, response, project_scope, x_trainer_control, preview, run_id)


@router.post("/storage/workspaces/{run_id}/reclaim")
def confirm_workspace_reclamation(run_id: str, body: TrainerReclamationRequest, request: Request,
                                  response: Response, x_trainer_control: str = Header(default="")):
    from core.trainer.training_workspace_reclamation import confirm

    return _storage_resource_call(request, response, body.project_scope, x_trainer_control,
                                  _apply_reclamation, confirm, run_id, body.preview_token)


def _raise_admission_error(exc):
    """Refuse on an unverified registry; its cause stays in the local log."""
    logger.warning("Trainer admission refused: %s", exc.code, exc_info=exc)
    raise HTTPException(409, detail={"code": exc.code}) from exc


def _submit_provider_job(body, request, x_trainer_control):
    from core.trainer.model_lake import ModelLakeError
    from core.trainer.storage_resources import StorageResourceError
    from core.trainer.training_run import TrainingRunError

    owner = _submission_control(request, x_trainer_control, body.project_scope)
    try:
        project = _submission_project(body.project_scope)
        return owner.submit(project, body)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (ModelLakeError, StorageResourceError) as exc:
        _raise_admission_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


@router.get("/submissions")
def list_training_submissions(request: Request, response: Response, project_scope: str = Query(...),
                              after_submission_id: str | None = Query(None), limit: str = Query("12"),
                              history: bool = Query(False), x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError

    size, _ = validate_run_read(project_scope, cursor=after_submission_id, limit=limit)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(project_scope, allow_unregistered=True)
        if project is None:
            return {"project_scope": project_scope, "items": [], "next_after_submission_id": None}
        return {"project_scope": project_scope,
                **owner.list(project, after=after_submission_id, limit=size, history=history)}
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


@router.get("/history")
def get_training_history(request: Request, response: Response, project_scope: str = Query(...),
                         after_run_id: str | None = Query(None), after_submission_id: str | None = Query(None),
                         run_limit: str = Query("25"), submission_limit: str = Query("12"),
                         include_run_id: str | None = Query(None), x_trainer_control: str = Header(default="")):
    from ..services.training_history_reads import read_history
    from core.trainer.training_history_archive import HistoryArchiveError
    from core.trainer.training_run import TrainingRunError

    run_size, _ = validate_run_read(project_scope, run_id=include_run_id, cursor=after_run_id, limit=run_limit)
    receipt_size, _ = validate_run_read(project_scope, cursor=after_submission_id, limit=submission_limit)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(project_scope, allow_unregistered=True)
        return read_history(project, project_scope, owner, after_run_id=after_run_id,
                            after_submission_id=after_submission_id, run_limit=run_size,
                            submission_limit=receipt_size, include_run_id=include_run_id)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError, HistoryArchiveError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


@router.get("/history-archive")
def read_history_archive(request: Request, response: Response, project_scope: str = Query(...),
                         x_trainer_control: str = Header(default="")):
    from core.trainer import training_history_archive
    from core.trainer.training_run import TrainingRunError

    validate_run_read(project_scope)
    _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(project_scope, allow_unregistered=True)
        if project is None:
            return {"project_scope": project_scope, "revision": 0, "entries": []}
        return training_history_archive.snapshot(project)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (TrainingRunError, training_history_archive.HistoryArchiveError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc
    except OSError as exc:
        raise HTTPException(409, detail={"code": "history_archive_unavailable"}) from exc


@router.post("/history-archive")
def update_history_archive(body: TrainerHistoryArchiveRequest, request: Request, response: Response,
                           x_trainer_control: str = Header(default="")):
    from core.trainer import training_history_archive
    from core.trainer.training_run import TrainingRunError

    _submission_control(request, x_trainer_control, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return training_history_archive.apply(_submission_project(body.project_scope),
            expected_revision=body.expected_revision, operation=body.operation,
            entries=[entry.model_dump(mode="json") for entry in body.entries])
    except StorageError as exc:
        _raise_storage_error(exc)
    except (TrainingRunError, training_history_archive.HistoryArchiveError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc
    except OSError as exc:
        raise HTTPException(409, detail={"code": "history_archive_unavailable"}) from exc


def _history_deletion(body, request, response, token, *, confirm, clear_artifacts=False):
    from core.trainer import training_history_deletion as deletion, training_history_archive as archive
    from core.trainer import provider_dataset_publication as publications
    if clear_artifacts:
        from core.trainer import training_artifact_cleanup as deletion
    from core.trainer.training_run import TrainingRunError
    from core.trainer.storage_resources import StorageResourceError
    from core.trainer.model_lake import ModelLakeError

    owner = _submission_control(request, token, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(body.project_scope)
        values = {"expected_revision": body.expected_revision,
                  "entries": [entry.model_dump(mode="json") for entry in body.entries]}
        if confirm:
            with owner._lock:
                if owner._active_key() is not None or owner._uncertain or owner._closed:
                    raise SubmissionError("trainer_busy")
                return deletion.confirm(project, **values, preview_token=body.preview_token)
        return deletion.preview(project, **values)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError, StorageResourceError, ModelLakeError,
            archive.HistoryArchiveError, publications.PublicationError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc
    except OSError as exc:
        raise HTTPException(409, detail={"code": "history_deletion_interrupted"}) from exc


@router.post("/artifact-cleanup/preview")
def preview_artifact_cleanup(body: TrainerHistoryDeletionRequest, request: Request,
                             response: Response, x_trainer_control: str = Header(default="")):
    return _history_deletion(body, request, response, x_trainer_control, confirm=False, clear_artifacts=True)


@router.post("/artifact-cleanup/confirm")
def confirm_artifact_cleanup(body: TrainerHistoryDeletionConfirmRequest, request: Request,
                             response: Response, x_trainer_control: str = Header(default="")):
    return _history_deletion(body, request, response, x_trainer_control, confirm=True, clear_artifacts=True)


@router.post("/history-deletion/preview")
def preview_history_deletion(body: TrainerHistoryDeletionRequest, request: Request,
                             response: Response, x_trainer_control: str = Header(default="")):
    return _history_deletion(body, request, response, x_trainer_control, confirm=False)


@router.post("/history-deletion/confirm")
def confirm_history_deletion(body: TrainerHistoryDeletionConfirmRequest, request: Request,
                             response: Response, x_trainer_control: str = Header(default="")):
    return _history_deletion(body, request, response, x_trainer_control, confirm=True)


@router.post("/submissions/{submission_id}/discard")
def discard_training_preparation(submission_id: str, body: TrainerDiscardPreparationRequest,
                                 request: Request, response: Response, x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError

    validate_run_read(body.project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.discard_preparation(_submission_project(body.project_scope), submission_id,
            expected_revision=body.expected_revision, expected_updated_at=body.expected_updated_at,
            expected_status=body.expected_status)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.post("/submissions/{submission_id}/abandon")
def acknowledge_abandoned_training_submission(submission_id: str, body: TrainerSubmissionRecoveryRequest,
                                              request: Request, response: Response,
                                              x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError

    validate_run_read(body.project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.abandon(_submission_project(body.project_scope), submission_id,
                             expected_revision=body.expected_revision,
                             expected_run_revision=body.expected_run_revision)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.post("/submissions/{submission_id}/resume-preparation", status_code=202)
@router.post("/submissions/{submission_id}/launch-prepared", status_code=202)
def continue_training_preparation(submission_id: str, body: TrainerRunCancelRequest,
                                  request: Request, response: Response,
                                  x_trainer_control: str = Header(default="")):
    from core.trainer.model_lake import ModelLakeError
    from core.trainer.storage_resources import StorageResourceError
    from core.trainer.training_run import TrainingRunError

    validate_run_read(body.project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.continue_preparation(_submission_project(body.project_scope), submission_id,
                                          expected_revision=body.expected_revision,
                                          launch=request.url.path.endswith("/launch-prepared"))
    except StorageError as exc:
        _raise_storage_error(exc)
    except (ModelLakeError, StorageResourceError) as exc:
        _raise_admission_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.get("/submissions/{submission_id}/configuration")
def get_saved_training_configuration(submission_id: str, request: Request, response: Response,
                                     project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError
    validate_run_read(project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.configuration(_submission_project(project_scope), submission_id)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.post("/submissions/{submission_id}/retry-preparation", status_code=202)
def retry_failed_training_preparation(submission_id: str, body: TrainerRunCancelRequest,
                                     request: Request, response: Response,
                                     x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError
    validate_run_read(body.project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, body.project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.retry_preparation(_submission_project(body.project_scope), submission_id,
                                       expected_revision=body.expected_revision)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.get("/submissions/{submission_id}")
@router.post("/submissions/{submission_id}/cancel")
def get_training_submission(submission_id: str, request: Request, response: Response, project_scope: str = Query(...),
                            x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError

    validate_run_read(project_scope, submission_id)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return owner.get(_submission_project(project_scope), submission_id, cancel=request.method == "POST")
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(404 if exc.code == "submission_not_found" else 409, detail={"code": exc.code}) from exc


@router.get("/current-project", response_model=TrainerProjectScopeResponse)
def get_current_training_project(response: Response):
    try:
        scope = _current_project_scope()
        root = storage_paths.resolve_application_root()
        if storage_paths.inspect_path(root) is None:
            raise MaterializationError("snapshot_not_found", "Trainer project history was not found.")
        project = ApplicationStorage.open(root_override=root).open_project(scope)
    except StorageError as exc:
        _raise_storage_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    response.headers["Cache-Control"] = "no-store"
    return {"project_scope": project.scope_id}


@router.get("/runs", response_model=TrainerRunListResponse)
def list_training_runs(project_scope: str = Query(...), after_run_id: str | None = Query(None),
                       limit: str = Query("100"), order: Literal["id", "recent"] = Query("id")):
    return read_runs(project_scope, cursor=after_run_id, limit=limit, recent=order == "recent")


@router.get("/model-library")
def list_model_library(request: Request, response: Response, project_scope: str = Query(...),
                       after_run_id: str | None = Query(None), limit: str = Query("8"),
                       summary: bool = Query(False), backfill: bool = Query(False),
                       x_trainer_control: str = Header(default="")):
    from ..services.training_model_library import read_page

    _trainer_local_peer(request)
    response.headers["Cache-Control"] = "no-store"
    if summary:
        owner = _submission_control(request, x_trainer_control, project_scope)
        pending = owner.evaluation_pending(project_scope)
        try:
            project = _submission_project(project_scope, allow_unregistered=True)
        except StorageError as exc:
            _raise_storage_error(exc)
        if project is None:
            raise HTTPException(404, detail={"code": "run_not_found"})
        value = read_page(project_scope, after_run_id, limit, project=project, summary=True, backfill=backfill,
                          include_validation=True)
        return {**value, "evaluation_pending": pending or owner.evaluation_pending(project_scope)}
    return read_page(project_scope, after_run_id, limit)

@router.get("/runs/{run_id}/resume-options")
@router.get("/runs/{run_id}/lineage")
def read_training_continuation(run_id: str, request: Request, response: Response,
                               project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from ..services.training_resume_reads import read_options, read_lineage
    from core.trainer.training_run import TrainingRunError
    from core.trainer.training_history_archive import HistoryArchiveError
    from core.trainer.partition_planning import PartitionError

    validate_run_read(project_scope, run_id=run_id)
    _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(project_scope)
        read = read_lineage if request.url.path.endswith("/lineage") else read_options
        return read(project, run_id)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (TrainingRunError, HistoryArchiveError, PartitionError, OSError) as exc:
        raise HTTPException(409, detail={"code": getattr(exc, "code", "provider_preflight_failed")}) from exc


@router.get("/runs/{run_id}/result-view")
def get_result_view(run_id: str, request: Request, response: Response, project_scope: str = Query(...),
                    full: bool = Query(False), x_trainer_control: str = Header(default="")):
    from ..services.training_result_reads import read_view

    validate_run_read(project_scope, run_id=run_id)
    _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        project = _submission_project(project_scope)
        return read_view(project, run_id, full=full)
    except StorageError as exc:
        _raise_storage_error(exc)


@router.get("/test-evaluations")
def list_test_evaluations(request: Request, response: Response, project_scope: str = Query(...),
                          after_run_id: str | None = Query(None), limit: str = Query("25"),
                          source_run_id: str | None = Query(None), backfill: bool = Query(False),
                          include_validation: bool = Query(False), x_trainer_control: str = Header(default="")):
    from ..services.training_test_comparison import read_page
    response.headers["Cache-Control"] = "no-store"
    if source_run_id is None:
        return read_page(project_scope, after_run_id, limit)
    from ..services.training_model_library import read_page as read_library

    validate_run_read(project_scope, run_id=source_run_id, cursor=after_run_id, limit=limit)
    owner = _submission_control(request, x_trainer_control, project_scope)
    pending = owner.evaluation_pending(project_scope, source_run_id)
    try:
        project = _submission_project(project_scope)
    except StorageError as exc:
        _raise_storage_error(exc)
    value = read_library(project_scope, after_run_id, limit, project=project, summary=True,
                         backfill=backfill, source_run_id=source_run_id, include_validation=include_validation)
    return {"project_scope": project_scope, "items": value["test_results"],
            **({"validation_items": value["validation_results"]} if include_validation else {}),
            "unavailable": value["unavailable_tests"], "next_after_run_id": value["next_after_run_id"],
            "pending_summaries": value["pending_summaries"],
            "evaluation_pending": pending or owner.evaluation_pending(project_scope, source_run_id)}


@router.get("/runs/{run_id}", response_model=TrainerRunDetailResponse)
def get_training_run(run_id: str, project_scope: str = Query(...)):
    return read_runs(project_scope, run_id=run_id)


@router.get("/runs/{run_id}/live", response_model=TrainerLiveMonitorResponse)
def get_training_live_monitor(run_id: str, request: Request, response: Response, project_scope: str = Query(...)):
    from ..services.training_run_reads import read_live_monitor

    _trainer_local_peer(request)
    response.headers["Cache-Control"] = "no-store"
    return read_live_monitor(project_scope, run_id)


@router.get("/runs/{run_id}/artifacts")
def get_training_artifacts(run_id: str, project_scope: str = Query(...)):
    return read_artifacts(project_scope, run_id)


@router.get("/runs/{run_id}/results")
def get_training_results(run_id: str, request: Request, response: Response, project_scope: str = Query(...),
                         format: Literal["json", "csv"] = Query("json")):
    from ..services.training_run_reads import export_results, read_results

    _trainer_local_peer(request)
    value = read_results(project_scope, run_id)
    response.headers["Cache-Control"] = "no-store"
    if format == "csv":
        return Response(export_results(value), media_type="text/csv", headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="trainer-{run_id}.csv"',
        })
    return value


@router.get("/runs/{run_id}/comparison")
def compare_trainer_results(run_id: str, request: Request, response: Response,
                            other_run_id: str = Query(...), project_scope: str = Query(...)):
    from core.trainer.evaluation import comparison
    from ..services.training_run_reads import read_results

    _trainer_local_peer(request)
    left = read_results(project_scope, run_id)
    right = read_results(project_scope, other_run_id)
    response.headers["Cache-Control"] = "no-store"
    return {**comparison(left, right), "other": right}


@router.post("/runs/{run_id}/cancel", response_model=TrainerRunDetailResponse)
def request_training_run_cancellation(run_id: str, body: TrainerRunCancelRequest, request: Request):
    return _run_control(run_id, body, request)


@router.post("/runs/{run_id}/reconcile", response_model=TrainerRunRecoveryResponse)
def inspect_training_run_recovery(run_id: str, body: TrainerRunCancelRequest, request: Request,
                                  response: Response):
    response.headers["Cache-Control"] = "no-store"
    return _run_control(run_id, body, request, inspect_recovery=True)


def _run_control(run_id, body, request, *, inspect_recovery=False):
    from core.trainer import training_run as domain
    from core.trainer.training_run_store import TrainingRunStore
    from core.trainer.training_supervisor import TrainingRunSupervisor

    _trainer_local_peer(request)
    scope = body.project_scope
    validate_run_read(scope, run_id)
    try:
        if _current_project_scope() != scope:
            raise HTTPException(404, detail={"code": "run_not_found"})
        project = ApplicationStorage.open(root_override=storage_paths.resolve_application_root()).open_project(scope)
        store = TrainingRunStore.open(project=project, writable=True)
        run = store.get(run_id)
        if run.to_dict()["execution_kind"] != domain.PROVIDER_KIND:
            raise HTTPException(404, detail={"code": "run_not_found"})
        controller = TrainingRunSupervisor(store)
        if inspect_recovery:
            assessment = controller.reconcile(run_id, expected_revision=body.expected_revision)
            return {"project_scope": scope, "run_id": run_id, "revision": assessment.run.revision,
                    "status": assessment.status, "code": assessment.code,
                    "requires_intervention": assessment.requires_intervention}
        if run.state not in ("CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED"):
            raise HTTPException(409, detail={"code": "run_not_cancellable"})
        cancelled = controller.cancel(run_id, expected_revision=body.expected_revision)
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except StorageError as exc:
        _raise_storage_error(exc)
    except domain.TrainingRunError as exc:
        if exc.code in ("run_not_found", "run_store_not_found"):
            raise HTTPException(404, detail={"code": "run_not_found"}) from exc
        if exc.code == "run_store_unavailable":
            raise HTTPException(503, detail={"code": "run_storage_unavailable"}) from exc
        raise HTTPException(409, detail={"code": "run_control_conflict"}) from exc
    return {"project_scope": scope, "run": project_run(cancelled)}


@router.get("/runs/{run_id}/events", response_model=TrainerRunEventsResponse)
def get_training_run_events(run_id: str, project_scope: str = Query(...),
                           after_sequence: str = Query("0"), limit: str = Query("100")):
    return read_runs(project_scope, run_id=run_id, sequence=after_sequence, limit=limit, events=True)

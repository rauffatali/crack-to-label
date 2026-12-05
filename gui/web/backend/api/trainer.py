"""Per-image app-output adoption and approval endpoints."""

from __future__ import annotations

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
    TrainerLifecycleResponse,
    TrainerInventoryResponse,
    TrainerSelectionRequest,
    TrainerSelectionResponse,
    TrainerSnapshotSpecRequest,
    TrainerSnapshotSpecResponse,
    TrainerMaterializationRequest,
    TrainerMaterializedSnapshotResponse,
    TrainerDatasetSplitPlanRequest,
    TrainerDatasetSplitPlanResponse,
    TrainerCheckpointIdentityRequest,
    TrainerCheckpointIdentityResponse,
)
from ..session import get_session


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
        root = managed_weights_root(Path(__file__).resolve().parents[4])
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
        "snapshot_not_found": 404, "unsafe_path": 422,
        "storage_busy": 409, "legacy_training_root_conflict": 409,
        "storage_unavailable": 503,
        "snapshot_write_failed": 500, "snapshot_verification_failed": 500,
    }
    raise HTTPException(status_code=codes[exc.code], detail={"code": exc.code, "message": str(exc)}) from exc


@router.post("/snapshots", response_model=TrainerMaterializedSnapshotResponse, status_code=201)
def create_materialized_snapshot(body: TrainerMaterializationRequest, response: Response):
    try:
        spec = snapshot_spec_from_dict(body.spec.model_dump(exclude_none=True))
        session = get_session()
        if session.dataset_path is None:
            raise MaterializationError("no_dataset", "No dataset loaded.")
        project = prepare_training_project(session.dataset_path)
        snapshot = materialize_snapshot(session, spec, project=project, publication_guard=dataset_export_lock)
        response.status_code = 200 if snapshot.reused else 201
        scope_header = "X-Crack-To-Label-Project-Scope"
        response.headers[scope_header] = project.scope_id
        # Cross-origin browser clients need the operational locator for offline reads.
        response.headers["Access-Control-Expose-Headers"] = scope_header
        return snapshot.response()
    except StorageError as exc:
        _raise_storage_error(exc)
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

from ..services.training_run_reads import project_run, read_artifacts, read_runs, validate as validate_run_read
from ..schemas import (TrainerProjectScopeResponse, TrainerRunCancelRequest, TrainerRunDetailResponse,
                       TrainerReclamationRequest,
                       TrainerRunRecoveryResponse, TrainerRetryRequest, TrainerSubmissionRecoveryRequest,
                       TrainerEvaluationRequest, TrainerRunEventsResponse, TrainerRunListResponse, TrainerStartRequest)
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


@router.get("/capabilities")
def get_training_capabilities(request: Request, response: Response, checkpoint_reference: str | None = Query(
        None, pattern=r"^managed:[0-9a-f]{32}\.(pt|pth)$")):
    _trainer_local_peer(request)
    scope = _trainer_scope()
    owner = getattr(request.app.state, "training_submissions", None)
    if owner is None:
        raise HTTPException(503, detail={"code": "trainer_unavailable"})
    response.headers["Cache-Control"] = "no-store"
    return {"project_scope": scope, "control_token": owner.token(scope), **capabilities(checkpoint_reference)}


@router.post("/evaluations", status_code=202)
def submit_evaluation(body: TrainerEvaluationRequest, request: Request,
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


def _submission_project(scope):
    if _trainer_scope() != scope:
        raise HTTPException(404, detail={"code": "project_not_found"})
    return ApplicationStorage.open(root_override=storage_paths.resolve_application_root()).open_project(scope)


def _storage_resource_call(request, response, scope, token, operation, *args):
    from core.trainer.model_lake import ModelLakeError
    from core.trainer.provider_dataset_publication import PublicationError
    from core.trainer.storage_resources import StorageResourceError
    from core.trainer.training_run import TrainingRunError

    validate_run_read(scope)
    _submission_control(request, token, scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return operation(_submission_project(scope), *args)
    except StorageError as exc:
        _raise_storage_error(exc)
    except MaterializationError as exc:
        _raise_materialization_error(exc)
    except (StorageResourceError, PublicationError, TrainingRunError, ModelLakeError, OSError) as exc:
        raise HTTPException(409, detail={"code": getattr(exc, "code", "storage_unavailable")}) from exc


@router.get("/storage")
def read_training_storage(request: Request, response: Response, project_scope: str = Query(...),
                          x_trainer_control: str = Header(default="")):
    from core.trainer.storage_resources import inventory

    return _storage_resource_call(request, response, project_scope, x_trainer_control, inventory)


@router.get("/snapshot-library/{snapshot_id}")
def inspect_training_snapshot(snapshot_id: str, request: Request, response: Response,
                              project_scope: str = Query(...), x_trainer_control: str = Header(default="")):
    from core.trainer.storage_resources import snapshot_details

    return _storage_resource_call(request, response, project_scope, x_trainer_control, snapshot_details, snapshot_id)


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


def _submit_provider_job(body, request, x_trainer_control):
    from core.trainer.training_run import TrainingRunError

    owner = _submission_control(request, x_trainer_control, body.project_scope)
    try:
        project = _submission_project(body.project_scope)
        return owner.submit(project, body)
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


@router.get("/submissions")
def list_training_submissions(request: Request, response: Response, project_scope: str = Query(...),
                              after_submission_id: str | None = Query(None), limit: str = Query("12"),
                              x_trainer_control: str = Header(default="")):
    from core.trainer.training_run import TrainingRunError

    size, _ = validate_run_read(project_scope, cursor=after_submission_id, limit=limit)
    owner = _submission_control(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    try:
        return {"project_scope": project_scope,
                **owner.list(_submission_project(project_scope), after=after_submission_id, limit=size)}
    except StorageError as exc:
        _raise_storage_error(exc)
    except (SubmissionError, TrainingRunError) as exc:
        raise HTTPException(409, detail={"code": exc.code}) from exc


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
                       limit: str = Query("100")):
    return read_runs(project_scope, cursor=after_run_id, limit=limit)


@router.get("/runs/{run_id}", response_model=TrainerRunDetailResponse)
def get_training_run(run_id: str, project_scope: str = Query(...)):
    return read_runs(project_scope, run_id=run_id)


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

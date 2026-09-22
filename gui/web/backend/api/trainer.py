"""Read-only Trainer capability discovery."""

from __future__ import annotations

from dataclasses import asdict
import logging
import os
from pathlib import Path
import threading
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query

from core.trainer.capabilities import (
    build_trainer_capability_response,
    create_operational_registries,
)
from core.models.weights import get_repo_root, get_weights_dir
from core.models.train.ultralytics import (
    CheckpointAcquisitionError,
    CheckpointAcquisitionService,
)
from core.trainer.checkpoints import (
    CheckpointReferenceError,
    list_local_base_checkpoints,
    validate_base_checkpoint_reference,
)
from core.trainer.planning import (
    TrainingPlanningError,
    analyze_compatibility,
    validate_training_draft,
)
from core.trainer.readiness import (
    TrainingReadinessError,
    APPROVED_FOR_TRAINING,
    build_app_readiness_item,
    build_readiness_report,
    bulk_revoke_approvals,
    bulk_set_approvals,
    revoke_approval,
    set_approval,
)
from core.trainer.snapshot_specification import (
    SnapshotPlanningError,
    plan_snapshot_specification,
)
from core.trainer.snapshot_materialization import (
    READY,
    SnapshotMaterializationError,
    SnapshotMaterializationService,
    contained_path,
    verify_snapshot_directory,
)
from core.trainer.local_execution import (
    ACTIVE_RUN_STATES,
    LocalDryRunExecutor,
    LocalExecutionError,
    LocalRunService,
    local_environment_preflight,
)
from models.train.ultralytics import (
    package_version,
    real_training_preflight,
    ultralytics_version_supported,
)
from ..schemas import (
    TrainerCapabilitiesResponse,
    TrainingAdapterParametersResponse,
    TrainingConfigurationRecommendationResponse,
    TrainingApprovalRequest,
    TrainingApprovalResponse,
    TrainingBulkApprovalRequest,
    TrainingBulkApprovalResponse,
    TrainingReadinessItem,
    TrainingReadinessResponse,
    TrainingSelectionResponse,
    TrainingCompatibilityResponse,
    TrainingDraftValidationResponse,
    TrainingPlanningRequest,
    TrainingBaseCheckpointListResponse,
    TrainingBaseCheckpointAcquisition,
    TrainingBaseCheckpointAcquisitionRequest,
    TrainingBaseCheckpointReference,
    TrainingBaseCheckpointRequest,
    TrainingSnapshotPlanRequest,
    TrainingSnapshotPlanResponse,
    TrainingSnapshotMaterializeRequest,
    TrainingSnapshotRecord,
    TrainingSnapshotListResponse,
    TrainingSnapshotVerifyResponse,
    TrainingRunCreateRequest,
    TrainingRunStartRequest,
    TrainingRunRecord,
    TrainingRunListResponse,
    TrainingExecutorCapabilityResponse,
    TrainingExecutorListResponse,
    TrainingRunEvent,
    TrainingRunEventsResponse,
    TrainingRunLogsResponse,
    TrainingLocalPreflightResponse,
    TrainingRealPreflightRequest,
    TrainingRealPreflightResponse,
)
from ..services.annotation_persistence.save_coordination import dataset_export_lock
from ..services.trainer_output_registration import reconcile_existing_app_outputs_for_training
from ..session import get_session

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/trainer", tags=["trainer"])


def _snapshot_root() -> Path:
    """Resolve the app-managed policy root without creating it."""
    configured = os.environ.get("CRACK_TO_LABEL_TRAINING_ROOT", "").strip()
    training_root = (
        Path(configured).expanduser()
        if configured
        else get_repo_root() / ".crack_to_label_training"
    )
    return training_root.absolute() / "snapshots"


def _training_root() -> Path:
    configured = os.environ.get("CRACK_TO_LABEL_TRAINING_ROOT", "").strip()
    return (
        Path(configured).expanduser()
        if configured
        else get_repo_root() / ".crack_to_label_training"
    ).absolute()


_MATERIALIZERS: dict[str, SnapshotMaterializationService] = {}
_MATERIALIZERS_LOCK = threading.RLock()
_RUN_SERVICES: dict[str, LocalRunService] = {}
_CHECKPOINT_ACQUISITION_SERVICES: dict[str, CheckpointAcquisitionService] = {}


def _materializer() -> SnapshotMaterializationService:
    root = _snapshot_root().absolute()
    key = str(root)
    with _MATERIALIZERS_LOCK:
        service = _MATERIALIZERS.get(key)
        if service is None:
            service = SnapshotMaterializationService(root)
            _MATERIALIZERS[key] = service
        return service


def _run_service() -> LocalRunService:
    root = _training_root()
    key = str(root)
    with _MATERIALIZERS_LOCK:
        service = _RUN_SERVICES.get(key)
        if service is None:
            service = LocalRunService(
                root,
                _materializer().registry,
                weights_root=get_weights_dir(),
                inference_state_provider=_active_inference_summary,
                inference_transition=lambda device, confirmed: get_session().transition_inference_for_training(
                    device, confirmed
                ),
                resource_release=lambda state: get_session().release_training_inference_block(
                    dict(state)
                ),
            )
            _RUN_SERVICES[key] = service
        return service


def _checkpoint_acquisition_service() -> CheckpointAcquisitionService:
    root = get_weights_dir().absolute()
    key = str(root)
    with _MATERIALIZERS_LOCK:
        service = _CHECKPOINT_ACQUISITION_SERVICES.get(key)
        if service is None:
            service = CheckpointAcquisitionService(root)
            _CHECKPOINT_ACQUISITION_SERVICES[key] = service
        return service


def _execution_error(exc: LocalExecutionError) -> HTTPException:
    status = 404 if exc.code in {"RUN_NOT_FOUND", "ATTEMPT_NOT_FOUND"} else 409
    if exc.code.endswith("_REJECTED") or exc.code.startswith("INVALID_"):
        status = 422
    return HTTPException(
        status_code=status,
        detail={"code": exc.code, "message": exc.safe_message},
    )


def _public_run(run: dict) -> TrainingRunRecord:
    return TrainingRunRecord.model_validate(_run_service().public_run(run))


def _active_inference_summary() -> dict:
    session = get_session()
    return {
        **session.training_inference_summary(),
        "unsaved_annotation_work": False,
        "annotation_save_in_progress": False,
        "unresolved_preview": False,
    }


def initialize_local_execution() -> None:
    """Open the durable registry and reconcile nonterminal attempts at startup."""
    _run_service()


def shutdown_local_execution() -> None:
    """Phase 1E desktop policy: cancel owned workers before backend shutdown."""
    with _MATERIALIZERS_LOCK:
        services = tuple(_RUN_SERVICES.values())
        _RUN_SERVICES.clear()
        materializers = tuple(_MATERIALIZERS.values())
        _MATERIALIZERS.clear()
        acquisition_services = tuple(_CHECKPOINT_ACQUISITION_SERVICES.values())
        _CHECKPOINT_ACQUISITION_SERVICES.clear()
    for service in acquisition_services:
        service.close()
    for service in services:
        service.close()
    for materializer in materializers:
        materializer.close(wait=True)


@router.get("/capabilities", response_model=TrainerCapabilitiesResponse)
def trainer_capabilities() -> TrainerCapabilitiesResponse:
    """Return deterministic Trainer capabilities without touching user data."""
    try:
        payload = payload_dict = build_trainer_capability_response().to_dict()
        compatible_environment = (
            ultralytics_version_supported(package_version("ultralytics"))
            and package_version("torch") is not None
        )
        checkpoints = list_local_base_checkpoints(
            weights_root=get_weights_dir(), family_id="yolo11-detection"
        )
        operational = compatible_environment and any(
            item.model_size in {"nano", "small"} for item in checkpoints
        )
        for family in payload_dict["model_families"]:
            if family["family_id"] == "yolo11-detection":
                family["local_training_supported"] = operational
                family["training_status"] = "available" if operational else "planning_available"
                if operational:
                    family["unavailable_reason_code"] = None
                    family["unavailable_reason"] = None
                else:
                    family["unavailable_reason_code"] = "no_training_executor"
                    family["unavailable_reason"] = (
                        "Planning adapter is registered, but no execution capability is enabled yet."
                    )
        # Allow starting training if the environment is fully operational
        payload_dict["can_start_training"] = operational
        payload_dict["unavailable_reasons"] = [] if operational else [
            "Real local training requires a compatible local framework and policy-approved local checkpoint."
        ]
        return TrainerCapabilitiesResponse.model_validate(payload_dict)
    except Exception as exc:
        # Log server-side evidence while keeping paths, imports, and environment
        # details out of the public response.
        logger.exception("Trainer capability registry initialization failed")
        raise HTTPException(
            status_code=503,
            detail="Trainer capabilities are temporarily unavailable.",
        ) from exc


@router.get(
    "/adapters/{adapter_id}/parameters",
    response_model=TrainingAdapterParametersResponse,
)
def trainer_adapter_parameters(adapter_id: str) -> TrainingAdapterParametersResponse:
    """Return a deterministic bounded form schema without importing a framework."""
    adapters, _executors = create_operational_registries()
    adapter = adapters.get(adapter_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail="Training adapter was not found.")
    return TrainingAdapterParametersResponse.model_validate(adapter.parameter_schema())


@router.get(
    "/adapters/{adapter_id}/recommendation",
    response_model=TrainingConfigurationRecommendationResponse,
)
def trainer_configuration_recommendation(
    adapter_id: str,
) -> TrainingConfigurationRecommendationResponse:
    """Recommend a safe starting configuration for this local machine."""
    adapters, _executors = create_operational_registries()
    adapter = adapters.get(adapter_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail="Training adapter was not found.")
    if adapter_id != "ultralytics-yolo-detection":
        raise HTTPException(
            status_code=400,
            detail="Machine-aware recommendations are not available for this adapter.",
        )
    # Keep optional hardware probing out of backend module import time.
    # Some Trainer tests import this API module while exercising worker lifecycle;
    # loading the recommendation path eagerly changes that worker-critical import order.
    from models.train.ultralytics.hardware_recommendation import (
        recommend_local_training_configuration,
    )

    payload = recommend_local_training_configuration()
    return TrainingConfigurationRecommendationResponse.model_validate(payload)


@router.get(
    "/base-checkpoints",
    response_model=TrainingBaseCheckpointListResponse,
)
def trainer_base_checkpoints(
    family_id: Annotated[str, Query(min_length=1, max_length=120)] = "yolo11-detection",
) -> TrainingBaseCheckpointListResponse:
    """List local references and explicit app-owned acquisition states."""
    checkpoints = list_local_base_checkpoints(
        weights_root=get_weights_dir(), family_id=family_id
    )
    acquisitions = _checkpoint_acquisition_service().list_states(family_id)
    return TrainingBaseCheckpointListResponse(
        schema_version=1,
        family_id=family_id,
        checkpoints=[
            TrainingBaseCheckpointReference.model_validate(item.to_dict())
            for item in checkpoints
        ],
        download_available=bool(acquisitions),
        acquisitions=[
            TrainingBaseCheckpointAcquisition.model_validate(item)
            for item in acquisitions
        ],
    )


@router.post(
    "/base-checkpoints/acquire",
    response_model=TrainingBaseCheckpointAcquisition,
)
def trainer_acquire_base_checkpoint(
    body: TrainingBaseCheckpointAcquisitionRequest,
) -> TrainingBaseCheckpointAcquisition:
    """Start or retry an explicit allowlisted checkpoint download."""
    try:
        result = _checkpoint_acquisition_service().start(body.model_size)
        return TrainingBaseCheckpointAcquisition.model_validate(result)
    except CheckpointAcquisitionError as exc:
        status = 422 if exc.code.endswith("_UNSUPPORTED") else 409
        raise HTTPException(
            status_code=status,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


@router.delete(
    "/base-checkpoints/acquire/{model_size}",
    response_model=TrainingBaseCheckpointAcquisition,
)
def trainer_cancel_base_checkpoint_acquisition(
    model_size: Literal["nano", "small"],
) -> TrainingBaseCheckpointAcquisition:
    """Cooperatively cancel an active app-owned checkpoint download."""
    try:
        result = _checkpoint_acquisition_service().cancel(model_size)
        return TrainingBaseCheckpointAcquisition.model_validate(result)
    except CheckpointAcquisitionError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


@router.post(
    "/base-checkpoint/validate",
    response_model=TrainingBaseCheckpointReference,
)
def trainer_validate_base_checkpoint(
    body: TrainingBaseCheckpointRequest,
) -> TrainingBaseCheckpointReference:
    """Perform containment/stat/SHA-256 validation only."""
    try:
        result = validate_base_checkpoint_reference(
            weights_root=get_weights_dir(),
            registry_id=body.registry_id,
            family_id=body.family_id,
            model_size=body.model_size,
            pretrained=body.pretrained,
        )
        return TrainingBaseCheckpointReference.model_validate(result.to_dict())
    except CheckpointReferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _planning_session() -> tuple[Path, list[str], list[str]]:
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    return (
        Path(session.dataset_path),
        list(session.images or []),
        list(session.labels or []),
    )


@router.post("/compatibility", response_model=TrainingCompatibilityResponse)
def trainer_compatibility(
    body: TrainingPlanningRequest,
) -> TrainingCompatibilityResponse:
    """Resolve selected stable IDs against authoritative current annotations."""
    root, images, labels = _planning_session()
    try:
        payload = analyze_compatibility(
            dataset_root=root,
            images=images,
            class_labels=labels,
            family_id=body.family_id,
            annotation_source=body.annotation_source,
            selected_candidate_ids=body.selected_candidate_ids,
            result_page=body.result_page,
            result_page_size=body.result_page_size,
        )
        return TrainingCompatibilityResponse.model_validate(payload)
    except TrainingPlanningError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Trainer compatibility validation failed")
        raise HTTPException(
            status_code=409,
            detail="Training compatibility could not be validated against current data.",
        ) from exc


@router.post("/draft/validate", response_model=TrainingDraftValidationResponse)
def trainer_validate_draft(
    body: TrainingPlanningRequest,
) -> TrainingDraftValidationResponse:
    """Validate an in-memory draft; never create a run, snapshot, or file."""
    root, images, labels = _planning_session()
    try:
        payload = validate_training_draft(
            dataset_root=root,
            images=images,
            class_labels=labels,
            family_id=body.family_id,
            annotation_source=body.annotation_source,
            selected_candidate_ids=body.selected_candidate_ids,
            parameters=body.parameters,
            result_page=body.result_page,
            result_page_size=body.result_page_size,
        )
        return TrainingDraftValidationResponse.model_validate(payload)
    except TrainingPlanningError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Trainer draft validation failed")
        raise HTTPException(
            status_code=409,
            detail="Training draft could not be validated against current data.",
        ) from exc


def _snapshot_plan_payload(body: TrainingSnapshotPlanRequest) -> dict:
    root, images, labels = _planning_session()
    return plan_snapshot_specification(
        dataset_root=root,
        images=images,
        class_labels=labels,
        family_id=body.family_id,
        adapter_id=body.adapter_id,
        annotation_source=body.annotation_source,
        selected_candidate_ids=body.selected_candidate_ids,
        parameters=body.parameters,
        split_policy=body.split_policy,
        base_checkpoint_registry_id=body.base_checkpoint_registry_id,
        weights_root=get_weights_dir(),
        snapshot_root=_snapshot_root(),
        expected_draft_digest=body.draft_digest,
        expected_specification_digest=body.expected_specification_digest,
        membership_page=body.membership_page,
        membership_page_size=body.membership_page_size,
    )


def _snapshot_plan(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    try:
        payload = _snapshot_plan_payload(body)
        return TrainingSnapshotPlanResponse.model_validate(payload)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Trainer snapshot specification planning failed")
        raise HTTPException(
            status_code=409,
            detail="Snapshot planning could not be completed against current data.",
        ) from exc


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_split_plan(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    """Build a deterministic split and inert specification without writing."""
    return _snapshot_plan(body)


@router.post(
    "/snapshot-specification/validate",
    response_model=TrainingSnapshotPlanResponse,
)
def trainer_validate_snapshot_specification(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    """Recompute/finalize a value only; never materialize a snapshot or run."""
    if not body.expected_specification_digest:
        raise HTTPException(
            status_code=422,
            detail="The preview specification digest is required for finalization.",
        )
    return _snapshot_plan(body)


def _materialization_context() -> dict:
    root, images, labels = _planning_session()
    return {
        "dataset_root": root,
        "images": images,
        "class_labels": labels,
    }


def _materialization_error(exc: SnapshotMaterializationError) -> HTTPException:
    status = 404 if exc.code == "SNAPSHOT_NOT_FOUND" else 409
    if exc.code.startswith("INVALID_") or exc.code.endswith("_REJECTED"):
        status = 422
    return HTTPException(
        status_code=status,
        detail={"code": exc.code, "message": exc.safe_message},
    )


@router.post(
    "/snapshots/materialize",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_materialize_snapshot(
    body: TrainingSnapshotMaterializeRequest,
) -> TrainingSnapshotRecord:
    """Queue a physical immutable snapshot; never create or start a run."""
    plan_body = TrainingSnapshotPlanRequest.model_validate(
        {
            **body.model_dump(),
            "expected_specification_digest": body.specification_digest,
        }
    )
    try:
        preview = _snapshot_plan_payload(plan_body)
        specification = preview["specification"]
        if (
            preview["specification_state"] != "valid"
            or not preview["ready_for_materialization"]
            or specification["specification_id"] != body.specification_id
            or specification["integrity"]["specification_digest"]
            != body.specification_digest
        ):
            raise SnapshotMaterializationError(
                "SPECIFICATION_STALE",
                "The finalized specification changed; regenerate it explicitly.",
            )
        request = plan_body.model_dump(mode="json")
        record = _materializer().submit(
            finalized_specification=specification,
            planning_request=request,
            context_provider=_materialization_context,
            revalidate=lambda: _snapshot_plan_payload(plan_body),
        )
        return TrainingSnapshotRecord.model_validate(record)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SPECIFICATION_STALE",
                "message": str(exc),
            },
        ) from exc
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.get("/snapshots", response_model=TrainingSnapshotListResponse)
def trainer_list_snapshots() -> TrainingSnapshotListResponse:
    try:
        snapshots = _materializer().registry.list_public()
        return TrainingSnapshotListResponse(
            schema_version=1,
            snapshots=[
                TrainingSnapshotRecord.model_validate(record)
                for record in snapshots
            ],
            can_start_training=False,
        )
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.get(
    "/snapshots/{snapshot_id}",
    response_model=TrainingSnapshotRecord,
)
def trainer_get_snapshot(snapshot_id: str) -> TrainingSnapshotRecord:
    try:
        record = _materializer().registry.get_internal(snapshot_id)
        if record is None:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
            )
        return TrainingSnapshotRecord.model_validate(
            _materializer().registry.public_record(record)
        )
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.post(
    "/snapshots/{snapshot_id}/cancel",
    response_model=TrainingSnapshotRecord,
)
def trainer_cancel_snapshot(snapshot_id: str) -> TrainingSnapshotRecord:
    try:
        return TrainingSnapshotRecord.model_validate(
            _materializer().cancel(snapshot_id)
        )
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.post(
    "/snapshots/{snapshot_id}/retry",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_retry_snapshot(snapshot_id: str) -> TrainingSnapshotRecord:
    try:
        service = _materializer()
        record = service.registry.get_internal(snapshot_id)
        if record is None:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
            )
        if record.get("state") == READY:
            return TrainingSnapshotRecord.model_validate(
                service.registry.public_record(record)
            )
        request = TrainingSnapshotPlanRequest.model_validate(record.get("request", {}))
        preview = _snapshot_plan_payload(request)
        specification = record.get("finalized_specification", {})
        result = service.submit(
            finalized_specification=specification,
            planning_request=request.model_dump(mode="json"),
            context_provider=_materialization_context,
            revalidate=lambda: _snapshot_plan_payload(request),
        )
        return TrainingSnapshotRecord.model_validate(result)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SPECIFICATION_STALE", "message": str(exc)},
        ) from exc
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.get(
    "/snapshots/{snapshot_id}/verify",
    response_model=TrainingSnapshotVerifyResponse,
)
def trainer_verify_snapshot(snapshot_id: str) -> TrainingSnapshotVerifyResponse:
    try:
        service = _materializer()
        record = service.registry.get_internal(snapshot_id)
        if record is None:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
            )
        if record.get("state") != READY:
            return TrainingSnapshotVerifyResponse(
                snapshot_id=snapshot_id,
                verified=False,
                integrity_status=str(record.get("integrity_status", "pending")),
                error="Only a ready snapshot can receive complete integrity verification.",
                can_start_training=False,
            )
        final = contained_path(service.snapshots_root, snapshot_id, must_exist=True)
        result = verify_snapshot_directory(final)
        return TrainingSnapshotVerifyResponse(
            snapshot_id=snapshot_id,
            verified=bool(result["verified"]),
            integrity_status="verified" if result["verified"] else "failed",
            content_digest=result.get("content_digest"),
            file_count=int(result.get("file_count", 0)),
            total_bytes=int(result.get("total_bytes", 0)),
            error=result.get("error"),
            can_start_training=False,
        )
    except SnapshotMaterializationError as exc:
        raise _materialization_error(exc) from exc


@router.get("/executors", response_model=TrainingExecutorListResponse)
def trainer_list_executors() -> TrainingExecutorListResponse:
    capability = LocalDryRunExecutor().capabilities()
    return TrainingExecutorListResponse(
        schema_version=1,
        executors=[
            TrainingExecutorCapabilityResponse.model_validate(asdict(capability))
        ],
        can_start_training=False,
    )


@router.get("/local-preflight", response_model=TrainingLocalPreflightResponse)
def trainer_local_preflight() -> TrainingLocalPreflightResponse:
    payload = local_environment_preflight(
        run_root=_training_root() / "runs",
        snapshot_root=_snapshot_root(),
        active_inference=_active_inference_summary(),
    )
    return TrainingLocalPreflightResponse.model_validate(payload)


@router.post(
    "/local-training-preflight",
    response_model=TrainingRealPreflightResponse,
)
def trainer_real_training_preflight(
    body: TrainingRealPreflightRequest,
) -> TrainingRealPreflightResponse:
    try:
        service = _materializer()
        record = service.registry.get_internal(body.snapshot_id)
        if not record or record.get("state") != READY:
            raise LocalExecutionError(
                "SNAPSHOT_NOT_READY",
                "Only a verified READY snapshot may be used for real training.",
            )
        snapshot_dir = contained_path(service.snapshots_root, body.snapshot_id, must_exist=True)
        verification = verify_snapshot_directory(snapshot_dir)
        if (
            not verification["verified"]
            or verification["content_digest"] != record.get("content_digest")
        ):
            raise LocalExecutionError(
                "SNAPSHOT_INTEGRITY_FAILED",
                "Snapshot integrity verification failed.",
            )
        inference = {
            **_active_inference_summary(),
            "unsaved_annotation_work": body.unsaved_annotation_work,
            "annotation_save_in_progress": body.annotation_save_in_progress,
            "unresolved_preview": body.unresolved_preview,
        }
        payload = real_training_preflight(
            run_root=_training_root() / "runs",
            snapshot_root=_snapshot_root(),
            weights_root=get_weights_dir(),
            parameters=body.parameters,
            checkpoint_registry_id=body.checkpoint_reference_id,
            active_inference=inference,
            snapshot_record=record,
        )
        return TrainingRealPreflightResponse.model_validate(payload)
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post("/runs", response_model=TrainingRunRecord, status_code=201)
def trainer_create_run(body: TrainingRunCreateRequest) -> TrainingRunRecord:
    """Create a durable record only; no worker is launched by this request."""
    try:
        run = _run_service().create_run(**body.model_dump())
        return _public_run(run)
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.get("/runs", response_model=TrainingRunListResponse)
def trainer_list_runs(
    status: Annotated[list[str] | None, Query()] = None,
) -> TrainingRunListResponse:
    try:
        service = _run_service()
        service.reconcile_all()
        return TrainingRunListResponse(
            schema_version=1,
            runs=[
                TrainingRunRecord.model_validate(service.public_run(run))
                for run in service.registry.list_runs(status)
            ],
            can_start_training=False,
        )
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.get("/runs/{run_id}", response_model=TrainingRunRecord)
def trainer_get_run(run_id: str) -> TrainingRunRecord:
    try:
        service = _run_service()
        run = service.registry.get_run(run_id)
        if run["status"] in ACTIVE_RUN_STATES:
            run = service.reconcile(run_id)
        return TrainingRunRecord.model_validate(service.public_run(run))
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post(
    "/runs/{run_id}/start-dry-run",
    response_model=TrainingRunRecord,
    status_code=202,
)
def trainer_start_dry_run(run_id: str) -> TrainingRunRecord:
    try:
        run = _run_service().registry.get_run(run_id)
        if run.get("execution_mode") != "structured_dry_run":
            raise LocalExecutionError(
                "EXECUTION_MODE_REJECTED",
                "This run is not an execution dry run.",
            )
        return _public_run(_run_service().start(run_id))
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post(
    "/runs/{run_id}/start-local-training",
    response_model=TrainingRunRecord,
    status_code=202,
)
def trainer_start_local_training(
    run_id: str,
    body: TrainingRunStartRequest,
) -> TrainingRunRecord:
    try:
        run = _run_service().registry.get_run(run_id)
        if run.get("execution_mode") != "ultralytics-detection-training-v1":
            raise LocalExecutionError(
                "EXECUTION_MODE_REJECTED",
                "This run is not a real local training run.",
            )
        return _public_run(
            _run_service().start(
                run_id,
                confirm_inference_unload=body.confirm_inference_unload,
                client_safety=body.model_dump(
                    exclude={"confirm_inference_unload"}
                ),
            )
        )
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post("/runs/{run_id}/cancel", response_model=TrainingRunRecord)
def trainer_cancel_run(run_id: str) -> TrainingRunRecord:
    try:
        return _public_run(_run_service().cancel(run_id))
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post(
    "/runs/{run_id}/retry",
    response_model=TrainingRunRecord,
    status_code=202,
)
def trainer_retry_run(run_id: str) -> TrainingRunRecord:
    try:
        return _public_run(_run_service().retry(run_id))
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.post("/runs/{run_id}/reconcile", response_model=TrainingRunRecord)
def trainer_reconcile_run(run_id: str) -> TrainingRunRecord:
    try:
        return _public_run(_run_service().reconcile(run_id))
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.get("/runs/{run_id}/events", response_model=TrainingRunEventsResponse)
def trainer_run_events(
    run_id: str,
    after: Annotated[int, Query(ge=0)] = 0,
) -> TrainingRunEventsResponse:
    try:
        events = _run_service().events(run_id, after)
        normalized = [
            TrainingRunEvent.model_validate(
                {
                    "sequence_number": event["sequence_number"],
                    "event_type": event["event_type"],
                    "timestamp": event["timestamp"],
                    "stage": event["stage"],
                    "safe_message": event["safe_message"],
                    "payload": event["payload"],
                }
            )
            for event in events
        ]
        return TrainingRunEventsResponse(
            schema_version=1,
            run_id=run_id,
            events=normalized,
            next_cursor=max(
                [after, *(event.sequence_number for event in normalized)]
            ),
        )
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


@router.get("/runs/{run_id}/logs", response_model=TrainingRunLogsResponse)
def trainer_run_logs(
    run_id: str,
    stream: Annotated[Literal["stdout", "stderr"], Query()] = "stderr",
    max_bytes: Annotated[int, Query(ge=1, le=65536)] = 8192,
) -> TrainingRunLogsResponse:
    try:
        tail = _run_service().log_tail(run_id, stream, max_bytes)
        return TrainingRunLogsResponse(
            run_id=run_id,
            stream=stream,
            tail=tail,
            truncated=len(tail.encode("utf-8")) >= max_bytes,
        )
    except LocalExecutionError as exc:
        raise _execution_error(exc) from exc


def _reconcile_app_output_readiness(session: Any, annotation_source: str) -> int:
    """Backfill missing canonical metadata for existing Saved App Output.

    The reconciliation is intentionally approval-neutral and runs under the
    same dataset export lock used by Save/Sync so Trainer cannot index a partial
    export while those operations are mutating /output.
    """
    if annotation_source != "app_output" or not session.is_loaded():
        return 0
    with dataset_export_lock(str(session.dataset_path)):
        count = reconcile_existing_app_outputs_for_training(
            dataset_path=str(session.dataset_path),
            image_files=list(session.images or []),
            class_labels=list(session.labels or []),
        )
    if count:
        logger.info(
            "Reconciled %d pre-existing Saved App Output image(s) for Trainer.",
            count,
        )
    return count


def _readiness_response(
    *,
    annotation_source: str = "app_output",
    page: int = 1,
    page_size: int = 50,
) -> TrainingReadinessResponse:
    session = get_session()
    loaded = session.is_loaded()
    if loaded:
        _reconcile_app_output_readiness(session, annotation_source)
    report = build_readiness_report(
        session.dataset_path if loaded else None,
        list(session.images or []) if loaded else [],
        list(session.labels or []) if loaded else [],
        annotation_source=annotation_source,
        page=page,
        page_size=page_size,
    )
    return TrainingReadinessResponse.model_validate(asdict(report))


def _image_identity(image_id: int) -> tuple[object, str]:
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    if image_id < 0 or image_id >= len(session.images):
        raise HTTPException(status_code=404, detail="Image id is out of range.")
    return session, str(session.images[image_id])


def _readiness_item(image_id: int):
    session = get_session()
    if image_id < 0 or image_id >= len(session.images or []):
        raise HTTPException(status_code=404, detail="Image id is out of range.")
    return TrainingReadinessItem.model_validate(
        asdict(
            build_app_readiness_item(
                session.dataset_path,
                image_id,
                str(session.images[image_id]),
                list(session.labels or []),
            )
        )
    )


@router.get("/readiness", response_model=TrainingReadinessResponse)
def trainer_readiness(
    annotation_source: Annotated[
        str, Query(pattern="^(app_output|source_dataset)$")
    ] = "app_output",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> TrainingReadinessResponse:
    """Report one deterministic candidate page after approval-neutral app-output indexing."""
    try:
        return _readiness_response(
            annotation_source=annotation_source,
            page=page,
            page_size=page_size,
        )
    except TrainingReadinessError as exc:
        logger.warning("Trainer readiness metadata is invalid")
        raise HTTPException(
            status_code=409,
            detail="Trainer readiness metadata is invalid.",
        ) from exc
    except Exception as exc:
        logger.exception("Trainer readiness calculation failed")
        raise HTTPException(
            status_code=500,
            detail="Trainer readiness could not be calculated.",
        ) from exc


@router.get("/readiness/selection", response_model=TrainingSelectionResponse)
def trainer_readiness_selection(
    annotation_source: Annotated[
        str, Query(pattern="^(app_output|source_dataset)$")
    ] = "app_output",
    mode: Annotated[str, Query(pattern="^(all|first_n)$")] = "all",
    count: Annotated[int | None, Query(ge=1)] = None,
) -> TrainingSelectionResponse:
    """Calculate a read-only selection over the complete ordered candidate set."""
    if mode == "first_n" and count is None:
        raise HTTPException(status_code=422, detail="Select first N requires a positive integer.")
    session = get_session()
    loaded = session.is_loaded()
    if loaded:
        _reconcile_app_output_readiness(session, annotation_source)
    report = build_readiness_report(
        session.dataset_path if loaded else None,
        list(session.images or []) if loaded else [],
        list(session.labels or []) if loaded else [],
        annotation_source=annotation_source,
        page=1,
        page_size=max(1, len(session.images or [])),
    )
    selectable = [item.stable_id for item in report.items if item.selectable]
    requested = count if mode == "first_n" else None
    selected = selectable if mode == "all" else selectable[: int(count or 0)]
    message = None
    if requested is not None and requested > len(selectable):
        message = f"Only {len(selectable)} selectable annotated images are available."
    return TrainingSelectionResponse(
        annotation_source=annotation_source,
        mode=mode,
        requested_count=requested,
        available_selectable=len(selectable),
        skipped_ineligible=report.ineligible_images,
        stable_ids=selected,
        ordering=dict(report.ordering),
        message=message,
    )


@router.put(
    "/images/{image_id}/approval",
    response_model=TrainingApprovalResponse,
)
def update_training_approval(
    image_id: int,
    body: TrainingApprovalRequest,
) -> TrainingApprovalResponse:
    """Bind explicit approval to current canonical annotation/class digests."""
    session, rel_path = _image_identity(image_id)
    try:
        with dataset_export_lock(str(session.dataset_path)):
            set_approval(
                session.dataset_path,
                rel_path,
                state=body.state,
                class_labels=list(session.labels or []),
                reviewer=body.reviewer,
                note=body.note,
            )
        return TrainingApprovalResponse(
            success=True,
            item=_readiness_item(image_id),
        )
    except TrainingReadinessError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training approval update failed for image id %d", image_id)
        raise HTTPException(
            status_code=500,
            detail="Training approval could not be saved.",
        ) from exc


def _bulk_approval_targets(session: Any, action: str):
    report = build_readiness_report(
        session.dataset_path,
        list(session.images or []),
        list(session.labels or []),
        annotation_source="app_output",
        page=1,
        page_size=max(1, len(session.images or [])),
    )
    if action == "approve":
        return report, [
            item.rel_path
            for item in report.items
            if item.can_approve
            and not (
                item.selectable
                and item.approval_state == APPROVED_FOR_TRAINING
            )
        ]
    return report, [
        item.rel_path for item in report.items if item.approval_state is not None
    ]


@router.post(
    "/readiness/bulk-approval",
    response_model=TrainingBulkApprovalResponse,
)
def update_training_approvals_bulk(
    body: TrainingBulkApprovalRequest,
) -> TrainingBulkApprovalResponse:
    """Apply one confirmed bulk approval/revocation decision to Saved App Output."""
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    # Repair legacy output metadata before counting targets. The mutation itself
    # is then recalculated under the same export lock as Save/Sync.
    _reconcile_app_output_readiness(session, "app_output")
    try:
        with dataset_export_lock(str(session.dataset_path)):
            report, rel_paths = _bulk_approval_targets(session, body.action)
            actual_count = len(rel_paths)
            if actual_count != body.expected_count:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "BULK_APPROVAL_COUNT_CHANGED",
                        "message": (
                            "Saved App Output changed after confirmation. "
                            "Review the updated count and confirm again."
                        ),
                        "expected_count": body.expected_count,
                        "actual_count": actual_count,
                    },
                )

            if body.action == "approve":
                affected = bulk_set_approvals(
                    session.dataset_path,
                    rel_paths,
                    state=APPROVED_FOR_TRAINING,
                    class_labels=list(session.labels or []),
                    reviewer=body.reviewer,
                    note=body.note,
                )
            else:
                affected = bulk_revoke_approvals(session.dataset_path, rel_paths)

            refreshed = build_readiness_report(
                session.dataset_path,
                list(session.images or []),
                list(session.labels or []),
                annotation_source="app_output",
                page=1,
                page_size=max(1, len(session.images or [])),
            )
        return TrainingBulkApprovalResponse(
            success=True,
            action=body.action,
            expected_count=body.expected_count,
            affected_count=affected,
            remaining_approvable=refreshed.approvable_images,
            remaining_revokable=refreshed.revokable_images,
            message=(
                f"Approved {affected} Saved App Output image(s)."
                if body.action == "approve"
                else f"Revoked approval from {affected} Saved App Output image(s)."
            ),
        )
    except HTTPException:
        raise
    except TrainingReadinessError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Bulk training approval update failed")
        raise HTTPException(
            status_code=500,
            detail="Bulk training approval could not be completed safely.",
        ) from exc


@router.delete(
    "/images/{image_id}/approval",
    response_model=TrainingApprovalResponse,
)
def delete_training_approval(image_id: int) -> TrainingApprovalResponse:
    """Revoke an image's explicit training approval."""
    session, rel_path = _image_identity(image_id)
    try:
        with dataset_export_lock(str(session.dataset_path)):
            revoke_approval(session.dataset_path, rel_path)
        return TrainingApprovalResponse(
            success=True,
            item=_readiness_item(image_id),
        )
    except TrainingReadinessError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training approval revocation failed for image id %d", image_id)
        raise HTTPException(
            status_code=500,
            detail="Training approval could not be revoked.",
        ) from exc

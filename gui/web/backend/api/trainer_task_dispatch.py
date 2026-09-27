"""Task-aware overrides for the shared Trainer API contract.

This router is mounted immediately before the legacy Trainer router.  It owns
only endpoints whose Phase 1 implementation was detection-specific; all other
Trainer endpoints continue to use the existing router.  Both task families
therefore remain one public `/api/trainer` workspace.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from core.miirag.project_config import resolve_project_config
from core.models.train.ultralytics import CheckpointAcquisitionError
from core.models.weights import get_weights_dir
from core.trainer.capabilities import build_trainer_capability_response
from core.trainer.checkpoints import (
    CheckpointReferenceError,
    list_local_base_checkpoints,
    validate_base_checkpoint_reference,
)
from core.trainer.local_execution import LocalExecutionError
from core.trainer.planning import (
    TrainingPlanningError,
    analyze_compatibility,
    validate_training_draft,
)
from core.trainer.readiness import SOURCE_DATASET
from core.trainer.segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    list_local_segmentation_checkpoints,
    validate_segmentation_checkpoint_reference,
)
from core.trainer.segmentation_snapshot_specification import (
    plan_segmentation_snapshot_specification,
)
from core.trainer.snapshot_materialization import (
    READY,
    SnapshotMaterializationError,
    contained_path,
    verify_snapshot_directory,
)
from core.trainer.snapshot_specification import (
    SnapshotPlanningError,
    plan_snapshot_specification,
)
from core.trainer.task_local_execution import TaskAwareLocalRunService
from core.trainer.task_snapshot_materialization import (
    TaskAwareSnapshotMaterializationService,
)
from models.train.ultralytics import (
    SEGMENTATION_ADAPTER_ID,
    package_version,
    real_training_preflight,
    ultralytics_version_supported,
)
from models.train.ultralytics.ultralytics_segmentation_training import (
    segmentation_training_preflight,
)

from ..schemas import (
    TrainerCapabilitiesResponse,
    TrainingAdapterParametersResponse,
    TrainingBaseCheckpointAcquisition,
    TrainingBaseCheckpointListResponse,
    TrainingBaseCheckpointReference,
    TrainingBaseCheckpointRequest,
    TrainingCompatibilityResponse,
    TrainingConfigurationRecommendationResponse,
    TrainingDraftValidationResponse,
    TrainingPlanningRequest,
    TrainingRealPreflightRequest,
    TrainingRealPreflightResponse,
    TrainingSnapshotMaterializeRequest,
    TrainingSnapshotPlanRequest,
    TrainingSnapshotPlanResponse,
    TrainingSnapshotRecord,
)
from . import trainer as legacy


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
DETECTION_FAMILY_ID = "yolo11-detection"
DETECTION_ADAPTER_ID = "ultralytics-yolo-detection"
TASK_FAMILIES = frozenset({DETECTION_FAMILY_ID, SEGMENTATION_FAMILY_ID})


def _configured_source_class_labels() -> list[str]:
    """Return dataset-profile labels without leaking Annotator labels into source data.

    The loaded application's label catalogue and the source dataset's semantic
    class map are independent concepts.  Dataset profiles are the configured
    authority for source-data semantics when they declare class names.  The
    fallback remains the current session labels for legacy/unprofiled datasets.
    """
    try:
        config = resolve_project_config()
    except Exception:
        return []
    profile = dict(config.get("dataset_profile") or {})
    labels: list[str] = []
    for raw in list(profile.get("class_names") or []):
        value = str(raw or "").strip()
        if value:
            labels.append(value)
    return labels


def _planning_session(annotation_source: str) -> tuple[Path, list[str], list[str]]:
    root, images, session_labels = legacy._planning_session()
    if annotation_source == SOURCE_DATASET:
        source_labels = _configured_source_class_labels()
        if source_labels:
            return root, images, source_labels
    return root, images, session_labels


def _materialization_context(annotation_source: str) -> dict:
    root, images, labels = _planning_session(annotation_source)
    return {
        "dataset_root": root,
        "images": images,
        "class_labels": labels,
    }


def initialize_task_aware_services() -> None:
    """Populate the legacy service registries with task-aware subclasses."""
    training_root = legacy._training_root()
    snapshot_root = legacy._snapshot_root().absolute()
    training_key = str(training_root)
    snapshot_key = str(snapshot_root)
    with legacy._MATERIALIZERS_LOCK:
        materializer = legacy._MATERIALIZERS.get(snapshot_key)
        if not isinstance(materializer, TaskAwareSnapshotMaterializationService):
            if materializer is not None:
                materializer.close(wait=True)
            materializer = TaskAwareSnapshotMaterializationService(snapshot_root)
            legacy._MATERIALIZERS[snapshot_key] = materializer
        run_service = legacy._RUN_SERVICES.get(training_key)
        if not isinstance(run_service, TaskAwareLocalRunService):
            if run_service is not None:
                run_service.close()
            run_service = TaskAwareLocalRunService(
                training_root,
                materializer.registry,
                weights_root=get_weights_dir(),
                inference_state_provider=legacy._active_inference_summary,
                inference_transition=lambda device, confirmed: legacy.get_session().transition_inference_for_training(
                    device, confirmed
                ),
                resource_release=lambda state: legacy.get_session().release_training_inference_block(
                    dict(state)
                ),
            )
            legacy._RUN_SERVICES[training_key] = run_service


def _task_materializer() -> TaskAwareSnapshotMaterializationService:
    initialize_task_aware_services()
    service = legacy._materializer()
    if not isinstance(service, TaskAwareSnapshotMaterializationService):
        raise RuntimeError("Task-aware snapshot service is unavailable.")
    return service


def _task_run_service() -> TaskAwareLocalRunService:
    initialize_task_aware_services()
    service = legacy._run_service()
    if not isinstance(service, TaskAwareLocalRunService):
        raise RuntimeError("Task-aware run service is unavailable.")
    return service


def _snapshot_plan_payload(body: TrainingSnapshotPlanRequest) -> dict:
    root, images, labels = _planning_session(body.annotation_source)
    common = dict(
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
        snapshot_root=legacy._snapshot_root(),
        expected_draft_digest=body.draft_digest,
        expected_specification_digest=body.expected_specification_digest,
        membership_page=body.membership_page,
        membership_page_size=body.membership_page_size,
    )
    if body.family_id == SEGMENTATION_FAMILY_ID:
        if body.adapter_id != SEGMENTATION_ADAPTER_ID:
            raise SnapshotPlanningError(
                "YOLO11 Segmentation requires its segmentation training adapter."
            )
        return plan_segmentation_snapshot_specification(**common)
    return plan_snapshot_specification(**common)


def _snapshot_plan(body: TrainingSnapshotPlanRequest) -> TrainingSnapshotPlanResponse:
    try:
        return TrainingSnapshotPlanResponse.model_validate(
            _snapshot_plan_payload(body)
        )
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        legacy.logger.exception("Task-aware Trainer snapshot planning failed")
        raise HTTPException(
            status_code=409,
            detail="Snapshot planning could not be completed against current data.",
        ) from exc


@router.get("/capabilities", response_model=TrainerCapabilitiesResponse)
def trainer_capabilities() -> TrainerCapabilitiesResponse:
    """Advertise task families only when their local runtime/checkpoint is usable."""
    try:
        payload = build_trainer_capability_response().to_dict()
        framework_ready = (
            ultralytics_version_supported(package_version("ultralytics"))
            and package_version("torch") is not None
        )
        available_by_family = {
            DETECTION_FAMILY_ID: list_local_base_checkpoints(
                weights_root=get_weights_dir(), family_id=DETECTION_FAMILY_ID
            ),
            SEGMENTATION_FAMILY_ID: list_local_segmentation_checkpoints(
                weights_root=get_weights_dir(), family_id=SEGMENTATION_FAMILY_ID
            ),
        }
        operational_any = False
        for family in payload["model_families"]:
            family_id = str(family["family_id"])
            if family_id not in TASK_FAMILIES:
                continue
            operational = framework_ready and any(
                item.model_size in {"nano", "small"}
                for item in available_by_family[family_id]
            )
            family["local_training_supported"] = operational
            family["training_status"] = (
                "available" if operational else "planning_available"
            )
            if operational:
                operational_any = True
                family["unavailable_reason_code"] = None
                family["unavailable_reason"] = None
            else:
                family["unavailable_reason_code"] = "no_training_executor"
                family["unavailable_reason"] = (
                    "Planning is available; real local training requires a compatible framework and a policy-approved local checkpoint."
                )
        payload["can_start_training"] = operational_any
        payload["unavailable_reasons"] = (
            []
            if operational_any
            else [
                "Real local training requires a compatible local framework and policy-approved local checkpoint."
            ]
        )
        return TrainerCapabilitiesResponse.model_validate(payload)
    except Exception as exc:
        legacy.logger.exception("Task-aware Trainer capability discovery failed")
        raise HTTPException(
            status_code=503,
            detail="Trainer capabilities are temporarily unavailable.",
        ) from exc


@router.get(
    "/adapters/{adapter_id}/recommendation",
    response_model=TrainingConfigurationRecommendationResponse,
)
def trainer_configuration_recommendation(
    adapter_id: str,
) -> TrainingConfigurationRecommendationResponse:
    if adapter_id not in {DETECTION_ADAPTER_ID, SEGMENTATION_ADAPTER_ID}:
        raise HTTPException(
            status_code=400,
            detail="Machine-aware recommendations are not available for this adapter.",
        )
    from models.train.ultralytics.hardware_recommendation import (
        recommend_local_training_configuration,
    )

    return TrainingConfigurationRecommendationResponse.model_validate(
        recommend_local_training_configuration()
    )


@router.post("/compatibility", response_model=TrainingCompatibilityResponse)
def trainer_compatibility(
    body: TrainingPlanningRequest,
) -> TrainingCompatibilityResponse:
    root, images, labels = _planning_session(body.annotation_source)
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
        legacy.logger.exception("Task-aware Trainer compatibility validation failed")
        raise HTTPException(
            status_code=409,
            detail="Training compatibility could not be validated against current data.",
        ) from exc


@router.post("/draft/validate", response_model=TrainingDraftValidationResponse)
def trainer_validate_draft(
    body: TrainingPlanningRequest,
) -> TrainingDraftValidationResponse:
    root, images, labels = _planning_session(body.annotation_source)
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
        legacy.logger.exception("Task-aware Trainer draft validation failed")
        raise HTTPException(
            status_code=409,
            detail="Training draft could not be validated against current data.",
        ) from exc


@router.get(
    "/base-checkpoints", response_model=TrainingBaseCheckpointListResponse
)
def trainer_base_checkpoints(
    family_id: Annotated[str, Query(min_length=1, max_length=120)] = DETECTION_FAMILY_ID,
) -> TrainingBaseCheckpointListResponse:
    if family_id == SEGMENTATION_FAMILY_ID:
        checkpoints = list_local_segmentation_checkpoints(
            weights_root=get_weights_dir(), family_id=family_id
        )
        return TrainingBaseCheckpointListResponse(
            schema_version=1,
            family_id=family_id,
            checkpoints=[
                TrainingBaseCheckpointReference.model_validate(item.to_dict())
                for item in checkpoints
            ],
            download_available=False,
            acquisitions=[],
        )
    return legacy.trainer_base_checkpoints(family_id)


@router.post(
    "/base-checkpoint/validate", response_model=TrainingBaseCheckpointReference
)
def trainer_validate_base_checkpoint(
    body: TrainingBaseCheckpointRequest,
) -> TrainingBaseCheckpointReference:
    try:
        if body.family_id == SEGMENTATION_FAMILY_ID:
            result = validate_segmentation_checkpoint_reference(
                weights_root=get_weights_dir(),
                registry_id=body.registry_id,
                family_id=body.family_id,
                model_size=body.model_size,
                pretrained=body.pretrained,
            )
        else:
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


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_split_plan(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    return _snapshot_plan(body)


@router.post(
    "/snapshot-specification/validate",
    response_model=TrainingSnapshotPlanResponse,
)
def trainer_validate_snapshot_specification(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    if not body.expected_specification_digest:
        raise HTTPException(
            status_code=422,
            detail="The preview specification digest is required for finalization.",
        )
    return _snapshot_plan(body)


@router.post(
    "/snapshots/materialize",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_materialize_snapshot(
    body: TrainingSnapshotMaterializeRequest,
) -> TrainingSnapshotRecord:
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
        record = _task_materializer().submit(
            finalized_specification=specification,
            planning_request=plan_body.model_dump(mode="json"),
            context_provider=lambda: _materialization_context(body.annotation_source),
            revalidate=lambda: _snapshot_plan_payload(plan_body),
        )
        return TrainingSnapshotRecord.model_validate(record)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SPECIFICATION_STALE", "message": str(exc)},
        ) from exc
    except SnapshotMaterializationError as exc:
        raise legacy._materialization_error(exc) from exc


@router.post(
    "/snapshots/{snapshot_id}/retry",
    response_model=TrainingSnapshotRecord,
    status_code=202,
)
def trainer_retry_snapshot(snapshot_id: str) -> TrainingSnapshotRecord:
    try:
        service = _task_materializer()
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
        result = service.submit(
            finalized_specification=record.get("finalized_specification", {}),
            planning_request=request.model_dump(mode="json"),
            context_provider=lambda: _materialization_context(request.annotation_source),
            revalidate=lambda: _snapshot_plan_payload(request),
        )
        return TrainingSnapshotRecord.model_validate(result)
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SPECIFICATION_STALE", "message": str(exc)},
        ) from exc
    except SnapshotMaterializationError as exc:
        raise legacy._materialization_error(exc) from exc


@router.post(
    "/local-training-preflight",
    response_model=TrainingRealPreflightResponse,
)
def trainer_real_training_preflight(
    body: TrainingRealPreflightRequest,
) -> TrainingRealPreflightResponse:
    try:
        service = _task_materializer()
        record = service.registry.get_internal(body.snapshot_id)
        if not record or record.get("state") != READY:
            raise LocalExecutionError(
                "SNAPSHOT_NOT_READY",
                "Only a verified READY snapshot may be used for real training.",
            )
        snapshot_dir = contained_path(
            service.snapshots_root, body.snapshot_id, must_exist=True
        )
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
            **legacy._active_inference_summary(),
            "unsaved_annotation_work": body.unsaved_annotation_work,
            "annotation_save_in_progress": body.annotation_save_in_progress,
            "unresolved_preview": body.unresolved_preview,
        }
        family_id = str(record.get("model_family_id") or "")
        if family_id == SEGMENTATION_FAMILY_ID:
            payload = segmentation_training_preflight(
                run_root=legacy._training_root() / "runs",
                snapshot_root=legacy._snapshot_root(),
                weights_root=get_weights_dir(),
                parameters=body.parameters,
                checkpoint_registry_id=body.checkpoint_reference_id,
                active_inference=inference,
                snapshot_record=record,
            )
        else:
            payload = real_training_preflight(
                run_root=legacy._training_root() / "runs",
                snapshot_root=legacy._snapshot_root(),
                weights_root=get_weights_dir(),
                parameters=body.parameters,
                checkpoint_registry_id=body.checkpoint_reference_id,
                active_inference=inference,
                snapshot_record=record,
            )
        return TrainingRealPreflightResponse.model_validate(payload)
    except LocalExecutionError as exc:
        raise legacy._execution_error(exc) from exc

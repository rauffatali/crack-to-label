"""Snapshot Library, durable resume, and READY-snapshot reuse endpoints.

Routes here are intentionally unique and mounted ahead of the legacy Trainer
router.  The existing snapshot execution route remains the final authority for
READY integrity and sealed training configuration.
"""

from __future__ import annotations

from typing import Any, Mapping

from fastapi import APIRouter, HTTPException

from core.models.weights import get_weights_dir
from core.trainer.resumable_task_snapshot_materialization import (
    ResumableTaskAwareSnapshotMaterializationService,
    resumable_snapshot_metadata,
)
from core.trainer.segmentation_checkpoints import SEGMENTATION_FAMILY_ID
from core.trainer.snapshot_execution import load_snapshot_execution_configuration
from core.trainer.snapshot_materialization import (
    ACTIVE_STATES,
    FAILED,
    INTERRUPTED,
    READY,
    SnapshotMaterializationError,
    contained_path,
    verify_snapshot_directory,
)
from core.trainer.task_local_execution import TaskAwareLocalRunService

from ..schemas import TrainingSnapshotPlanRequest
from . import trainer as legacy
from . import trainer_task_dispatch as task


router = APIRouter(prefix="/api/trainer", tags=["trainer"])

_UNSAFE_RESTART_CODES = frozenset({
    "SPECIFICATION_STALE",
    "SPECIFICATION_CHANGED_DURING_MATERIALIZATION",
    "SOURCE_MUTATED_OR_DIGEST_MISMATCH",
    "SOURCE_ANNOTATION_DIGEST_MISMATCH",
    "CANDIDATE_CHANGED",
    "CANDIDATE_INTEGRITY_MISSING",
    "SEGMENTATION_GEOMETRY_INVALID",
    "UNRESOLVED_LABEL",
    "SNAPSHOT_ID_CONFLICT",
    "REPARSE_POINT_REJECTED",
    "RESUME_JOURNAL_INVALID",
    "RESUME_SPECIFICATION_MISMATCH",
})


def initialize_resumable_snapshot_services() -> None:
    """Install the resumable subclass without changing public Trainer contracts."""
    snapshot_root = legacy._snapshot_root().absolute()
    training_root = legacy._training_root()
    snapshot_key = str(snapshot_root)
    training_key = str(training_root)
    with legacy._MATERIALIZERS_LOCK:
        materializer = legacy._MATERIALIZERS.get(snapshot_key)
        replaced = not isinstance(
            materializer, ResumableTaskAwareSnapshotMaterializationService
        )
        if replaced:
            if materializer is not None:
                materializer.close(wait=True)
            materializer = ResumableTaskAwareSnapshotMaterializationService(snapshot_root)
            legacy._MATERIALIZERS[snapshot_key] = materializer

            # A run service retains a registry object. Rebuild it only when the
            # materializer itself changed; normal Snapshot Library polling must
            # never disturb a running training service.
            previous_run_service = legacy._RUN_SERVICES.pop(training_key, None)
            if previous_run_service is not None:
                previous_run_service.close()
            legacy._RUN_SERVICES[training_key] = TaskAwareLocalRunService(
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
        elif training_key not in legacy._RUN_SERVICES:
            legacy._RUN_SERVICES[training_key] = TaskAwareLocalRunService(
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


def _service() -> ResumableTaskAwareSnapshotMaterializationService:
    initialize_resumable_snapshot_services()
    service = task._task_materializer()
    if not isinstance(service, ResumableTaskAwareSnapshotMaterializationService):
        raise RuntimeError("Resumable snapshot service is unavailable.")
    return service


def _is_resumable_family(record: Mapping[str, Any]) -> bool:
    return str(record.get("model_family_id") or "") == SEGMENTATION_FAMILY_ID


def _safe_restart_from_zero(record: Mapping[str, Any]) -> bool:
    """Allow an interrupted early phase to continue even before a journal exists."""
    if not _is_resumable_family(record):
        return False
    state = str(record.get("state") or "")
    if state not in {INTERRUPTED, FAILED}:
        return False
    if str(record.get("failure_code") or "") in _UNSAFE_RESTART_CODES:
        return False
    return isinstance(record.get("request"), Mapping) and isinstance(
        record.get("finalized_specification"), Mapping
    )


def _safe_stage_label(record: Mapping[str, Any], resume_phase: str | None) -> str:
    state = str(record.get("state") or "")
    current = str(record.get("current_stage") or "")
    if state == READY:
        return "Ready to train"
    if current == "pausing":
        return "Pausing…"
    if current == "paused":
        return "Paused"
    if state == INTERRUPTED:
        return "Interrupted"
    if state == FAILED and resume_phase:
        return "Needs attention · resumable"
    if current:
        return current.replace("_", " ").strip().title()
    return state.replace("_", " ").strip().title()


def _library_record(
    service: ResumableTaskAwareSnapshotMaterializationService,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = resumable_snapshot_metadata(service.snapshots_root, record)
    resumable = bool(
        _is_resumable_family(record)
        and (metadata["resumable"] or _safe_restart_from_zero(record))
    )
    state = str(record.get("state") or "")
    current_stage = str(record.get("current_stage") or "")
    ready = state == READY and record.get("integrity_status") == "verified"
    final_exists = False
    if ready:
        try:
            final_exists = contained_path(
                service.snapshots_root, str(record["snapshot_id"])
            ).is_dir()
        except SnapshotMaterializationError:
            final_exists = False
    compatible = bool(ready and final_exists)

    # Make every state map to exactly one action. A cooperative pause request is
    # a transition, not another opportunity to click Pause. Only segmentation
    # materialization has durable item-level resume checkpoints today.
    if current_stage == "pausing" or state == "CANCELLING":
        primary_action = "none"
    elif compatible:
        primary_action = "train"
    elif resumable:
        primary_action = "resume"
    elif state in ACTIVE_STATES and _is_resumable_family(record):
        primary_action = "pause"
    else:
        primary_action = "none"

    total_candidates = max(0, int(record.get("candidate_count", 0)))
    completed_candidates = int(metadata.get("completed_candidates", 0))
    if ready:
        completed_candidates = total_candidates
    progress = (
        min(1.0, completed_candidates / total_candidates)
        if total_candidates > 0
        else (1.0 if ready else 0.0)
    )
    return {
        **service.registry.public_record(record),
        "resumable": resumable,
        "resume_phase": metadata.get("resume_phase") or (
            "start" if resumable and not metadata["resumable"] else None
        ),
        "completed_candidates": completed_candidates,
        "progress": progress,
        "compatible_for_training": compatible,
        "primary_action": primary_action,
        "stage_label": _safe_stage_label(record, metadata.get("resume_phase")),
    }


def _snapshot_details(
    service: ResumableTaskAwareSnapshotMaterializationService,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    result = _library_record(service, record)
    specification = dict(record.get("finalized_specification") or {})
    result["parameters"] = dict(specification.get("parameters") or {})
    result["class_map"] = list(specification.get("class_map") or [])
    result["base_checkpoint_reference"] = dict(
        specification.get("base_checkpoint_reference") or {}
    )
    result["representation_summary"] = dict(
        specification.get("representation_summary") or {}
    )
    result["split_policy"] = dict(specification.get("split_policy") or {})
    result["execution_configuration"] = None
    result["verification"] = None

    if result["compatible_for_training"]:
        snapshot_dir = contained_path(
            service.snapshots_root, str(record["snapshot_id"]), must_exist=True
        )
        verification = verify_snapshot_directory(snapshot_dir)
        result["verification"] = {
            "verified": bool(verification["verified"]),
            "content_digest": verification.get("content_digest"),
            "file_count": int(verification.get("file_count", 0)),
            "total_bytes": int(verification.get("total_bytes", 0)),
            "error": verification.get("error"),
        }
        if (
            verification["verified"]
            and verification.get("content_digest") == record.get("content_digest")
        ):
            result["execution_configuration"] = load_snapshot_execution_configuration(
                snapshot_dir=snapshot_dir,
                snapshot_record=record,
            )
        else:
            result["compatible_for_training"] = False
            result["primary_action"] = "none"
            result["stage_label"] = "Integrity check failed"
    return result


@router.get("/snapshot-library")
def trainer_snapshot_library() -> dict[str, Any]:
    """Return human-facing snapshot states without exposing internal paths."""
    service = _service()
    records = service.registry.all_internal()
    records.sort(
        key=lambda item: (
            str(item.get("updated_at", "")),
            str(item.get("snapshot_id", "")),
        ),
        reverse=True,
    )
    return {
        "schema_version": 1,
        "snapshots": [_library_record(service, record) for record in records],
    }


@router.get("/snapshot-library/{snapshot_id}")
def trainer_snapshot_details(snapshot_id: str) -> dict[str, Any]:
    service = _service()
    record = service.registry.get_internal(snapshot_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "SNAPSHOT_NOT_FOUND",
                "message": "The snapshot was not found.",
            },
        )
    try:
        return _snapshot_details(service, record)
    except SnapshotMaterializationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


@router.post("/snapshot-library/{snapshot_id}/pause")
def trainer_pause_snapshot(snapshot_id: str) -> dict[str, Any]:
    service = _service()
    record = service.registry.get_internal(snapshot_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "SNAPSHOT_NOT_FOUND",
                "message": "The snapshot was not found.",
            },
        )
    if not _is_resumable_family(record):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SNAPSHOT_PAUSE_UNSUPPORTED",
                "message": "Durable pause/resume is available for segmentation snapshots only.",
            },
        )
    try:
        service.pause(snapshot_id)
        record = service.registry.get_internal(snapshot_id)
        if record is None:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
            )
        legacy.logger.info(
            "Trainer snapshot pause requested snapshot=%s stage=%s",
            snapshot_id,
            record.get("current_stage"),
        )
        return _library_record(service, record)
    except SnapshotMaterializationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc


@router.post("/snapshot-library/{snapshot_id}/resume")
def trainer_resume_snapshot(snapshot_id: str) -> dict[str, Any]:
    service = _service()
    record = service.registry.get_internal(snapshot_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "SNAPSHOT_NOT_FOUND",
                "message": "The snapshot was not found.",
            },
        )
    if not _is_resumable_family(record):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SNAPSHOT_RESUME_UNSUPPORTED",
                "message": "Durable resume is available for segmentation snapshots only.",
            },
        )
    request_payload = record.get("request")
    specification = record.get("finalized_specification")
    if not isinstance(request_payload, Mapping) or not isinstance(specification, Mapping):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SNAPSHOT_NOT_RESUMABLE",
                "message": "The saved snapshot has no resumable planning context.",
            },
        )
    try:
        body = TrainingSnapshotPlanRequest.model_validate(dict(request_payload))
        resumable = resumable_snapshot_metadata(service.snapshots_root, record)
        if resumable["resumable"]:
            service.resume(
                snapshot_id,
                context_provider=lambda: task._materialization_context(
                    body.annotation_source
                ),
                revalidate=lambda: task._snapshot_plan_payload(body),
            )
            mode = "checkpoint"
        elif _safe_restart_from_zero(record):
            # The interruption happened before the first durable candidate
            # boundary. Reuse the exact same snapshot identity/specification and
            # continue from its initial safe boundary instead of forcing the
            # user through the Trainer wizard again.
            service.submit(
                finalized_specification=dict(specification),
                planning_request=body.model_dump(mode="json"),
                context_provider=lambda: task._materialization_context(
                    body.annotation_source
                ),
                revalidate=lambda: task._snapshot_plan_payload(body),
            )
            mode = "start"
        else:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_RESUMABLE",
                "This snapshot has no safe resumable preparation state.",
            )
        refreshed = service.registry.get_internal(snapshot_id)
        if refreshed is None:
            raise SnapshotMaterializationError(
                "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
            )
        legacy.logger.info(
            "Trainer snapshot resumed snapshot=%s mode=%s completed_candidates=%s",
            snapshot_id,
            mode,
            resumable.get("completed_candidates", 0),
        )
        return _library_record(service, refreshed)
    except SnapshotMaterializationError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.safe_message},
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        legacy.logger.exception("Snapshot resume failed")
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SNAPSHOT_RESUME_FAILED",
                "message": "Snapshot preparation could not be resumed safely.",
            },
        ) from exc

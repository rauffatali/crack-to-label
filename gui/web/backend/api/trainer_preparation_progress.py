"""Real-time progress for long Trainer split/specification preparation.

The existing planning functions are intentionally side-effect free and synchronous.
This adapter keeps that contract intact while exposing honest progress to the web UI.
Image-by-image work reports a real processed/total counter; non-iterative work reports
named stages without fabricating a percentage.

Finalized specifications are persisted under the app-managed Trainer root. Snapshot
materialization can therefore create its durable background job immediately instead
of recomputing the entire specification inside the materialization HTTP request.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping

from fastapi import APIRouter, HTTPException

from core.models.weights import get_weights_dir
from core.trainer import segmentation_snapshot_specification as segmentation_spec
from core.trainer import snapshot_specification as detection_spec
from core.trainer.checkpoints import CheckpointReferenceError
from core.trainer.readiness import SOURCE_DATASET
from core.trainer.snapshot_specification import SnapshotPlanningError
from models.train.ultralytics import SEGMENTATION_FAMILY_ID

from ..schemas import (
    TrainingSnapshotPlanRequest,
    TrainingSnapshotPlanResponse,
)
from . import trainer as legacy
from . import trainer_task_dispatch as task_dispatch


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
_PROGRESS_LOCK = threading.RLock()
_PLANNING_LOCK = threading.RLock()
_FINALIZED_STORE_LOCK = threading.RLock()

_PROGRESS: dict[str, Any] = {
    "active": False,
    "operation": None,
    "stage": None,
    "processed": None,
    "total": None,
    "current": None,
    "started_at": None,
    "updated_at": None,
    "completed_at": None,
    "success": None,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _begin(operation: str, total: int) -> None:
    now = _now()
    with _PROGRESS_LOCK:
        _PROGRESS.update(
            active=True,
            operation=operation,
            stage="Preparing validated dataset index",
            processed=None,
            total=None,
            current=None,
            started_at=now,
            updated_at=now,
            completed_at=None,
            success=None,
        )


def _stage(
    stage: str,
    *,
    processed: int | None = None,
    total: int | None = None,
    current: int | None = None,
) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS.update(
            stage=stage,
            processed=processed,
            total=total,
            current=current,
            updated_at=_now(),
        )


def _finish(success: bool) -> None:
    now = _now()
    with _PROGRESS_LOCK:
        if success:
            _PROGRESS.update(
                stage="Preparation complete",
                processed=None,
                total=None,
                current=None,
            )
        _PROGRESS.update(
            active=False,
            success=success,
            updated_at=now,
            completed_at=now,
        )


@router.get("/preparation-progress")
def trainer_preparation_progress() -> dict[str, Any]:
    """Return a small thread-safe snapshot of the current preparation operation."""
    with _PROGRESS_LOCK:
        return dict(_PROGRESS)


def _finalized_store_root() -> Path:
    return legacy._training_root() / "finalized_specifications"


def _safe_specification_name(specification_id: str) -> str:
    value = str(specification_id)
    prefix = "snapshot-spec-"
    suffix = value.removeprefix(prefix)
    if not value.startswith(prefix) or len(suffix) != 24 or any(
        character not in "0123456789abcdef" for character in suffix
    ):
        raise ValueError("Invalid finalized specification identity.")
    return value


def store_finalized_specification(specification: Mapping[str, Any]) -> None:
    """Persist the exact server-produced frozen specification atomically."""
    specification_id = _safe_specification_name(str(specification.get("specification_id", "")))
    digest = str(specification.get("integrity", {}).get("specification_digest", ""))
    if not digest.startswith("sha256:") or len(digest) != 71:
        raise ValueError("Invalid finalized specification digest.")
    root = _finalized_store_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{specification_id}.json"
    temp = root / f".{specification_id}.{threading.get_ident()}.tmp"
    payload = {
        "schema_version": 1,
        "saved_at": _now(),
        "specification_id": specification_id,
        "specification_digest": digest,
        "specification": dict(specification),
    }
    with _FINALIZED_STORE_LOCK:
        try:
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def load_finalized_specification(
    specification_id: str,
    specification_digest: str,
) -> dict[str, Any]:
    """Load only an exact ID+digest pair produced by the finalization endpoint."""
    safe_id = _safe_specification_name(specification_id)
    path = _finalized_store_root() / f"{safe_id}.json"
    with _FINALIZED_STORE_LOCK:
        if not path.is_file():
            raise FileNotFoundError("Finalized specification is not available.")
        payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != 1
        or payload.get("specification_id") != safe_id
        or payload.get("specification_digest") != specification_digest
    ):
        raise ValueError("Finalized specification identity does not match the request.")
    specification = payload.get("specification")
    if not isinstance(specification, dict):
        raise ValueError("Finalized specification record is invalid.")
    if (
        specification.get("specification_id") != safe_id
        or specification.get("integrity", {}).get("specification_digest")
        != specification_digest
    ):
        raise ValueError("Finalized specification contents do not match the request.")
    return dict(specification)


def _patch(module: Any, name: str, replacement: Any, originals: dict[str, Any]) -> None:
    if hasattr(module, name):
        originals[name] = getattr(module, name)
        setattr(module, name, replacement)


def _instrumented_planner(
    body: TrainingSnapshotPlanRequest,
    operation: str,
) -> dict[str, Any]:
    """Run the existing planner while instrumenting its real work boundaries."""
    root, images, labels = task_dispatch._planning_session(body.annotation_source)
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

    segmentation = body.family_id == SEGMENTATION_FAMILY_ID
    module = segmentation_spec if segmentation else detection_spec
    planner: Callable[..., dict[str, Any]] = (
        segmentation_spec.plan_segmentation_snapshot_specification
        if segmentation
        else detection_spec.plan_snapshot_specification
    )
    candidate_name = "_segmentation_candidate" if segmentation else "_planning_candidate"
    total = len(body.selected_candidate_ids)

    # OpenCV can otherwise consume every logical core during mask/contour work.
    # Limit it only for the planning window, then restore its previous setting.
    cv2_module: Any | None = None
    previous_cv_threads: int | None = None
    try:
        import cv2 as _cv2  # type: ignore

        cv2_module = _cv2
        previous_cv_threads = int(_cv2.getNumThreads())
        _cv2.setNumThreads(1)
    except Exception:
        cv2_module = None
        previous_cv_threads = None

    # Temporary function instrumentation is serialized. The split single-flight
    # route already prevents duplicate expensive requests; this lock only protects
    # the temporary module patching below.
    with _PLANNING_LOCK:
        _begin(operation, total)
        originals: dict[str, Any] = {}
        processed = 0
        try:
            # Source readiness was already inspected while selecting/validating the
            # dataset. Reuse that session cache instead of rebuilding the entire
            # readiness report before image 1. Snapshot copy-time hashing remains
            # the authoritative live-byte safety boundary.
            if body.annotation_source == SOURCE_DATASET and hasattr(module, "build_readiness_report"):
                from . import trainer_readiness_dispatch as readiness_dispatch

                _stage("Reusing validated dataset index")
                cached_report = readiness_dispatch._full_source_report()

                def readiness_wrapper(*args: Any, **kwargs: Any) -> Any:
                    return cached_report

                _patch(module, "build_readiness_report", readiness_wrapper, originals)

            original_candidate = getattr(module, candidate_name)

            def candidate_wrapper(*args: Any, **kwargs: Any) -> Any:
                nonlocal processed
                current = min(total, processed + 1) if total else None
                _stage(
                    "Checking images and annotations",
                    processed=processed,
                    total=total,
                    current=current,
                )
                value = original_candidate(*args, **kwargs)
                processed += 1
                _stage(
                    "Checking images and annotations",
                    processed=processed,
                    total=total,
                    current=(min(total, processed + 1) if processed < total else None),
                )
                # Cooperative yield keeps health/progress requests responsive on
                # small CPU-only machines without materially extending the scan.
                time.sleep(0.01)
                return value

            _patch(module, candidate_name, candidate_wrapper, originals)

            for split_name in ("_generated_split", "_preserved_split", "frozen_candidate_membership"):
                if not hasattr(module, split_name):
                    continue
                original_split = getattr(module, split_name)

                def split_wrapper(*args: Any, __original: Any = original_split, **kwargs: Any) -> Any:
                    _stage("Building train/validation split")
                    return __original(*args, **kwargs)

                _patch(module, split_name, split_wrapper, originals)

            if hasattr(module, "_coverage"):
                original_coverage = getattr(module, "_coverage")

                def coverage_wrapper(*args: Any, **kwargs: Any) -> Any:
                    _stage("Checking class coverage")
                    return original_coverage(*args, **kwargs)

                _patch(module, "_coverage", coverage_wrapper, originals)

            checkpoint_name = (
                "validate_segmentation_checkpoint_reference"
                if segmentation
                else "validate_base_checkpoint_reference"
            )
            if hasattr(module, checkpoint_name):
                original_checkpoint = getattr(module, checkpoint_name)

                def checkpoint_wrapper(*args: Any, **kwargs: Any) -> Any:
                    _stage("Checking model files")
                    return original_checkpoint(*args, **kwargs)

                _patch(module, checkpoint_name, checkpoint_wrapper, originals)

            if hasattr(module, "_storage_preflight"):
                original_storage = getattr(module, "_storage_preflight")

                def storage_wrapper(*args: Any, **kwargs: Any) -> Any:
                    _stage("Checking available storage")
                    return original_storage(*args, **kwargs)

                _patch(module, "_storage_preflight", storage_wrapper, originals)

            result = planner(**common)
            _stage("Final checks")
            _finish(True)
            return result
        except Exception:
            _finish(False)
            raise
        finally:
            for name, original in originals.items():
                setattr(module, name, original)
            if cv2_module is not None and previous_cv_threads is not None:
                try:
                    cv2_module.setNumThreads(previous_cv_threads)
                except Exception:
                    pass


def _run(body: TrainingSnapshotPlanRequest, operation: str) -> TrainingSnapshotPlanResponse:
    try:
        return TrainingSnapshotPlanResponse.model_validate(
            _instrumented_planner(body, operation)
        )
    except (SnapshotPlanningError, CheckpointReferenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        legacy.logger.exception("Progress-aware Trainer preparation failed")
        raise HTTPException(
            status_code=409,
            detail="Training preparation could not be completed against current data.",
        ) from exc


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_split_plan_with_progress(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    return _run(body, "Preparing training split")


@router.post(
    "/snapshot-specification/validate",
    response_model=TrainingSnapshotPlanResponse,
)
def trainer_finalize_with_progress(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    if not body.expected_specification_digest:
        raise HTTPException(
            status_code=422,
            detail="The preview specification digest is required for finalization.",
        )
    result = _run(body, "Finalizing training data")
    if result.specification_state == "valid" and result.ready_for_materialization:
        try:
            store_finalized_specification(result.specification)
        except Exception as exc:
            legacy.logger.exception("Finalized Trainer specification could not be persisted")
            raise HTTPException(
                status_code=500,
                detail="Training data was finalized but could not be saved safely. Please finalize again.",
            ) from exc
    return result

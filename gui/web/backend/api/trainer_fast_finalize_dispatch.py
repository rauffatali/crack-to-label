"""Single authoritative route for expensive Trainer split preparation and fast finalization.

A segmentation split can take minutes on CPU-only machines. This module owns the
lifecycle while keeping the HTTP server responsive:

1. wait until a required pretrained checkpoint identity is resolved;
2. run one identical split request in a background worker thread;
3. let duplicate callers await that same asyncio task without occupying thread-pool workers;
4. cache the exact server-produced prepared plan;
5. finalize that exact plan without rescanning the dataset.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException

from ..schemas import TrainingSnapshotPlanRequest, TrainingSnapshotPlanResponse
from . import trainer as legacy
from . import trainer_preparation_progress as preparation_progress
from . import trainer_ux_diagnostics as diagnostics

router = APIRouter(prefix="/api/trainer", tags=["trainer"])
_CACHE_LOCK = threading.RLock()
_PREPARED: dict[str, dict[str, Any]] = {}

# Async endpoints execute on one event loop. Only the CPU-heavy owner task uses a
# worker thread; duplicate HTTP callers await the same task and therefore do not
# consume FastAPI/AnyIO thread-pool capacity while preparation is running.
_INFLIGHT: dict[str, asyncio.Task[TrainingSnapshotPlanResponse]] = {}


def _semantic_request(body: TrainingSnapshotPlanRequest) -> dict[str, Any]:
    return {
        "family_id": body.family_id,
        "adapter_id": body.adapter_id,
        "annotation_source": body.annotation_source,
        "selected_candidate_ids": sorted(str(value) for value in body.selected_candidate_ids),
        "parameters": body.parameters,
        "draft_digest": body.draft_digest,
        "split_policy": body.split_policy,
        "base_checkpoint_registry_id": body.base_checkpoint_registry_id,
    }


def _semantic_key(body: TrainingSnapshotPlanRequest) -> str:
    return json.dumps(
        _semantic_request(body),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _diagnostic_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _log(event: str, key: str, **extra: Any) -> None:
    try:
        diagnostics.append_backend_diagnostic(
            {
                "event": event,
                "source": "trainer-split",
                "request_key": _diagnostic_key(key),
                **extra,
            }
        )
    except Exception:
        # Diagnostics must never break Trainer execution.
        legacy.logger.debug("Trainer split diagnostic write failed", exc_info=True)


def _progress_watchdog(stop: threading.Event, key: str) -> None:
    """Persist a bounded heartbeat so a future stall has an exact last-known stage."""
    while not stop.wait(15.0):
        try:
            with preparation_progress._PROGRESS_LOCK:
                state = dict(preparation_progress._PROGRESS)
            _log(
                "split-progress-heartbeat",
                key,
                operation=state.get("operation"),
                stage=state.get("stage"),
                processed=state.get("processed"),
                total=state.get("total"),
                active=state.get("active"),
                success=state.get("success"),
            )
        except Exception:
            legacy.logger.debug("Trainer split progress heartbeat failed", exc_info=True)


def remember_prepared_plan(body: TrainingSnapshotPlanRequest, result: TrainingSnapshotPlanResponse) -> None:
    if result.specification_state != "valid" or not result.ready_for_materialization:
        return
    digest = str(result.specification.get("integrity", {}).get("specification_digest", ""))
    if not digest:
        return
    with _CACHE_LOCK:
        _PREPARED[_semantic_key(body)] = {
            "digest": digest,
            "response": result.model_dump(mode="python"),
        }


def _cached_prepared_plan(body: TrainingSnapshotPlanRequest) -> TrainingSnapshotPlanResponse | None:
    with _CACHE_LOCK:
        cached = deepcopy(_PREPARED.get(_semantic_key(body)))
    if not cached:
        return None
    return TrainingSnapshotPlanResponse.model_validate(cached["response"])


def lookup_prepared_plan(body: TrainingSnapshotPlanRequest) -> TrainingSnapshotPlanResponse | None:
    expected = str(body.expected_specification_digest or "")
    if not expected:
        return None
    with _CACHE_LOCK:
        cached = deepcopy(_PREPARED.get(_semantic_key(body)))
    if not cached or cached.get("digest") != expected:
        return None
    return TrainingSnapshotPlanResponse.model_validate(cached["response"])


def _prepare_and_remember(
    body: TrainingSnapshotPlanRequest,
    key: str,
) -> TrainingSnapshotPlanResponse:
    started = time.perf_counter()
    stop_watchdog = threading.Event()
    watchdog = threading.Thread(
        target=_progress_watchdog,
        args=(stop_watchdog, key),
        name="trainer-split-diagnostics",
        daemon=True,
    )
    _log("split-planner-start", key, operation="Preparing training split", active=True)
    watchdog.start()
    try:
        result = preparation_progress._run(body, "Preparing training split")
        remember_prepared_plan(body, result)
        _log(
            "split-planner-complete",
            key,
            operation="Preparing training split",
            active=False,
            success=True,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return result
    except Exception as exc:
        _log(
            "split-planner-failed",
            key,
            operation="Preparing training split",
            active=False,
            success=False,
            duration_ms=round((time.perf_counter() - started) * 1000),
            error_type=type(exc).__name__,
        )
        raise
    finally:
        stop_watchdog.set()
        watchdog.join(timeout=0.2)


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
async def trainer_prepare_split_once(body: TrainingSnapshotPlanRequest) -> TrainingSnapshotPlanResponse:
    """Perform one expensive scan while duplicate callers await it asynchronously."""
    key = _semantic_key(body)
    _log("split-request", key)

    pretrained = body.parameters.get("pretrained", True) is not False
    if pretrained and not body.base_checkpoint_registry_id:
        _log("split-checkpoint-pending", key)
        raise HTTPException(
            status_code=409,
            detail={
                "code": "BASE_CHECKPOINT_PENDING",
                "message": (
                    "Waiting for the compatible local base checkpoint to be resolved. "
                    "No training-data scan has started."
                ),
            },
        )

    cached = _cached_prepared_plan(body)
    if cached is not None:
        _log("split-cache-hit", key)
        return cached

    task = _INFLIGHT.get(key)
    if task is None or task.done():
        task = asyncio.create_task(asyncio.to_thread(_prepare_and_remember, body, key))
        _INFLIGHT[key] = task
        _log("split-task-created", key)

        def cleanup(completed: asyncio.Task[TrainingSnapshotPlanResponse], *, request_key: str = key) -> None:
            if _INFLIGHT.get(request_key) is completed:
                _INFLIGHT.pop(request_key, None)
            _log("split-task-cleanup", request_key, success=not completed.cancelled() and completed.exception() is None)

        task.add_done_callback(cleanup)
    else:
        _log("split-task-joined", key)

    # Shield keeps one browser cancellation/refresh from cancelling the shared
    # preparation task for every other caller.
    return await asyncio.shield(task)


@router.post("/snapshot-specification/validate", response_model=TrainingSnapshotPlanResponse)
def trainer_finalize_prepared_specification(body: TrainingSnapshotPlanRequest) -> TrainingSnapshotPlanResponse:
    """Freeze the exact prepared plan without repeating its full dataset scan."""
    if not body.expected_specification_digest:
        raise HTTPException(
            status_code=422,
            detail="The preview specification digest is required for finalization.",
        )

    result = lookup_prepared_plan(body)
    if result is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PREPARED_PLAN_NOT_AVAILABLE",
                "message": (
                    "The prepared training plan is no longer available in this backend session. "
                    "Prepare the split once more before finalizing."
                ),
            },
        )

    try:
        preparation_progress.store_finalized_specification(result.specification)
    except Exception as exc:
        legacy.logger.exception("Finalized Trainer specification could not be persisted")
        raise HTTPException(
            status_code=500,
            detail="Training data was prepared but could not be frozen safely. Please finalize again.",
        ) from exc

    return result

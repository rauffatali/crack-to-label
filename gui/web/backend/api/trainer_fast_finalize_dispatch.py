"""Single authoritative route for expensive Trainer split preparation and fast finalization.

A training split is expensive for segmentation datasets because it scans the selected
images/masks and builds the frozen specification. This module owns that lifecycle:

1. wait until a required pretrained checkpoint identity is resolved;
2. run only one identical split request at a time and share its result;
3. cache the exact server-produced prepared plan;
4. finalize that exact plan without rescanning the dataset.

Keeping these responsibilities in one route avoids stacked /split/plan handlers and
ensures the expensive scan happens once per unchanged request.
"""

from __future__ import annotations

from copy import deepcopy
import json
import threading
from typing import Any

from fastapi import APIRouter, HTTPException

from ..schemas import TrainingSnapshotPlanRequest, TrainingSnapshotPlanResponse
from . import trainer as legacy
from . import trainer_preparation_progress as preparation_progress


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
_CACHE_LOCK = threading.RLock()
_PREPARED: dict[str, dict[str, Any]] = {}

# One CPU-heavy split planner at a time. Identical concurrent callers share the
# exact result. Different requests wait without touching the shared progress HUD.
_FLIGHT = threading.Condition(threading.RLock())
_active_key: str | None = None
_last_failed_key: str | None = None


def _semantic_request(body: TrainingSnapshotPlanRequest) -> dict[str, Any]:
    """Return only fields that define the prepared training specification."""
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


def remember_prepared_plan(
    body: TrainingSnapshotPlanRequest,
    result: TrainingSnapshotPlanResponse,
) -> None:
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


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_prepare_split_once(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    """Perform at most one expensive scan for an unchanged split request."""
    global _active_key, _last_failed_key

    # Resolve checkpoint identity before starting progress or touching the dataset.
    pretrained = body.parameters.get("pretrained", True) is not False
    if pretrained and not body.base_checkpoint_registry_id:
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

    key = _semantic_key(body)

    # A completed identical request is immediately reusable. Membership pagination
    # is not part of the scientific specification and the cached response is enough
    # for the guided workflow's current request.
    cached = _cached_prepared_plan(body)
    if cached is not None:
        return cached

    with _FLIGHT:
        while _active_key is not None:
            waiting_for_same = _active_key == key
            _FLIGHT.wait(timeout=1.0)
            cached = _cached_prepared_plan(body)
            if cached is not None:
                return cached
            if waiting_for_same and _last_failed_key == key:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "SPLIT_PREPARATION_FAILED",
                        "message": "The active training split preparation did not complete successfully.",
                    },
                )
        cached = _cached_prepared_plan(body)
        if cached is not None:
            return cached
        _active_key = key
        _last_failed_key = None

    try:
        result = preparation_progress._run(body, "Preparing training split")
        remember_prepared_plan(body, result)
        with _FLIGHT:
            _active_key = None
            _FLIGHT.notify_all()
        return result
    except Exception:
        with _FLIGHT:
            _last_failed_key = key
            _active_key = None
            _FLIGHT.notify_all()
        raise


@router.post("/snapshot-specification/validate", response_model=TrainingSnapshotPlanResponse)
def trainer_finalize_prepared_specification(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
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

"""Fast finalization for an already prepared Trainer snapshot specification.

Split preparation is the expensive operation: it reads annotations, resolves geometry,
hashes source files, builds the deterministic split, checks class coverage/checkpoints,
and estimates storage. Re-running that exact work during Finalize wastes several
minutes on CPU-only machines.

This router caches the server-produced prepared plan by its semantic request identity.
Finalize accepts only an exact request/digest match, persists that already-reviewed
specification, and returns without rescanning the dataset. Snapshot materialization
still performs the mandatory live revalidation in its durable background worker, so
this optimization removes duplicate work without weakening the safety boundary.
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
    """Perform the one expensive preparation scan and remember its exact result."""
    result = preparation_progress._run(body, "Preparing training split")
    remember_prepared_plan(body, result)
    return result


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

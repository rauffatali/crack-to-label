"""Single-flight coordinator for expensive Trainer split planning.

React state changes can legitimately issue the same split request more than once while
an earlier CPU-heavy request is still running. Running those requests independently
both wastes time and used to reset the shared progress HUD to 0% while the duplicate
waited on the planner lock.

This route is mounted before the legacy/progress split routes. One request owns the
expensive planner; identical concurrent callers wait for and reuse that exact result.
"""

from __future__ import annotations

import json
import threading
from typing import Any

from fastapi import APIRouter, HTTPException

from ..schemas import TrainingSnapshotPlanRequest, TrainingSnapshotPlanResponse
from . import trainer_preparation_progress as preparation_progress


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
_CONDITION = threading.Condition(threading.RLock())
_active_key: str | None = None
_last_key: str | None = None
_last_result: dict[str, Any] | None = None
_last_failed_key: str | None = None


def _request_key(body: TrainingSnapshotPlanRequest) -> str:
    return json.dumps(
        body.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@router.post("/split/plan", response_model=TrainingSnapshotPlanResponse)
def trainer_split_plan_singleflight(
    body: TrainingSnapshotPlanRequest,
) -> TrainingSnapshotPlanResponse:
    """Run one expensive planner for each exact request and share its result."""
    global _active_key, _last_key, _last_result, _last_failed_key

    pretrained = body.parameters.get("pretrained", True) is not False
    if pretrained and not body.base_checkpoint_registry_id:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "BASE_CHECKPOINT_PENDING",
                "message": (
                    "Waiting for the compatible local base checkpoint to be resolved. "
                    "The training split has not been scanned yet."
                ),
            },
        )

    key = _request_key(body)

    with _CONDITION:
        if _last_key == key and _last_result is not None:
            return TrainingSnapshotPlanResponse.model_validate(_last_result)

        # If another planner is active, do not touch the shared progress state.
        # Wait for it. When it is the same request, reuse its result rather than
        # starting the expensive scan a second time.
        while _active_key is not None:
            active_was_same = _active_key == key
            _CONDITION.wait(timeout=1.0)
            if _last_key == key and _last_result is not None:
                return TrainingSnapshotPlanResponse.model_validate(_last_result)
            if active_was_same and _last_failed_key == key:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "SPLIT_PREPARATION_FAILED",
                        "message": "The active training split preparation did not complete successfully.",
                    },
                )

        # Re-check after waiting because a different request may have completed.
        if _last_key == key and _last_result is not None:
            return TrainingSnapshotPlanResponse.model_validate(_last_result)
        _active_key = key
        _last_failed_key = None

    try:
        response = preparation_progress._run(body, "Preparing training split")
        payload = response.model_dump(mode="json")
        with _CONDITION:
            _last_key = key
            _last_result = payload
            _active_key = None
            _CONDITION.notify_all()
        return response
    except Exception:
        with _CONDITION:
            _last_failed_key = key
            _active_key = None
            _CONDITION.notify_all()
        raise

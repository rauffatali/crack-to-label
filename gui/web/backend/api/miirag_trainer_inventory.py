"""Read-only Human Loop inventory over the authoritative Trainer registry.

This route intentionally owns only GET /api/miirag/trainer-runs and is mounted
before the older trainer bridge route. Adoption remains in miirag_trainer_bridge,
where full artifact/checkpoint verification and dataset scoping are still enforced.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from core.trainer.local_execution import COMPLETED, REAL_EXECUTION_MODE
from core.trainer.segmentation_checkpoints import SEGMENTATION_FAMILY_ID
from . import miirag_trainer_bridge, trainer_task_dispatch


router = APIRouter(prefix="/api/miirag", tags=["miirag-trainer-inventory"])


def _summary(run: dict[str, Any], registered: dict[str, str]) -> dict[str, Any]:
    parameters = dict(run.get("parameters") or {})
    return {
        "run_id": run.get("run_id"),
        "display_name": run.get("display_name"),
        "snapshot_id": run.get("snapshot_id"),
        "status": run.get("status"),
        "completed_at": run.get("completed_at"),
        "model_family_id": run.get("model_family_id"),
        "model_size": parameters.get("model_size"),
        "epochs": parameters.get("epochs"),
        "image_size": parameters.get("image_size"),
        "batch_size": parameters.get("batch_size"),
        "device": parameters.get("device"),
        "best_metric": run.get("best_metric"),
        "checkpoint_state": run.get("checkpoint_state"),
        "registered_version": registered.get(str(run.get("run_id") or "")),
    }


def _registered_runs_if_configured() -> dict[str, str]:
    """Return dataset-scoped registrations when a Human Loop dataset exists.

    Trainer inventory itself is global to the local Trainer registry and must not
    require Human Loop configuration. Before a dataset is configured there cannot
    be a dataset-scoped Human Loop registration to hide, so an empty map is the
    correct representation.
    """

    try:
        human = miirag_trainer_bridge._service()
    except HTTPException as exc:
        if exc.status_code == 409:
            return {}
        raise
    return miirag_trainer_bridge._registered_trainer_runs(human)


@router.get("/trainer-runs")
def list_trainer_runs() -> dict[str, Any]:
    """List completed segmentation runs from the same durable registry as Trainer.

    Read the complete registry first instead of relying on a status-scoped query.
    Clean completed runs are passive state; startup repair has already handled any
    historical contradictory attempts. Full artifact verification and dataset
    binding remain deferred until the user explicitly chooses Use as V0.
    """

    registered = _registered_runs_if_configured()
    trainer_task_dispatch.initialize_task_aware_services()
    service = trainer_task_dispatch._task_run_service()

    runs: list[dict[str, Any]] = []
    for raw in service.registry.list_runs():
        if raw.get("status") != COMPLETED:
            continue
        if raw.get("execution_mode") != REAL_EXECUTION_MODE:
            continue
        if raw.get("model_family_id") != SEGMENTATION_FAMILY_ID:
            continue
        # Use the exact public projection used by Trainer so parameters/metrics
        # shown in Human Loop cannot drift from the Trainer library.
        runs.append(service.public_run(raw))

    runs.sort(
        key=lambda item: str(item.get("completed_at") or item.get("updated_at") or ""),
        reverse=True,
    )
    return {"runs": [_summary(run, registered) for run in runs]}

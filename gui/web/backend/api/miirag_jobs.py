"""Process-local background jobs for teammate-facing MIIRAG operations."""

from __future__ import annotations

from datetime import datetime, timezone
import threading
from typing import Any, Callable
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.miirag.project_training import train_configured_baseline
from core.miirag.project_workflow import prepare_configured_dataset


router = APIRouter(prefix="/api/miirag/jobs", tags=["miirag-jobs"])
_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}


class PrepareJobPayload(BaseModel):
    verify_files: bool = False
    rebuild_yolo: bool = False
    replace_split: bool = False


class TrainBaselineJobPayload(BaseModel):
    version_id: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "kind": job["kind"],
        "status": job["status"],
        "message": job.get("message"),
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "result": job.get("result"),
        "error": job.get("error"),
    }


def _running_job() -> dict[str, Any] | None:
    return next(
        (job for job in _JOBS.values() if job.get("status") in {"queued", "running"}),
        None,
    )


def _start(kind: str, message: str, operation: Callable[[], Any]) -> dict[str, Any]:
    with _LOCK:
        active = _running_job()
        if active is not None:
            raise ValueError(
                f"MIIRAG job '{active['kind']}' is already {active['status']}. Wait for it to finish."
            )
        job_id = uuid4().hex
        job = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "message": message,
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        _JOBS[job_id] = job

    def runner() -> None:
        with _LOCK:
            job["status"] = "running"
            job["started_at"] = _now()
        try:
            result = operation()
            payload = result.to_dict() if hasattr(result, "to_dict") else result
            with _LOCK:
                job["status"] = "succeeded"
                job["message"] = f"{kind} completed"
                job["result"] = payload
                job["finished_at"] = _now()
        except Exception as exc:
            with _LOCK:
                job["status"] = "failed"
                job["message"] = f"{kind} failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["finished_at"] = _now()

    threading.Thread(
        target=runner,
        daemon=True,
        name=f"miirag-{kind}-{job_id[:8]}",
    ).start()
    return _snapshot(job)


@router.get("")
def list_jobs() -> dict[str, Any]:
    with _LOCK:
        jobs = [_snapshot(job) for job in _JOBS.values()]
    jobs.sort(key=lambda item: item["created_at"], reverse=True)
    return {"jobs": jobs[:20]}


@router.get("/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="MIIRAG job not found.")
        return _snapshot(job)


@router.post("/prepare", status_code=202)
def start_prepare(body: PrepareJobPayload) -> dict[str, Any]:
    try:
        return _start(
            "prepare-dataset",
            "Auditing dataset and preparing the frozen baseline view",
            lambda: prepare_configured_dataset(
                verify_files=body.verify_files,
                rebuild_yolo=body.rebuild_yolo,
                replace_local_split=body.replace_split,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/train-v0", status_code=202)
def start_train_baseline(body: TrainBaselineJobPayload) -> dict[str, Any]:
    try:
        return _start(
            "train-v0",
            "Training and evaluating the configured V0 baseline",
            lambda: train_configured_baseline(version_id=body.version_id),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

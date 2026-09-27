"""Process-local background jobs for teammate-facing MIIRAG operations."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
from typing import Any, Callable
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.miirag.project_adaptation import create_configured_candidate
from core.miirag.project_evaluation import evaluate_configured_candidate
from core.miirag.project_training import train_configured_baseline
from core.miirag.project_workflow import prepare_configured_dataset


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/miirag/jobs", tags=["miirag-jobs"])
_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_ACTIVE_JOB_ID: str | None = None


class PrepareJobPayload(BaseModel):
    verify_files: bool = False
    rebuild_yolo: bool = False
    replace_split: bool = False


class TrainBaselineJobPayload(BaseModel):
    version_id: str | None = None
    retrain: bool = False


class CreateCandidateJobPayload(BaseModel):
    candidate_version: str | None = None
    batch_id: str | None = None


class EvaluateCandidateJobPayload(BaseModel):
    candidate_version: str | None = None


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
        "progress_percent": job.get("progress_percent"),
        "progress_stage": job.get("progress_stage"),
        "progress_current": job.get("progress_current"),
        "progress_total": job.get("progress_total"),
    }


def _start(
    kind: str,
    message: str,
    operation: Callable[..., Any],
    *,
    progress_operation: bool = False,
) -> dict[str, Any]:
    global _ACTIVE_JOB_ID
    with _LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active is not None and active.get("status") in {"queued", "running"}:
                raise ValueError(
                    f"MIIRAG job '{active['kind']}' is already {active['status']}. Wait for it to finish."
                )
            _ACTIVE_JOB_ID = None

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
            "progress_percent": 0.0,
            "progress_stage": "Queued",
            "progress_current": None,
            "progress_total": None,
        }
        _JOBS[job_id] = job
        _ACTIVE_JOB_ID = job_id

    def runner() -> None:
        global _ACTIVE_JOB_ID

        def update_progress(
            percent: float,
            stage: str,
            current: int | None = None,
            total: int | None = None,
        ) -> None:
            bounded = max(0.0, min(100.0, float(percent)))
            with _LOCK:
                job["progress_percent"] = bounded
                job["progress_stage"] = str(stage or "").strip() or job.get("progress_stage")
                job["progress_current"] = None if current is None else int(current)
                job["progress_total"] = None if total is None else int(total)

        with _LOCK:
            job["status"] = "running"
            job["started_at"] = _now()
            job["progress_percent"] = max(1.0, float(job.get("progress_percent") or 0.0))
            job["progress_stage"] = "Starting"
        try:
            result = operation(update_progress) if progress_operation else operation()
            payload = result.to_dict() if hasattr(result, "to_dict") else result
            with _LOCK:
                job["status"] = "succeeded"
                job["message"] = f"{kind} completed"
                job["result"] = payload
                job["progress_percent"] = 100.0
                job["progress_stage"] = "Completed"
                job["finished_at"] = _now()
        except Exception as exc:
            logger.exception("MIIRAG background job %s (%s) failed", kind, job_id)
            with _LOCK:
                job["status"] = "failed"
                job["message"] = f"{kind} failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["finished_at"] = _now()
        finally:
            with _LOCK:
                if _ACTIVE_JOB_ID == job_id:
                    _ACTIVE_JOB_ID = None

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
    kind = "retrain-v0" if body.retrain else "train-v0"
    message = (
        "Training a new versioned V0 baseline; the current active model remains available until success"
        if body.retrain
        else "Training, evaluating and registering the configured V0 baseline"
    )
    try:
        return _start(
            kind,
            message,
            lambda: train_configured_baseline(
                version_id=body.version_id,
                retrain=body.retrain,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/create-candidate", status_code=202)
def start_create_candidate(body: CreateCandidateJobPayload) -> dict[str, Any]:
    try:
        return _start(
            "create-v1-candidate",
            "Freezing ready feedback and training a non-active V1 candidate",
            lambda: create_configured_candidate(
                candidate_version=body.candidate_version,
                batch_id=body.batch_id,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/evaluate-candidate", status_code=202)
def start_evaluate_candidate(body: EvaluateCandidateJobPayload) -> dict[str, Any]:
    def operation(progress) -> Any:
        # Older Trainer-adopted V0 entries may reference a legacy split path
        # that was never materialized. Repair it from the immutable Trainer
        # snapshot before entering the core evaluation path.
        progress(4.0, "Checking Trainer baseline split")
        from .miirag_trainer_bridge import repair_trainer_baseline_split_for_evaluation

        repair_trainer_baseline_split_for_evaluation(body.candidate_version)
        return evaluate_configured_candidate(
            candidate_version=body.candidate_version,
            progress_callback=progress,
        )

    try:
        return _start(
            "evaluate-v1-candidate",
            "Comparing V1 on frozen validation and applying frozen promotion rules",
            operation,
            progress_operation=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

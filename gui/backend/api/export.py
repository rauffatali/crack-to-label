"""
Export endpoints.

POST /api/export/sync            - trigger dataset-wide export in a background thread
GET  /api/export/status/{job_id} - poll export-job progress
GET  /api/export/formats         - list supported export format identifiers

WebSocket (no prefix):
WS   /ws/export/{job_id}         - stream real-time progress for an export job
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from ..schemas import ExportRequest, JobResponse, JobStatus, SuccessResponse
from ..session import get_session
from ..services.annotation_persistence.save_coordination import dataset_export_lock

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/export", tags=["export"])
ws_router = APIRouter(tags=["export-ws"])

# Supported format identifiers (sync_dataset_exports flags).
#: Canonical set of recognised format strings (lowercase).
SUPPORTED_FORMATS: List[str] = [
    "yolo_bbox",
    "yolo_seg",
    "coco",
    "voc",
    "mask_binary",
    "mask_multiclass",
    "mask_instance",
    "mask_rgb",
    "metadata_json",
]


def _parse_formats(formats: List[str]) -> Dict[str, bool]:
    """Map user-supplied format strings to `sync_dataset_exports` boolean flags."""
    flags: Dict[str, bool] = {
        "export_yolo_bbox": False,
        "export_yolo_seg": False,
        "export_coco": False,
        "export_voc_bbox": False,
        "export_voc_seg": False,
        "export_mask_binary": False,
        "export_mask_multiclass": False,
        "export_mask_instance": False,
        "export_mask_instance_rgb": False,
        "export_metadata_json": True,
    }

    for fmt in formats:
        key = fmt.strip().lower()
        if key == "yolo_bbox":
            flags["export_yolo_bbox"] = True
        elif key == "yolo_seg":
            flags["export_yolo_seg"] = True
        elif key == "yolo":
            flags["export_yolo_bbox"] = True
            flags["export_yolo_seg"] = True
        elif key == "coco":
            flags["export_coco"] = True
        elif key == "voc_bbox":
            flags["export_voc_bbox"] = True
        elif key == "voc_seg":
            flags["export_voc_seg"] = True
        elif key == "voc":
            # Backward-compatible alias: enable both VOC outputs.
            flags["export_voc_bbox"] = True
            flags["export_voc_seg"] = True
        elif key == "mask_binary":
            flags["export_mask_binary"] = True
        elif key == "mask_multiclass":
            flags["export_mask_multiclass"] = True
        elif key == "mask_instance":
            flags["export_mask_instance"] = True
        elif key in ("mask_rgb", "mask_instance_rgb"):
            flags["export_mask_instance_rgb"] = True
        elif key == "metadata_json":
            flags["export_metadata_json"] = True
        else:
            logger.warning("Unknown export format '%s' – skipping.", fmt)

    return flags


# ---------------------------------------------------------------------------
# Core imports (wrapped so missing optional deps don't crash the server)
# ---------------------------------------------------------------------------

try:
    from core.io.export import sync_dataset_exports

    _EXPORT_OK = True
except ImportError as _e:
    logger.error("core.io.export import failed: %s", _e)
    _EXPORT_OK = False


# ---------------------------------------------------------------------------
# Background export worker
# ---------------------------------------------------------------------------


class _ExportCancelled(Exception):
    """Raised from the progress callback to stop an export before it writes."""


def _run_export(
    job_id: str,
    session,
    flags: Dict[str, bool],
    save_severity_annotations: bool,
    min_area: int,
    simplify_factor: float,
    source_dataset_id: Optional[str],
    mapping_version: str,
    taxonomy_version: str,
    protocol_version: str,
    annotation_release_version: str,
    expected_project_scope: Optional[str] = None,
) -> None:
    """Run `sync_dataset_exports` in a background thread and report progress."""

    def _update(**kwargs: Any) -> None:
        session.update_export_job(job_id, **kwargs)

    _update(progress=0.02, message="Starting export…", done=False, error=None)

    if not _EXPORT_OK:
        _update(
            progress=1.0,
            message="Export module not available.",
            done=True,
            error="core.io.export is not importable – check your environment.",
        )
        return

    # Pin the intended dataset before waiting on its export lock. Do not
    # hold the session lock while waiting: label changes acquire the dataset
    # lock first. Capture the current annotation view only after admission.
    with session._lock:
        if not session.is_loaded():
            _update(progress=1.0, message="No dataset loaded.", done=True,
                    error="No dataset is currently loaded in the session.")
            return
        dataset_path: str = str(session.dataset_path)
        if expected_project_scope is not None:
            from .trainer import _dataset_scope
            try:
                if _dataset_scope(session.dataset_path) != expected_project_scope:
                    raise ValueError("project changed")
            except (ValueError, OSError, RuntimeError):
                _update(progress=1.0, message="Project changed.", done=True, error="project_changed")
                return

    # ---- Progress callbacks ------------------------------------------------

    _progress_lock = threading.Lock()
    _last_pct: List[float] = [0.05]

    def _on_image_progress(current: int, total: int) -> None:
        # Per-image progress only runs while annotations are being read, so
        # stopping here leaves every output file untouched.
        job = session.get_export_job(job_id)
        if job is not None and job.get("cancel_requested"):
            raise _ExportCancelled()
        if total <= 0:
            return
        with _progress_lock:
            pct = 0.05 + 0.85 * (current / total)
            if pct > _last_pct[0]:
                _last_pct[0] = pct
        _update(
            progress=_last_pct[0],
            message=f"Exporting image {current}/{total}…",
        )

    def _on_split_stage(format_name: str, split_name: str) -> None:
        # Writing has started; a cancel request can no longer be honoured.
        _update(
            message=f"Exporting {format_name} ({split_name})…",
            cancellable=False,
        )

    # ---- Run sync ----------------------------------------------------------
    try:
        with dataset_export_lock(dataset_path):
            with session._lock:
                if not session.is_loaded() or str(session.dataset_path) != dataset_path:
                    _update(progress=1.0, message="Project changed.", done=True, error="project_changed")
                    return
                if expected_project_scope is not None:
                    try:
                        if _dataset_scope(session.dataset_path) != expected_project_scope:
                            raise ValueError("project changed")
                    except (ValueError, OSError, RuntimeError):
                        _update(progress=1.0, message="Project changed.", done=True, error="project_changed")
                        return
                image_files: List[str] = list(session.images)
                class_labels: List[str] = list(session.labels or [])
                total_images: int = len(image_files)
                in_memory_annotations: Dict[str, Any] = {}
                if session.app_state is not None:
                    try:
                        if session.controller is not None:
                            in_memory_annotations = session.controller.non_empty_annotations()
                        else:
                            in_memory_annotations = dict(session.app_state.annotations)
                    except Exception as exc:
                        logger.warning("Could not read in-memory annotations: %s", exc)
                        if expected_project_scope is not None:
                            _update(progress=1.0, message="Annotation view unavailable.", done=True,
                                    error="annotation_view_unavailable")
                            return
            _update(progress=0.05, message=f"Exporting {total_images} images…")
            results: List[Tuple[str, bool, Optional[Exception]]] = sync_dataset_exports(
            dataset_path=dataset_path,
            image_files=image_files,
            class_labels=class_labels,
            labels_from_dataset=bool(class_labels),
            in_memory_annotations=in_memory_annotations,
            export_yolo=flags["export_yolo_bbox"] or flags["export_yolo_seg"],
            export_yolo_bbox=flags["export_yolo_bbox"],
            export_yolo_seg=flags["export_yolo_seg"],
            export_coco=flags["export_coco"],
            export_voc=flags["export_voc_bbox"] or flags["export_voc_seg"],
            export_voc_bbox=flags["export_voc_bbox"],
            export_voc_seg=flags["export_voc_seg"],
            export_mask_binary=flags["export_mask_binary"],
            export_mask_multiclass=flags["export_mask_multiclass"],
            export_mask_instance=flags["export_mask_instance"],
            export_mask_instance_rgb=flags["export_mask_instance_rgb"],
            export_severity_annotations=save_severity_annotations,
            export_metadata_json=flags["export_metadata_json"],
            export_block_on_unresolved_review=True,
            generate_split_manifests=True,
            source_dataset_id=source_dataset_id,
            mapping_version=mapping_version,
            taxonomy_version=taxonomy_version,
            protocol_version=protocol_version,
            annotation_release_version=annotation_release_version,
            min_area=min_area,
            simplify_factor=simplify_factor,
            on_image_progress=_on_image_progress,
            on_split_stage=_on_split_stage,
        )
    except _ExportCancelled:
        logger.info("Export job %s cancelled before writing.", job_id)
        _update(
            progress=1.0,
            message="Export cancelled. Existing output files were not changed.",
            done=True,
            error="cancelled",
        )
        return
    except Exception as exc:
        logger.exception("sync_dataset_exports raised an exception for job %s", job_id)
        _update(
            progress=1.0,
            message="Export failed.",
            done=True,
            error=str(exc),
        )
        return

    # ---- Summarise results -------------------------------------------------
    failed_parts: List[str] = []
    for part_name, ok, exc in results:
        if not ok:
            err_msg = str(exc) if exc else "unknown error"
            failed_parts.append(f"{part_name}: {err_msg}")
            logger.warning("Export part '%s' failed: %s", part_name, err_msg)

    if failed_parts:
        error_summary = "; ".join(failed_parts)
        final_message = (
            f"Export completed with {len(failed_parts)} error(s): {error_summary}"
        )
        _update(
            progress=1.0,
            message=final_message,
            done=True,
            error=error_summary,
        )
    else:
        n_parts = len(results)
        _update(
            progress=1.0,
            message=(
                f"Export complete – {n_parts} format-split(s) written "
                f"for {total_images} image(s)."
            ),
            done=True,
            error=None,
        )


# ---------------------------------------------------------------------------
# GET /api/export/formats
# ---------------------------------------------------------------------------


@router.get("/formats")
def list_formats() -> dict:
    """Return the list of supported export format identifiers."""
    return {"formats": SUPPORTED_FORMATS}


# ---------------------------------------------------------------------------
# POST /api/export/sync
# ---------------------------------------------------------------------------


@router.post("/sync", response_model=JobResponse)
def start_export(body: ExportRequest) -> JobResponse:
    """Start an async export job and return a job_id for status/WS streaming."""
    session = get_session()

    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    if body.project_scope is not None:
        from .trainer import _dataset_scope
        with session._lock:
            try:
                if _dataset_scope(session.dataset_path) != body.project_scope:
                    raise ValueError("project changed")
            except (ValueError, OSError, RuntimeError) as exc:
                raise HTTPException(status_code=409, detail="project_changed") from exc

    if not body.formats:
        raise HTTPException(
            status_code=422, detail="At least one export format must be specified."
        )

    flags = _parse_formats(body.formats)
    any_enabled = any(flags.values())
    if not any_enabled:
        raise HTTPException(
            status_code=422,
            detail=(
                f"None of the provided formats are recognised. "
                f"Supported: {SUPPORTED_FORMATS}"
            ),
        )

    # Read simplify factor from session mask settings
    mask_settings = session.get_mask_settings()
    polygon_detail: float = float(mask_settings.get("polygon_detail", 0.1))
    simplify_factor: float = max(0.0, polygon_detail / 1000.0)

    ai_settings = session.get_ai_settings()
    min_area: int = int(ai_settings.get("min_area", 0))

    # Create job entry
    job_id: str = str(uuid.uuid4())
    enabled_parts = [k for k, v in flags.items() if v]
    session.create_export_job(
        job_id,
        progress=0.0,
        message=f"Queued… formats={body.formats} flags={enabled_parts}",
        done=False,
        error=None,
        cancellable=True,
        cancel_requested=False,
    )

    # Spawn background thread
    thread = threading.Thread(
        target=_run_export,
        args=(
            job_id,
            session,
            flags,
            body.save_severity_annotations,
            min_area,
            simplify_factor,
            body.source_dataset_id,
            body.mapping_version,
            body.taxonomy_version,
            body.protocol_version,
            body.annotation_release_version,
            body.project_scope,
        ),
        daemon=True,
        name=f"export-{job_id[:8]}",
    )
    thread.start()

    logger.info(
        "Export job %s started for %d images with formats %s.",
        job_id,
        len(session.images),
        body.formats,
    )

    return JobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# GET /api/export/status/{job_id}
# ---------------------------------------------------------------------------


@router.get("/status/{job_id}", response_model=JobStatus)
def export_status(job_id: str) -> JobStatus:
    """Poll export job status (404 if job_id is unknown)."""
    session = get_session()

    job = session.get_export_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Export job '{job_id}' not found.",
        )

    done = bool(job.get("done", False))
    return JobStatus(
        progress=float(job.get("progress", 0.0)),
        message=str(job.get("message", "")),
        done=done,
        error=job.get("error"),
        cancellable=bool(
            not done and job.get("cancellable", False) and not job.get("cancel_requested", False)
        ),
    )


# ---------------------------------------------------------------------------
# POST /api/export/cancel/{job_id}
# ---------------------------------------------------------------------------


@router.post("/cancel/{job_id}", response_model=SuccessResponse)
def cancel_export(job_id: str) -> SuccessResponse:
    """Stop an export that is still reading annotations (nothing written yet)."""
    session = get_session()
    job = session.get_export_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Export job '{job_id}' not found.")
    if job.get("done", False):
        raise HTTPException(status_code=409, detail="The export has already finished.")
    if not job.get("cancellable", False):
        raise HTTPException(
            status_code=409,
            detail="The export is already writing files and can no longer be cancelled.",
        )
    session.update_export_job(job_id, cancel_requested=True, message="Cancelling export…")
    return SuccessResponse(success=True, message="Cancelling export…")


# ---------------------------------------------------------------------------
# GET /api/export/jobs
# ---------------------------------------------------------------------------


@router.get("/jobs")
def list_jobs() -> dict:
    """Return a summary of all export jobs in the current session."""
    session = get_session()
    with session._lock:
        jobs = {
            jid: {
                "progress": float(j.get("progress", 0.0)),
                "message": str(j.get("message", "")),
                "done": bool(j.get("done", False)),
                "error": j.get("error"),
            }
            for jid, j in session.export_jobs.items()
        }
    return {"jobs": jobs}


# ---------------------------------------------------------------------------
# DELETE /api/export/jobs/{job_id}
# ---------------------------------------------------------------------------


@router.delete("/jobs/{job_id}", response_model=SuccessResponse)
def delete_job(job_id: str) -> SuccessResponse:
    """Remove a completed (or failed) export job from the session."""
    session = get_session()
    with session._lock:
        if job_id not in session.export_jobs:
            raise HTTPException(
                status_code=404,
                detail=f"Export job '{job_id}' not found.",
            )
        entry = session.export_jobs[job_id]
        if not entry.get("done", False):
            raise HTTPException(
                status_code=409,
                detail="Cannot remove a job that is still running.",
            )
        del session.export_jobs[job_id]

    return SuccessResponse(success=True, message=f"Job '{job_id}' removed.")


# ---------------------------------------------------------------------------
# WebSocket: /ws/export/{job_id}
# ---------------------------------------------------------------------------


@ws_router.websocket("/ws/export/{job_id}")
async def ws_export_progress(websocket: WebSocket, job_id: str) -> None:
    """Stream export progress for job_id as JSON messages; closes when done."""
    await websocket.accept()

    session = get_session()

    # Verify the job exists before streaming
    with session._lock:
        job_exists = job_id in session.export_jobs

    if not job_exists:
        await websocket.send_json(
            {
                "job_id": job_id,
                "progress": 0.0,
                "message": "Job not found.",
                "done": True,
                "error": f"Export job '{job_id}' does not exist.",
            }
        )
        await websocket.close()
        return

    try:
        while True:
            job = session.get_export_job(job_id)

            if job is None:
                await websocket.send_json(
                    {
                        "job_id": job_id,
                        "progress": 1.0,
                        "message": "Job removed.",
                        "done": True,
                        "error": None,
                    }
                )
                break

            payload = {
                "job_id": job_id,
                "progress": float(job.get("progress", 0.0)),
                "message": str(job.get("message", "")),
                "done": bool(job.get("done", False)),
                "error": job.get("error"),
            }

            await websocket.send_json(payload)

            if payload["done"]:
                # Send one final frame then close
                break

            await asyncio.sleep(0.25)

    except WebSocketDisconnect:
        logger.debug("/ws/export/%s: client disconnected", job_id)
    except Exception as exc:
        logger.warning("/ws/export/%s: unexpected error: %s", job_id, exc)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass

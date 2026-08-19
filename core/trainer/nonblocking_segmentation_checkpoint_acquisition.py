"""Non-blocking start wrapper for YOLO11 segmentation checkpoint acquisition.

The base acquisition service already downloads in a background worker, but its
``start`` method performs availability and destination checks synchronously
before the worker is registered.  On slower Windows storage / security scans,
those checks can exceed the browser request timeout even though the transfer
itself is designed to be asynchronous.

This wrapper registers the acquisition first and moves those potentially slow
checks into the worker.  The public API can therefore acknowledge the request
immediately and the existing polling UI remains the source of progress/state.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from .segmentation_checkpoint_acquisition import (
    SegmentationCheckpointAcquisitionError,
    SegmentationCheckpointAcquisitionService,
    _Job,
)
from .segmentation_checkpoints import segmentation_checkpoint_catalog_entry


class NonBlockingSegmentationCheckpointAcquisitionService(
    SegmentationCheckpointAcquisitionService
):
    """Register the job before any filesystem/hash preflight is performed."""

    @staticmethod
    def _job_public(job: _Job) -> dict[str, Any]:
        metadata = segmentation_checkpoint_catalog_entry(job.model_size)
        return {
            "schema_version": 1,
            "acquisition_id": job.acquisition_id,
            "family_id": "yolo11-segmentation",
            "model_size": job.model_size,
            "registry_id": job.registry_id,
            "display_name": metadata["display_name"],
            "status": job.status,
            "progress": job.progress,
            "downloaded_bytes": job.downloaded_bytes,
            "total_bytes": job.total_bytes,
            "cancellable": job.status in {"downloading", "cancelling"},
            "retryable": job.status in {"failed", "cancelled"},
            "error_code": job.error_code,
            "safe_error_message": job.safe_error_message,
            "checkpoint": None,
        }

    def start(self, model_size: str) -> dict[str, Any]:
        model_size = self._validate_size(model_size)
        with self._lock:
            if self._closed:
                raise SegmentationCheckpointAcquisitionError(
                    "CHECKPOINT_ACQUISITION_UNAVAILABLE",
                    "Segmentation checkpoint acquisition is shutting down.",
                )
            current = self._jobs.get(model_size)
            if current and current.status in {"downloading", "cancelling"}:
                return self._job_public(current)

            metadata = segmentation_checkpoint_catalog_entry(model_size)
            job = _Job(
                acquisition_id=f"seg-checkpoint-{uuid.uuid4().hex}",
                model_size=model_size,
                registry_id=metadata["registry_id"],
                status="downloading",
                progress=0.0,
                downloaded_bytes=0,
                total_bytes=None,
                started_at=time.time(),
            )
            cancellation = threading.Event()
            thread = threading.Thread(
                target=self._preflight_then_run,
                args=(job, cancellation),
                name=f"seg-checkpoint-acquisition-{model_size}",
                daemon=True,
            )
            self._jobs[model_size] = job
            self._cancellations[model_size] = cancellation
            self._threads[model_size] = thread
            thread.start()
            return self._job_public(job)

    def _terminal_preflight_state(
        self,
        job: _Job,
        *,
        status: str,
        error_code: str | None = None,
        safe_error_message: str | None = None,
        downloaded_bytes: int = 0,
    ) -> None:
        with self._lock:
            job.status = status
            job.completed_at = time.time()
            job.error_code = error_code
            job.safe_error_message = safe_error_message
            if status == "available":
                job.progress = 1.0
                job.downloaded_bytes = max(0, int(downloaded_bytes))
                job.total_bytes = max(0, int(downloaded_bytes))
            self._cancellations.pop(job.model_size, None)
            self._threads.pop(job.model_size, None)

    def _preflight_then_run(self, job: _Job, cancellation: threading.Event) -> None:
        try:
            available = self._available(job.model_size)
            if available is not None:
                self._terminal_preflight_state(
                    job,
                    status="available",
                    downloaded_bytes=int(available.get("file_size_bytes") or 0),
                )
                return

            destination = self._destination(job.model_size)
            if destination.exists():
                self._terminal_preflight_state(
                    job,
                    status="failed",
                    error_code="CHECKPOINT_DESTINATION_CONFLICT",
                    safe_error_message=(
                        "The segmentation checkpoint file exists but is empty or unreadable. "
                        "Remove or repair it before retrying."
                    ),
                )
                return

            if cancellation.is_set():
                self._terminal_preflight_state(job, status="cancelled")
                return

            # The inherited worker owns the actual bounded HTTPS transfer,
            # hashing, atomic promotion, progress updates, and final cleanup.
            self._run(job, cancellation)
        except SegmentationCheckpointAcquisitionError as exc:
            self._terminal_preflight_state(
                job,
                status="failed",
                error_code=exc.code,
                safe_error_message=exc.safe_message,
            )
        except Exception:
            self._terminal_preflight_state(
                job,
                status="failed",
                error_code="CHECKPOINT_ACQUISITION_FAILED",
                safe_error_message=(
                    "The segmentation checkpoint could not be prepared for download safely."
                ),
            )

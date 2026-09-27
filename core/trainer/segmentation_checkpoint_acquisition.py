"""Explicit app-owned acquisition of allowlisted YOLO11 segmentation weights.

The training worker remains fully offline.  A user action may download Nano or
Small segmentation weights from the fixed Ultralytics release asset path into
an attempt-owned partial file.  The completed bytes are SHA-256 hashed before
an atomic no-overwrite promotion to the task-specific checkpoint catalog.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import os
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid

from .segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    segmentation_checkpoint_catalog_entry,
    validate_segmentation_checkpoint_reference,
)


ACQUIRABLE_MODEL_SIZES = ("nano", "small")
_ASSET_VERSION = "v8.3.0"
_ASSETS = {
    "nano": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt",
    "small": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt",
}
_ALLOWED_HOSTS = frozenset(
    {
        "github.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
_MAX_DOWNLOAD_BYTES = 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024


class SegmentationCheckpointAcquisitionError(ValueError):
    def __init__(self, code: str, safe_message: str) -> None:
        super().__init__(safe_message)
        self.code = code
        self.safe_message = safe_message


class _Cancelled(Exception):
    pass


@dataclass
class _Job:
    acquisition_id: str
    model_size: str
    registry_id: str
    status: str
    progress: float | None
    downloaded_bytes: int
    total_bytes: int | None
    started_at: float
    completed_at: float | None = None
    error_code: str | None = None
    safe_error_message: str | None = None


DownloadImplementation = Callable[
    [str, Path, Callable[[int, int | None], None], threading.Event],
    Mapping[str, Any] | None,
]


class _AllowlistedRedirectHandler(HTTPRedirectHandler):
    def __init__(self) -> None:
        super().__init__()
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(str(newurl))
        if (
            parsed.scheme.lower() != "https"
            or str(parsed.hostname or "").lower() not in _ALLOWED_HOSTS
            or self.redirect_count >= 10
        ):
            raise OSError("segmentation checkpoint redirect was not allowlisted")
        self.redirect_count += 1
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class SegmentationCheckpointAcquisitionService:
    def __init__(
        self,
        weights_root: Path,
        *,
        download_implementation: DownloadImplementation | None = None,
    ) -> None:
        self.weights_root = Path(weights_root).absolute()
        self._download = download_implementation or self._download_https
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._cancellations: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False

    @staticmethod
    def _validate_size(model_size: str) -> str:
        normalized = str(model_size or "").strip().lower()
        if normalized not in ACQUIRABLE_MODEL_SIZES:
            raise SegmentationCheckpointAcquisitionError(
                "CHECKPOINT_ACQUISITION_UNSUPPORTED",
                "Only YOLO11 Segmentation Nano and Small can be downloaded for local training.",
            )
        return normalized

    def _destination(self, model_size: str) -> Path:
        metadata = segmentation_checkpoint_catalog_entry(model_size)
        root = self.weights_root.resolve()
        destination = (root / metadata["filename"]).resolve()
        if destination.parent != root:
            raise SegmentationCheckpointAcquisitionError(
                "CHECKPOINT_DESTINATION_UNSAFE",
                "The segmentation checkpoint destination is outside the application weights folder.",
            )
        return destination

    def _available(self, model_size: str) -> dict[str, Any] | None:
        metadata = segmentation_checkpoint_catalog_entry(model_size)
        reference = validate_segmentation_checkpoint_reference(
            weights_root=self.weights_root,
            registry_id=metadata["registry_id"],
            family_id=SEGMENTATION_FAMILY_ID,
            model_size=model_size,
            pretrained=True,
        )
        if (
            reference.availability_status == "available"
            and reference.compatibility_status == "compatible"
            and reference.sha256
        ):
            return reference.to_dict()
        return None

    def _public(self, model_size: str) -> dict[str, Any]:
        metadata = segmentation_checkpoint_catalog_entry(model_size)
        with self._lock:
            job = self._jobs.get(model_size)
            payload = asdict(job) if job is not None and job.status != "available" else None
        if payload is not None:
            status = str(payload.pop("status"))
            payload.pop("started_at", None)
            payload.pop("completed_at", None)
            return {
                "schema_version": 1,
                **payload,
                "family_id": SEGMENTATION_FAMILY_ID,
                "display_name": metadata["display_name"],
                "status": status,
                "cancellable": status in {"downloading", "cancelling"},
                "retryable": status in {"failed", "cancelled"},
                "checkpoint": None,
            }
        available = self._available(model_size)
        if available is not None:
            return {
                "schema_version": 1,
                "acquisition_id": None,
                "family_id": SEGMENTATION_FAMILY_ID,
                "model_size": model_size,
                "registry_id": metadata["registry_id"],
                "display_name": metadata["display_name"],
                "status": "available",
                "progress": 1.0,
                "downloaded_bytes": available["file_size_bytes"],
                "total_bytes": available["file_size_bytes"],
                "cancellable": False,
                "retryable": False,
                "error_code": None,
                "safe_error_message": None,
                "checkpoint": available,
            }
        return {
            "schema_version": 1,
            "acquisition_id": None,
            "family_id": SEGMENTATION_FAMILY_ID,
            "model_size": model_size,
            "registry_id": metadata["registry_id"],
            "display_name": metadata["display_name"],
            "status": "missing",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": None,
            "cancellable": False,
            "retryable": False,
            "error_code": None,
            "safe_error_message": None,
            "checkpoint": None,
        }

    def list_states(self, family_id: str) -> tuple[dict[str, Any], ...]:
        if family_id != SEGMENTATION_FAMILY_ID:
            return ()
        return tuple(self._public(size) for size in ACQUIRABLE_MODEL_SIZES)

    def start(self, model_size: str) -> dict[str, Any]:
        model_size = self._validate_size(model_size)
        if self._available(model_size) is not None:
            return self._public(model_size)
        destination = self._destination(model_size)
        if destination.exists():
            raise SegmentationCheckpointAcquisitionError(
                "CHECKPOINT_DESTINATION_CONFLICT",
                "The segmentation checkpoint file exists but is empty or unreadable. Remove or repair it before retrying.",
            )
        with self._lock:
            if self._closed:
                raise SegmentationCheckpointAcquisitionError(
                    "CHECKPOINT_ACQUISITION_UNAVAILABLE",
                    "Segmentation checkpoint acquisition is shutting down.",
                )
            current = self._jobs.get(model_size)
            if current and current.status in {"downloading", "cancelling"}:
                return self._public(model_size)
            acquisition_id = f"seg-checkpoint-{uuid.uuid4().hex}"
            metadata = segmentation_checkpoint_catalog_entry(model_size)
            job = _Job(
                acquisition_id=acquisition_id,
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
                target=self._run,
                args=(job, cancellation),
                name=f"seg-checkpoint-acquisition-{model_size}",
                daemon=True,
            )
            self._jobs[model_size] = job
            self._cancellations[model_size] = cancellation
            self._threads[model_size] = thread
            thread.start()
        return self._public(model_size)

    def cancel(self, model_size: str) -> dict[str, Any]:
        model_size = self._validate_size(model_size)
        with self._lock:
            job = self._jobs.get(model_size)
            cancellation = self._cancellations.get(model_size)
            if job is None or cancellation is None or job.status not in {"downloading", "cancelling"}:
                raise SegmentationCheckpointAcquisitionError(
                    "CHECKPOINT_ACQUISITION_NOT_ACTIVE",
                    "No active segmentation checkpoint download can be cancelled.",
                )
            job.status = "cancelling"
            cancellation.set()
        return self._public(model_size)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            events = tuple(self._cancellations.values())
            threads = tuple(self._threads.values())
        for event in events:
            event.set()
        for thread in threads:
            thread.join(timeout=2)

    def _progress(self, job: _Job, downloaded: int, total: int | None) -> None:
        with self._lock:
            job.downloaded_bytes = max(0, int(downloaded))
            job.total_bytes = int(total) if total is not None else None
            job.progress = (
                min(1.0, job.downloaded_bytes / job.total_bytes)
                if job.total_bytes and job.total_bytes > 0
                else None
            )

    def _run(self, job: _Job, cancellation: threading.Event) -> None:
        metadata = segmentation_checkpoint_catalog_entry(job.model_size)
        self.weights_root.mkdir(parents=True, exist_ok=True)
        destination = self._destination(job.model_size)
        temporary = self.weights_root / f".{metadata['filename']}.{job.acquisition_id}.part"
        try:
            self._download(
                _ASSETS[job.model_size],
                temporary,
                lambda downloaded, total: self._progress(job, downloaded, total),
                cancellation,
            )
            if cancellation.is_set():
                raise _Cancelled()
            if not temporary.is_file() or temporary.stat().st_size <= 0:
                raise OSError("download produced no segmentation checkpoint bytes")
            digest = hashlib.sha256()
            with temporary.open("rb") as handle:
                for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
                    digest.update(chunk)
            if not digest.hexdigest():
                raise OSError("segmentation checkpoint hash could not be calculated")
            # Atomic no-overwrite promotion. A concurrent destination wins and
            # this attempt fails rather than replacing unknown local bytes.
            os.link(temporary, destination)
            temporary.unlink(missing_ok=True)
            if self._available(job.model_size) is None:
                raise OSError("promoted segmentation checkpoint could not be registered")
            with self._lock:
                job.status = "available"
                job.progress = 1.0
                job.downloaded_bytes = destination.stat().st_size
                job.total_bytes = destination.stat().st_size
                job.completed_at = time.time()
                job.error_code = None
                job.safe_error_message = None
        except _Cancelled:
            temporary.unlink(missing_ok=True)
            with self._lock:
                job.status = "cancelled"
                job.completed_at = time.time()
                job.error_code = None
                job.safe_error_message = None
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            code = (
                exc.code
                if isinstance(exc, SegmentationCheckpointAcquisitionError)
                else "CHECKPOINT_ACQUISITION_FAILED"
            )
            message = (
                exc.safe_message
                if isinstance(exc, SegmentationCheckpointAcquisitionError)
                else "The segmentation checkpoint could not be downloaded safely."
            )
            with self._lock:
                job.status = "failed"
                job.completed_at = time.time()
                job.error_code = code
                job.safe_error_message = message
        finally:
            with self._lock:
                self._cancellations.pop(job.model_size, None)
                self._threads.pop(job.model_size, None)

    @staticmethod
    def _download_https(
        url: str,
        destination: Path,
        progress: Callable[[int, int | None], None],
        cancellation: threading.Event,
    ) -> Mapping[str, Any]:
        parsed = urlparse(str(url))
        if parsed.scheme.lower() != "https" or str(parsed.hostname or "").lower() != "github.com":
            raise OSError("segmentation checkpoint source was not allowlisted")
        handler = _AllowlistedRedirectHandler()
        opener = build_opener(handler)
        request = Request(url, headers={"User-Agent": "crack-to-label-trainer/1.0"})
        downloaded = 0
        with opener.open(request, timeout=30) as response, destination.open("xb") as output:
            final = urlparse(str(response.geturl()))
            if final.scheme.lower() != "https" or str(final.hostname or "").lower() not in _ALLOWED_HOSTS:
                raise OSError("segmentation checkpoint final host was not allowlisted")
            content_length_text = response.headers.get("Content-Length")
            total = int(content_length_text) if content_length_text else None
            if total is not None and (total <= 0 or total > _MAX_DOWNLOAD_BYTES):
                raise OSError("segmentation checkpoint size was outside the allowed range")
            while True:
                if cancellation.is_set():
                    raise _Cancelled()
                chunk = response.read(_CHUNK_BYTES)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > _MAX_DOWNLOAD_BYTES:
                    raise OSError("segmentation checkpoint exceeded the allowed size")
                output.write(chunk)
                progress(downloaded, total)
            output.flush()
            os.fsync(output.fileno())
        if downloaded <= 0:
            raise OSError("segmentation checkpoint response was empty")
        return {
            "downloaded_bytes": downloaded,
            "content_length": total,
            "redirect_count": handler.redirect_count,
            "final_url": str(response.geturl()),
            "asset_version": _ASSET_VERSION,
        }

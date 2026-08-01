"""Explicit, app-owned acquisition of policy-approved YOLO11 checkpoints.

This service is intentionally separate from the training worker.  A user
action starts one allowlisted HTTPS transfer into a temporary file below the
weights root.  Only a complete, non-empty file is atomically promoted to its
catalog filename, then the existing Trainer registry computes and exposes its
SHA-256 identity.  No URL, destination path, or filename comes from a client.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid

from core.trainer.checkpoints import (
    ACQUISITION_PROVENANCE_SCHEMA_VERSION,
    AUTHORITY_CHECKSUM_VERIFIED,
    DOWNLOADED_AND_LOCALLY_HASHED,
    FAMILY_ID,
    checkpoint_catalog_entry,
    checkpoint_provenance_path,
    validate_base_checkpoint_reference,
)


ACQUIRABLE_MODEL_SIZES = ("nano", "small")
_ASSET_VERSION = "v8.3.0"
_ASSETS = {
    "nano": {
        "source_url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "expected_sha256": None,
    },
    "small": {
        "source_url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
        "expected_sha256": None,
    },
}
_MAX_DOWNLOAD_BYTES = 1024 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)


class CheckpointAcquisitionError(ValueError):
    """An explicit checkpoint-acquisition request is invalid or conflicted."""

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


def _safe_url_identity(value: str) -> str:
    parsed = urlparse(str(value))
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise OSError("checkpoint URL identity was invalid")
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"https://{parsed.hostname.lower()}{port}{parsed.path}"


class _AllowlistedRedirectHandler(HTTPRedirectHandler):
    def __init__(self) -> None:
        super().__init__()
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(str(newurl))
        if (
            parsed.scheme.lower() != "https"
            or parsed.hostname not in _ALLOWED_DOWNLOAD_HOSTS
            or self.redirect_count >= 10
        ):
            raise OSError("checkpoint redirect target was not allowlisted")
        self.redirect_count += 1
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class CheckpointAcquisitionService:
    """Own bounded background downloads for one application weights root."""

    def __init__(
        self,
        weights_root: Path,
        *,
        download_implementation: DownloadImplementation | None = None,
        expected_sha256_by_model_size: Mapping[str, str | None] | None = None,
    ) -> None:
        self.weights_root = Path(weights_root).absolute()
        self._download = download_implementation or self._download_https
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._cancellations: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False
        expected_overrides = expected_sha256_by_model_size or {}
        self._expected_sha256 = {
            size: (
                str(expected_overrides[size]).removeprefix("sha256:").lower()
                if expected_overrides.get(size)
                else _ASSETS[size]["expected_sha256"]
            )
            for size in ACQUIRABLE_MODEL_SIZES
        }
        if any(
            value is not None
            and (
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            )
            for value in self._expected_sha256.values()
        ):
            raise ValueError("An approved checkpoint digest must be lowercase SHA-256.")

    @staticmethod
    def _validate_model_size(model_size: str) -> str:
        normalized = str(model_size or "").strip().lower()
        if normalized not in ACQUIRABLE_MODEL_SIZES:
            raise CheckpointAcquisitionError(
                "CHECKPOINT_ACQUISITION_UNSUPPORTED",
                "Only YOLO11 Nano and Small base checkpoints can be downloaded.",
            )
        return normalized

    def _destination(self, model_size: str) -> Path:
        metadata = checkpoint_catalog_entry(model_size)
        root = self.weights_root.resolve()
        destination = (root / metadata["filename"]).resolve()
        if destination.parent != root:
            raise CheckpointAcquisitionError(
                "CHECKPOINT_DESTINATION_UNSAFE",
                "The checkpoint destination is outside the application weights folder.",
            )
        return destination

    def _available_reference(self, model_size: str) -> dict[str, Any] | None:
        metadata = checkpoint_catalog_entry(model_size)
        result = validate_base_checkpoint_reference(
            weights_root=self.weights_root,
            registry_id=metadata["registry_id"],
            family_id=FAMILY_ID,
            model_size=model_size,
            pretrained=True,
        )
        if (
            result.availability_status == "available"
            and result.compatibility_status == "compatible"
            and result.checksum_status
            in {
                "authority_checksum_verified",
                "authority_checksum_verified_cached",
                "local_hash_calculated",
                "local_hash_cached",
            }
            and result.sha256
        ):
            return result.to_dict()
        return None

    def _public_state(self, model_size: str) -> dict[str, Any]:
        metadata = checkpoint_catalog_entry(model_size)
        with self._lock:
            job = self._jobs.get(model_size)
            job_payload = (
                asdict(job)
                if job is not None and job.status != "available"
                else None
            )
        if job_payload is not None:
            status = str(job_payload.pop("status"))
            job_payload.pop("started_at", None)
            job_payload.pop("completed_at", None)
            return {
                "schema_version": 1,
                **job_payload,
                "family_id": FAMILY_ID,
                "display_name": metadata["display_name"],
                "status": status,
                "cancellable": status in {"downloading", "cancelling"},
                "retryable": status in {"failed", "cancelled"},
                "checkpoint": None,
            }
        reference = self._available_reference(model_size)
        if reference is not None:
            return {
                "schema_version": 1,
                "acquisition_id": None,
                "family_id": FAMILY_ID,
                "model_size": model_size,
                "registry_id": metadata["registry_id"],
                "display_name": metadata["display_name"],
                "status": "available",
                "progress": 1.0,
                "downloaded_bytes": reference["file_size_bytes"],
                "total_bytes": reference["file_size_bytes"],
                "cancellable": False,
                "retryable": False,
                "error_code": None,
                "safe_error_message": None,
                "checkpoint": reference,
            }
        return {
            "schema_version": 1,
            "acquisition_id": None,
            "family_id": FAMILY_ID,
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

    def list_states(self, family_id: str = FAMILY_ID) -> tuple[dict[str, Any], ...]:
        if family_id != FAMILY_ID:
            return ()
        return tuple(self._public_state(size) for size in ACQUIRABLE_MODEL_SIZES)

    def start(self, model_size: str) -> dict[str, Any]:
        model_size = self._validate_model_size(model_size)
        available = self._available_reference(model_size)
        if available is not None:
            return self._public_state(model_size)
        destination = self._destination(model_size)
        provenance_path = checkpoint_provenance_path(self.weights_root, model_size)
        if destination.exists():
            raise CheckpointAcquisitionError(
                "CHECKPOINT_DESTINATION_CONFLICT",
                "The catalog checkpoint file exists but is empty or unreadable. Remove or repair it before retrying.",
            )
        if provenance_path.exists():
            raise CheckpointAcquisitionError(
                "CHECKPOINT_PROVENANCE_CONFLICT",
                "Checkpoint provenance exists without its matching catalog file. Remove or repair the conflict before retrying.",
            )
        with self._lock:
            if self._closed:
                raise CheckpointAcquisitionError(
                    "CHECKPOINT_ACQUISITION_UNAVAILABLE",
                    "Checkpoint acquisition is shutting down.",
                )
            current = self._jobs.get(model_size)
            if current and current.status in {"downloading", "cancelling"}:
                return self._public_state(model_size)
            acquisition_id = f"checkpoint-{uuid.uuid4().hex}"
            metadata = checkpoint_catalog_entry(model_size)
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
                name=f"checkpoint-acquisition-{model_size}",
                daemon=True,
            )
            self._jobs[model_size] = job
            self._cancellations[model_size] = cancellation
            self._threads[model_size] = thread
            thread.start()
        return self._public_state(model_size)

    def cancel(self, model_size: str) -> dict[str, Any]:
        model_size = self._validate_model_size(model_size)
        with self._lock:
            job = self._jobs.get(model_size)
            cancellation = self._cancellations.get(model_size)
            if job is None or cancellation is None or job.status not in {
                "downloading",
                "cancelling",
            }:
                raise CheckpointAcquisitionError(
                    "CHECKPOINT_ACQUISITION_NOT_ACTIVE",
                    "No active checkpoint download can be cancelled.",
                )
            job.status = "cancelling"
            cancellation.set()
        return self._public_state(model_size)

    def _update_progress(
        self, job: _Job, downloaded_bytes: int, total_bytes: int | None
    ) -> None:
        with self._lock:
            job.downloaded_bytes = max(0, int(downloaded_bytes))
            job.total_bytes = int(total_bytes) if total_bytes is not None else None
            job.progress = (
                min(1.0, job.downloaded_bytes / job.total_bytes)
                if job.total_bytes and job.total_bytes > 0
                else None
            )

    def _run(self, job: _Job, cancellation: threading.Event) -> None:
        metadata = checkpoint_catalog_entry(job.model_size)
        asset = _ASSETS[job.model_size]
        self.weights_root.mkdir(parents=True, exist_ok=True)
        destination = self._destination(job.model_size)
        temporary = self.weights_root / f".{metadata['filename']}.{job.acquisition_id}.part"
        provenance_path = checkpoint_provenance_path(self.weights_root, job.model_size)
        provenance_temporary = (
            self.weights_root
            / f".{metadata['filename']}.{job.acquisition_id}.provenance.part"
        )
        try:
            transfer = self._download(
                str(asset["source_url"]),
                temporary,
                lambda downloaded, total: self._update_progress(job, downloaded, total),
                cancellation,
            ) or {}
            if cancellation.is_set():
                raise _Cancelled()
            if not temporary.is_file() or temporary.stat().st_size <= 0:
                raise OSError("download produced no checkpoint bytes")
            actual_sha256 = self._sha256_file(temporary)
            expected_sha256 = self._expected_sha256[job.model_size]
            if expected_sha256 is not None and actual_sha256 != expected_sha256:
                raise CheckpointAcquisitionError(
                    "CHECKPOINT_AUTHORITY_CHECKSUM_MISMATCH",
                    "The downloaded checkpoint did not match the approved release digest.",
                )
            downloaded_bytes = temporary.stat().st_size
            final_url = str(transfer.get("final_url") or asset["source_url"])
            final_identity = _safe_url_identity(final_url)
            final_host = str(urlparse(final_url).hostname or "").lower()
            if final_host not in _ALLOWED_DOWNLOAD_HOSTS:
                raise OSError("checkpoint final host was not allowlisted")
            content_length = transfer.get("content_length")
            provenance = {
                "acquisition_schema_version": ACQUISITION_PROVENANCE_SCHEMA_VERSION,
                "registry_id": metadata["registry_id"],
                "model_family": FAMILY_ID,
                "model_size": job.model_size,
                "asset_version": _ASSET_VERSION,
                "requested_source_identity": _safe_url_identity(str(asset["source_url"])),
                "final_approved_host": final_host,
                "final_approved_url_identity": final_identity,
                "redirect_count": int(transfer.get("redirect_count", 0)),
                "content_type": str(
                    transfer.get("content_type") or "application/octet-stream"
                ).split(";", 1)[0].strip().lower(),
                "content_length": (
                    int(content_length) if content_length is not None else None
                ),
                "downloaded_byte_count": downloaded_bytes,
                "download_completed_at": datetime.now(timezone.utc).isoformat(),
                "actual_sha256": actual_sha256,
                "expected_sha256": expected_sha256,
                "verification_method": (
                    "authority_manifest_sha256"
                    if expected_sha256 is not None
                    else "post_download_sha256"
                ),
                "trust_category": (
                    AUTHORITY_CHECKSUM_VERIFIED
                    if expected_sha256 is not None
                    else DOWNLOADED_AND_LOCALLY_HASHED
                ),
            }
            provenance_bytes = (
                json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            with provenance_temporary.open("xb") as handle:
                handle.write(provenance_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            # A hard-link promotion is atomic and refuses to overwrite a file
            # that appeared while the transfer was running.
            os.link(temporary, destination)
            provenance_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(provenance_temporary, provenance_path)
            temporary.unlink(missing_ok=True)
            reference = self._available_reference(job.model_size)
            if reference is None:
                raise OSError("promoted checkpoint could not be registered")
            with self._lock:
                job.status = "available"
                job.progress = 1.0
                job.downloaded_bytes = int(reference["file_size_bytes"])
                job.total_bytes = int(reference["file_size_bytes"])
                job.completed_at = time.time()
        except _Cancelled:
            temporary.unlink(missing_ok=True)
            provenance_temporary.unlink(missing_ok=True)
            with self._lock:
                job.status = "cancelled"
                job.completed_at = time.time()
                job.error_code = None
                job.safe_error_message = None
        except FileExistsError:
            temporary.unlink(missing_ok=True)
            provenance_temporary.unlink(missing_ok=True)
            with self._lock:
                job.status = "failed"
                job.completed_at = time.time()
                job.error_code = "CHECKPOINT_DESTINATION_CONFLICT"
                job.safe_error_message = (
                    "A checkpoint file appeared while the download was running. "
                    "The existing file was not overwritten."
                )
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            provenance_temporary.unlink(missing_ok=True)
            if destination.is_file() and not provenance_path.is_file():
                try:
                    if self._sha256_file(destination) == locals().get("actual_sha256"):
                        destination.unlink()
                except OSError:
                    pass
            with self._lock:
                job.completed_at = time.time()
                if cancellation.is_set():
                    job.status = "cancelled"
                    job.error_code = None
                    job.safe_error_message = None
                else:
                    job.status = "failed"
                    job.error_code = (
                        exc.code
                        if isinstance(exc, CheckpointAcquisitionError)
                        else "CHECKPOINT_DOWNLOAD_FAILED"
                    )
                    job.safe_error_message = (
                        exc.safe_message
                        if isinstance(exc, CheckpointAcquisitionError)
                        else "The YOLO11 checkpoint download failed. Check connectivity and retry."
                    )
        finally:
            with self._lock:
                self._cancellations.pop(job.model_size, None)
                self._threads.pop(job.model_size, None)

    @staticmethod
    def _download_https(
        source_url: str,
        destination: Path,
        progress: Callable[[int, int | None], None],
        cancellation: threading.Event,
    ) -> Mapping[str, Any]:
        source = urlparse(source_url)
        if source.scheme.lower() != "https" or source.hostname not in _ALLOWED_DOWNLOAD_HOSTS:
            raise OSError("checkpoint source was not allowlisted")
        request = Request(source_url, headers={"User-Agent": "crack-to-label/1"})
        downloaded = 0
        redirect_handler = _AllowlistedRedirectHandler()
        opener = build_opener(redirect_handler)
        with opener.open(request, timeout=20) as response:
            final_url = str(response.geturl())
            redirected = urlparse(final_url)
            if (
                redirected.scheme.lower() != "https"
                or redirected.hostname not in _ALLOWED_DOWNLOAD_HOSTS
            ):
                raise OSError("checkpoint redirect target was not allowlisted")
            header = response.headers.get("Content-Length")
            total = int(header) if header and header.isdigit() else None
            if total is not None and (total <= 0 or total > _MAX_DOWNLOAD_BYTES):
                raise OSError("checkpoint response size was invalid")
            content_type = str(response.headers.get("Content-Type") or "").lower()
            if content_type.startswith("text/") or any(
                marker in content_type
                for marker in ("application/json", "application/xml", "application/xhtml")
            ):
                raise OSError("checkpoint response was not binary content")
            with destination.open("xb") as handle:
                while True:
                    if cancellation.is_set():
                        raise _Cancelled()
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > _MAX_DOWNLOAD_BYTES:
                        raise OSError("checkpoint exceeded the maximum size")
                    handle.write(chunk)
                    progress(downloaded, total)
                handle.flush()
                os.fsync(handle.fileno())
        if downloaded <= 0:
            raise OSError("checkpoint response was empty")
        if total is not None and downloaded != total:
            raise OSError("checkpoint response length did not match its header")
        progress(downloaded, total or downloaded)
        return {
            "final_url": final_url,
            "redirect_count": redirect_handler.redirect_count,
            "content_type": content_type,
            "content_length": total,
            "downloaded_bytes": downloaded,
        }

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def close(self, timeout: float = 2.0) -> None:
        with self._lock:
            self._closed = True
            cancellations = tuple(self._cancellations.values())
            threads = tuple(self._threads.values())
        for cancellation in cancellations:
            cancellation.set()
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))

"""Bounded, transactional storage for browser-uploaded custom model weights."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid
from typing import Any, Mapping

from core.trainer.checkpoint_identity import CheckpointIdentityError
from core.trainer.paths import TrainerPathError, inspect_path


logger = logging.getLogger(__name__)

SUPPORTED_WEIGHT_EXTENSIONS = frozenset({".pt", ".pth"})
DEFAULT_MAX_FILE_BYTES = 2 * 1024**3
DEFAULT_MAX_MANAGED_BYTES = 8 * 1024**3
DEFAULT_CHUNK_BYTES = 1024 * 1024
DEFAULT_STALE_TEMP_AGE_SECONDS = 24 * 60 * 60
TEMP_PREFIX = ".ctl-upload-"
TEMP_SUFFIX = ".tmp"
MANAGED_REFERENCE_PREFIX = "managed:"
_MANAGED_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.(?:pt|pth)$")

_storage_lock = threading.RLock()
_active_temp_sizes: dict[Path, int] = {}


@dataclass(frozen=True)
class UploadPolicy:
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_managed_bytes: int = DEFAULT_MAX_MANAGED_BYTES
    chunk_bytes: int = DEFAULT_CHUNK_BYTES
    stale_temp_age_seconds: int = DEFAULT_STALE_TEMP_AGE_SECONDS

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        if self.max_managed_bytes < self.max_file_bytes:
            raise ValueError("max_managed_bytes must be at least max_file_bytes")
        if self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if self.stale_temp_age_seconds < 0:
            raise ValueError("stale_temp_age_seconds cannot be negative")


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    original_name: str
    size: int


class UploadPolicyError(Exception):
    """Expected client-facing upload rejection with a safe message."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _positive_env_bytes(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer configuration for %s", name)
        return default
    if value <= 0:
        logger.warning("Ignoring non-positive configuration for %s", name)
        return default
    return value


def upload_policy_from_environment() -> UploadPolicy:
    """Return the central upload policy, optionally overridden in bytes."""
    max_file = _positive_env_bytes(
        "CTL_CUSTOM_UPLOAD_MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES
    )
    max_managed = _positive_env_bytes(
        "CTL_CUSTOM_UPLOAD_MAX_MANAGED_BYTES", DEFAULT_MAX_MANAGED_BYTES
    )
    if max_managed < max_file:
        logger.warning(
            "CTL_CUSTOM_UPLOAD_MAX_MANAGED_BYTES is below the per-file limit; "
            "using the per-file limit as the managed quota"
        )
        max_managed = max_file
    return UploadPolicy(max_file_bytes=max_file, max_managed_bytes=max_managed)


def managed_weights_root(repo_root: Path) -> Path:
    return Path(repo_root).resolve() / ".crack_to_label_uploads" / "weights"


def managed_upload_reference(path: Path, root: Path) -> str:
    """Return a safe client-facing reference for one managed final file."""
    root = Path(root).resolve()
    path = Path(path).resolve()
    if path.parent != root or not _MANAGED_FILENAME_RE.fullmatch(path.name):
        raise ValueError("Path is not an application-managed upload")
    return f"{MANAGED_REFERENCE_PREFIX}{path.name}"


def resolve_managed_upload_reference(reference: str, root: Path) -> Path | None:
    """Resolve a managed reference, or return ``None`` for an external path."""
    value = str(reference or "").strip()
    if not value.startswith(MANAGED_REFERENCE_PREFIX):
        return None
    filename = value[len(MANAGED_REFERENCE_PREFIX) :]
    if not _MANAGED_FILENAME_RE.fullmatch(filename):
        raise UploadPolicyError(400, "The managed custom-model reference is invalid.")
    root = Path(root).resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise UploadPolicyError(400, "The managed custom-model reference is invalid.")
    if not candidate.is_file():
        raise UploadPolicyError(404, "The managed custom-model upload was not found.")
    return candidate


def resolve_managed_checkpoint_reference(reference: str, root: Path) -> Path:
    """Resolve an existing opaque upload for reading without following aliases."""
    if type(reference) is not str or not reference.startswith(MANAGED_REFERENCE_PREFIX):
        raise CheckpointIdentityError("invalid_checkpoint_reference", "The managed checkpoint reference is invalid.")
    filename = reference[len(MANAGED_REFERENCE_PREFIX):]
    if not _MANAGED_FILENAME_RE.fullmatch(filename):
        raise CheckpointIdentityError("invalid_checkpoint_reference", "The managed checkpoint reference is invalid.")
    root = Path(root)
    candidate = root / filename
    try:
        root_info = inspect_path(root)
        info = inspect_path(candidate)
        if root_info is None or info is None:
            raise CheckpointIdentityError("checkpoint_not_found", "The managed checkpoint was not found.")
        if not stat.S_ISDIR(root_info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise CheckpointIdentityError("checkpoint_not_regular_file", "The managed checkpoint must be a regular file.")
        if candidate.parent != root or candidate.resolve(strict=True) != candidate:
            raise TrainerPathError("Aliased managed paths are unsupported.")
        return candidate
    except (TrainerPathError, OSError, ValueError) as exc:
        if isinstance(exc, CheckpointIdentityError):
            raise
        raise CheckpointIdentityError("unsafe_path", "The managed checkpoint path cannot be inspected safely.") from exc


def _safe_original_name(raw_name: str | None) -> tuple[str, str]:
    raw = (raw_name or "").strip()
    if not raw or "\x00" in raw:
        raise UploadPolicyError(400, "A valid weights filename is required.")
    # Treat both separators as client path syntax, irrespective of server OS.
    name = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if name in {"", ".", ".."}:
        raise UploadPolicyError(400, "A valid weights filename is required.")
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_WEIGHT_EXTENSIONS:
        raise UploadPolicyError(415, "Weights must be a .pt or .pth file.")
    return name, extension


def _declared_size(headers: Mapping[str, str] | None) -> int | None:
    if not headers:
        return None
    raw = headers.get("content-length")
    if not raw:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _managed_usage(root: Path) -> int:
    total = 0
    if not root.exists():
        return total
    for candidate in root.iterdir():
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_WEIGHT_EXTENSIONS:
            try:
                total += candidate.stat().st_size
            except OSError:
                continue
    return total


def cleanup_stale_upload_temps(
    root: Path,
    *,
    stale_after_seconds: int = DEFAULT_STALE_TEMP_AGE_SECONDS,
    now: float | None = None,
) -> int:
    """Remove only old application-owned staging files not active here."""
    root = Path(root).resolve()
    if not root.exists():
        return 0
    cutoff = (time.time() if now is None else now) - stale_after_seconds
    removed = 0
    with _storage_lock:
        for candidate in root.glob(f"{TEMP_PREFIX}*{TEMP_SUFFIX}"):
            resolved = candidate.resolve()
            if resolved in _active_temp_sizes:
                continue
            try:
                if candidate.is_file() and candidate.stat().st_mtime <= cutoff:
                    candidate.unlink()
                    removed += 1
            except OSError:
                logger.warning("Unable to remove a stale custom-upload temporary file")
    if removed:
        logger.info("Removed %d stale custom-upload temporary file(s)", removed)
    return removed


async def store_custom_weights(
    upload: Any,
    root: Path,
    *,
    policy: UploadPolicy | None = None,
) -> StoredUpload:
    """Stream one upload into managed storage and atomically make it visible."""
    policy = policy or upload_policy_from_environment()
    original_name, extension = _safe_original_name(getattr(upload, "filename", None))
    declared = _declared_size(getattr(upload, "headers", None))
    if declared is not None and declared > policy.max_file_bytes:
        raise UploadPolicyError(413, "The uploaded weights file exceeds the size limit.")

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_upload_temps(
        root, stale_after_seconds=policy.stale_temp_age_seconds
    )

    upload_id = uuid.uuid4().hex
    temp_path = (root / f"{TEMP_PREFIX}{upload_id}{TEMP_SUFFIX}").resolve()
    final_path = (root / f"{upload_id}{extension}").resolve()
    if temp_path.parent != root or final_path.parent != root:
        raise UploadPolicyError(400, "The upload destination is invalid.")

    promoted = False
    size = 0
    with _storage_lock:
        _active_temp_sizes[temp_path] = 0
    try:
        with temp_path.open("xb") as destination:
            while True:
                chunk = await upload.read(policy.chunk_bytes)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise TypeError("Upload stream returned non-byte data")
                next_size = size + len(chunk)
                if next_size > policy.max_file_bytes:
                    raise UploadPolicyError(
                        413, "The uploaded weights file exceeds the size limit."
                    )
                with _storage_lock:
                    active_without_current = sum(_active_temp_sizes.values()) - size
                    if (
                        _managed_usage(root)
                        + active_without_current
                        + next_size
                        > policy.max_managed_bytes
                    ):
                        raise UploadPolicyError(
                            413, "Managed custom-model storage quota would be exceeded."
                        )
                    _active_temp_sizes[temp_path] = next_size
                destination.write(chunk)
                size = next_size
            destination.flush()
            os.fsync(destination.fileno())

        if size == 0:
            raise UploadPolicyError(400, "The uploaded weights file is empty.")

        with _storage_lock:
            # Recheck under the promotion lock in case externally managed files
            # appeared while this request was streaming.
            active_without_current = sum(_active_temp_sizes.values()) - size
            if (
                _managed_usage(root) + active_without_current + size
                > policy.max_managed_bytes
            ):
                raise UploadPolicyError(
                    413, "Managed custom-model storage quota would be exceeded."
                )
            os.replace(temp_path, final_path)
            promoted = True
            _active_temp_sizes.pop(temp_path, None)
        return StoredUpload(final_path, original_name, size)
    finally:
        with _storage_lock:
            _active_temp_sizes.pop(temp_path, None)
        if not promoted:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to remove a failed custom-upload temporary file")

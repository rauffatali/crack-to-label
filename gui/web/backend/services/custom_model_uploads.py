"""Bounded, transactional storage for browser-uploaded custom model weights."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import logging
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid
from typing import Any, Mapping

from core.storage import StorageError, ownership, paths
from core.storage.resources import resource_directory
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

# Local bookkeeping is only a same-process lease guard. All quota accounting
# comes from the shared filesystem under the cross-process coordination lock.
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


def managed_weights_root(*, create: bool = False) -> Path:
    try:
        return resource_directory("managed", create=create)
    except StorageError as exc:
        raise OSError("Managed checkpoint storage is unavailable.") from exc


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


def _canonical_managed_root(root: Path) -> Path:
    try:
        return paths.canonical_directory(Path(root), must_exist=False)
    except StorageError as exc:
        raise OSError("Managed checkpoint storage is unavailable.") from exc


@contextmanager
def managed_storage_lock(root: Path):
    """Short, synchronous shared quota transaction; never hold across await.

    The persistent lock is not an upload artifact and must never be unlinked.
    All cooperating uploads and catalog publications use the same lock.
    """
    try:
        root = paths.canonical_directory(root, must_exist=False)
        paths.ensure_directory(root)
        with _storage_lock:
            identity = paths.directory_identity(root)
            with ownership.initialization_lock(root, create=True):
                if paths.directory_identity(root) != identity:
                    paths.fail("unsafe_path")
                yield
    except StorageError as exc:
        raise OSError("Managed checkpoint storage is unavailable or busy.") from exc


def _is_upload_temp(name: str) -> bool:
    return name.startswith(TEMP_PREFIX) and name.endswith(TEMP_SUFFIX)


def _is_catalog_temp(name: str) -> bool:
    return name.startswith(".ctl-catalog-") and name.endswith(TEMP_SUFFIX)


def _regular_identity(info):
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        paths.fail("unsafe_path")
    return info.st_dev, info.st_ino


def _managed_usage(root: Path) -> int:
    """Count retained and staged bytes under managed_storage_lock.

    Stale or abandoned staging bytes remain charged until safely reclaimed.
    Unbuffered chunk writes and quota checks share one transaction.
    """
    total = 0
    if paths.inspect_path(root) is None:
        return total
    for candidate in root.iterdir():
        if (candidate.suffix.lower() in SUPPORTED_WEIGHT_EXTENSIONS
                or _is_upload_temp(candidate.name) or _is_catalog_temp(candidate.name)):
            info = paths.inspect_path(candidate)
            _regular_identity(info)
            total += info.st_size
    return total


def _try_temp_lease(fd: int) -> bool:
    """Hold a native lease on the staging file until its descriptor closes."""
    try:
        if os.name == "nt":
            import msvcrt
            position = os.lseek(fd, 0, os.SEEK_CUR)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            finally:
                os.lseek(fd, position, os.SEEK_SET)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        return False


def _cleanup_stale_locked(root: Path, cutoff: float) -> int:
    removed = 0
    for candidate in root.glob(f"{TEMP_PREFIX}*{TEMP_SUFFIX}"):
        if candidate in _active_temp_sizes:
            continue
        try:
            before = paths.inspect_path(candidate)
            identity = _regular_identity(before)
            if before.st_mtime > cutoff:
                continue
            fd = os.open(candidate, os.O_RDWR | getattr(os, "O_BINARY", 0)
                         | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
            try:
                info = os.fstat(fd)
                if _regular_identity(info) != identity or not _try_temp_lease(fd):
                    continue
                current = paths.inspect_path(candidate)
                if (_regular_identity(current) != identity or current.st_mtime > cutoff
                        or current.st_size != info.st_size):
                    continue
            finally:
                # The directory transaction prevents another cooperating writer
                # from acquiring/reusing the name between close and unlink.
                os.close(fd)
            if _regular_identity(paths.inspect_path(candidate)) != identity:
                continue
            candidate.unlink()
            removed += 1
        except (OSError, StorageError):
            logger.warning("Unable to safely remove a stale custom-upload temporary file")
    return removed


def cleanup_stale_upload_temps(
    root: Path,
    *,
    stale_after_seconds: int = DEFAULT_STALE_TEMP_AGE_SECONDS,
    now: float | None = None,
) -> int:
    """Reclaim only expired, unleased upload staging, including after a crash."""
    root = _canonical_managed_root(root)
    if not root.exists():
        return 0
    cutoff = (time.time() if now is None else now) - stale_after_seconds
    with managed_storage_lock(root):
        removed = _cleanup_stale_locked(root, cutoff)
    if removed:
        logger.info("Removed %d stale custom-upload temporary file(s)", removed)
    return removed


async def store_custom_weights(
    upload: Any,
    root: Path,
    *,
    policy: UploadPolicy | None = None,
) -> StoredUpload:
    """Stream into shared quota-accounted, leased staging; publish atomically."""
    policy = policy or upload_policy_from_environment()
    original_name, extension = _safe_original_name(getattr(upload, "filename", None))
    declared = _declared_size(getattr(upload, "headers", None))
    if declared is not None and declared > policy.max_file_bytes:
        raise UploadPolicyError(413, "The uploaded weights file exceeds the size limit.")

    root = _canonical_managed_root(root)
    upload_id = uuid.uuid4().hex
    temp_path = root / f"{TEMP_PREFIX}{upload_id}{TEMP_SUFFIX}"
    final_path = root / f"{upload_id}{extension}"
    destination = None
    identity = None
    promoted = False
    size = 0

    def verify_temp():
        current = paths.inspect_path(temp_path)
        if (_regular_identity(current) != identity
                or _regular_identity(os.fstat(destination.fileno())) != identity
                or current.st_size != size or os.fstat(destination.fileno()).st_size != size):
            paths.fail("unsafe_path")

    def reject_quota():
        raise UploadPolicyError(413, "Managed custom-model storage quota would be exceeded.")

    try:
        with managed_storage_lock(root):
            _cleanup_stale_locked(root, time.time() - policy.stale_temp_age_seconds)
            # O_EXCL plus the native lease prevents sharing or reclaiming a
            # live upload even when another process runs stale cleanup.
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                identity = _regular_identity(os.fstat(fd))
                if not _try_temp_lease(fd):
                    paths.fail("storage_busy")
                destination = os.fdopen(fd, "wb", buffering=0)
            except BaseException:
                os.close(fd)
                raise
            _active_temp_sizes[temp_path] = 0
            verify_temp()

        while True:
            chunk = await upload.read(policy.chunk_bytes)
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError("Upload stream returned non-byte data")
            next_size = size + len(chunk)
            if next_size > policy.max_file_bytes:
                raise UploadPolicyError(413, "The uploaded weights file exceeds the size limit.")
            with managed_storage_lock(root):
                verify_temp()
                if _managed_usage(root) + len(chunk) > policy.max_managed_bytes:
                    reject_quota()
                remaining = memoryview(chunk)
                while remaining:
                    written = destination.write(remaining)
                    if written is None or written <= 0:
                        raise OSError("Unable to write upload staging.")
                    remaining = remaining[written:]
                size = next_size
                _active_temp_sizes[temp_path] = size

        if size == 0:
            raise UploadPolicyError(400, "The uploaded weights file is empty.")
        # Flush outside the short shared transaction. The native lease remains
        # held, and the unbuffered writes are already accounted on disk.
        destination.flush()
        os.fsync(destination.fileno())
        with managed_storage_lock(root):
            verify_temp()
            if _managed_usage(root) > policy.max_managed_bytes:
                reject_quota()
            if paths.inspect_path(final_path) is not None:
                paths.fail("unsafe_path")
            destination.close()
            destination = None
            os.replace(temp_path, final_path)
            promoted = True
            _active_temp_sizes.pop(temp_path, None)
        return StoredUpload(final_path, original_name, size)
    finally:
        if identity is not None and not promoted:
            try:
                with managed_storage_lock(root):
                    if destination is not None:
                        destination.close()
                        destination = None
                    _active_temp_sizes.pop(temp_path, None)
                    info = paths.inspect_path(temp_path)
                    if info is not None and _regular_identity(info) == identity:
                        temp_path.unlink()
            except (OSError, StorageError):
                logger.warning("Unable to safely remove a failed custom-upload temporary file")
            finally:
                if destination is not None:
                    destination.close()
                with _storage_lock:
                    _active_temp_sizes.pop(temp_path, None)

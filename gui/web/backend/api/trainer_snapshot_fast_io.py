"""Low-risk I/O optimizations for Trainer snapshot staging.

Snapshot staging is temporary and is followed by a complete integrity verification
before promotion.  The original materializer was intentionally conservative: every
staged image was fsync'd and then re-read for SHA-256 immediately, while every staged
JSON file was fsync'd and read back immediately as well.  On Windows this can make a
~1 GB local snapshot take tens of minutes.

This adapter keeps durable registry writes unchanged, keeps source hashing during the
copy, and keeps the authoritative final snapshot verification.  It only removes
redundant persistence/read-back work for files inside the managed `.staging` tree.

Windows can transiently deny ``os.replace`` while Defender, Search indexing, or
another reader briefly holds the source/destination.  Snapshot creation previously
turned those short sharing violations into a resumable FAILED snapshot, forcing the
user to click Resume repeatedly.  This adapter now retries only recognized transient
replace failures for a bounded period; missing files and unrelated filesystem errors
still fail immediately.
"""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from core.trainer import snapshot_materialization as materialization

_INSTALL_LOCK = threading.RLock()
_INSTALLED = False
_ORIGINAL_ATOMIC_WRITE_JSON = materialization._atomic_write_json
_REPLACE_RETRIES = 24
_REPLACE_INITIAL_DELAY_SECONDS = 0.025
_REPLACE_MAX_DELAY_SECONDS = 0.25
_TRANSIENT_WINERRORS = frozenset({5, 32, 33})
_TRANSIENT_ERRNOS = frozenset({errno.EACCES, errno.EBUSY})


def _is_transient_replace_error(exc: BaseException) -> bool:
    """Return True only for bounded-retry filesystem sharing/lock failures."""
    if isinstance(exc, PermissionError):
        return True
    if not isinstance(exc, OSError):
        return False
    winerror = getattr(exc, "winerror", None)
    if winerror in _TRANSIENT_WINERRORS:
        return True
    return getattr(exc, "errno", None) in _TRANSIENT_ERRNOS


def _replace_with_retry(
    source: os.PathLike[str] | str,
    destination: os.PathLike[str] | str,
    *,
    replace_fn: Callable[[os.PathLike[str] | str, os.PathLike[str] | str], Any] | None = None,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> None:
    """Perform an atomic replace while absorbing only short-lived sharing locks."""
    operation = replace_fn or os.replace
    delay = _REPLACE_INITIAL_DELAY_SECONDS
    for attempt in range(_REPLACE_RETRIES):
        try:
            operation(source, destination)
            return
        except OSError as exc:
            if not _is_transient_replace_error(exc) or attempt + 1 >= _REPLACE_RETRIES:
                raise
            sleep_fn(delay)
            delay = min(_REPLACE_MAX_DELAY_SECONDS, delay * 1.5)


class _RetryingOS:
    """Module-local os proxy that changes only replace() semantics.

    Assigning this proxy to a materializer module's ``os`` global avoids
    monkey-patching the process-wide stdlib ``os`` module.  All other attributes
    and functions are delegated unchanged.
    """

    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate

    def replace(self, source: os.PathLike[str] | str, destination: os.PathLike[str] | str) -> None:
        _replace_with_retry(source, destination, replace_fn=self._delegate.replace)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def _install_retrying_replace(module: Any) -> None:
    current = getattr(module, "os", None)
    if current is None or isinstance(current, _RetryingOS):
        return
    module.os = _RetryingOS(current)


def _is_staging_path(path: Path) -> bool:
    return ".staging" in Path(path).parts


def _staging_atomic_write_json(path: Path, value: Any) -> tuple[int, str]:
    """Write temporary snapshot JSON without per-file physical sync/read-back.

    The payload digest is calculated from the bytes being written.  The complete
    staging tree is SHA-256 verified by verify_snapshot_directory() before it can be
    promoted to READY, so an immediate second disk read adds no integrity guarantee.
    Resume journals live outside `.staging`, so their durability fsync remains intact.
    """
    if not _is_staging_path(path):
        return _ORIGINAL_ATOMIC_WRITE_JSON(path, value)

    payload = materialization.canonical_json_bytes(value)
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temp_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
        _replace_with_retry(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return len(payload), materialization.sha256_bytes(payload)


def _copy_image_verified_fast(
    source: Path,
    destination: Path,
    expected_digest: str,
    *,
    cancel_event: threading.Event,
    chunk_bytes: int,
    on_chunk: Callable[[int], None],
    chunk_hook: Callable[[Path, int], None] | None = None,
) -> int:
    """Hash source while copying; defer destination re-hash to final Verify stage."""
    before = source.stat()
    source_digest = hashlib.sha256()
    copied = 0
    destination.parent.mkdir(parents=True, exist_ok=True)

    with source.open("rb") as reader, destination.open("xb") as writer:
        while True:
            if cancel_event.is_set():
                raise materialization.SnapshotCancelled()
            chunk = reader.read(chunk_bytes)
            if not chunk:
                break
            writer.write(chunk)
            source_digest.update(chunk)
            copied += len(chunk)
            on_chunk(len(chunk))
            if chunk_hook:
                chunk_hook(source, copied)
        writer.flush()

    after = source.stat()
    digest = f"sha256:{source_digest.hexdigest()}"
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or digest != expected_digest
        or destination.stat().st_size != before.st_size
    ):
        raise materialization.SnapshotMaterializationError(
            "SOURCE_MUTATED_OR_DIGEST_MISMATCH",
            "A source image changed or failed digest verification during copying.",
        )

    # Preserve the physical-copy invariant from the core materializer.
    source_stat = source.stat()
    destination_stat = destination.stat()
    if (
        getattr(source_stat, "st_ino", 0)
        and getattr(destination_stat, "st_ino", 0)
        and source_stat.st_dev == destination_stat.st_dev
        and source_stat.st_ino == destination_stat.st_ino
    ):
        raise materialization.SnapshotMaterializationError(
            "LINKED_IMAGE_REJECTED",
            "A snapshot image was not created as an independent physical copy.",
        )
    if materialization._is_reparse(destination):
        raise materialization.SnapshotMaterializationError(
            "LINKED_IMAGE_REJECTED",
            "A snapshot image is a symbolic link or reparse point.",
        )
    return copied


def install_snapshot_fast_io() -> None:
    """Install staging optimizations and bounded replace retries exactly once."""
    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            return

        # The core registry writer resolves ``os`` from its defining module at
        # call time, so this also hardens durable snapshot_registry.json atomic
        # promotion without weakening its fsync/read-back guarantees.
        _install_retrying_replace(materialization)
        materialization._atomic_write_json = _staging_atomic_write_json
        materialization._copy_image_verified = _copy_image_verified_fast

        # Task-aware materializers import helpers by value and also perform a few
        # direct atomic directory promotions. Patch each module's local ``os``
        # binding with the same bounded retry proxy; the stdlib os module remains
        # untouched process-wide.
        try:
            from core.trainer import task_snapshot_materialization as task_materialization

            _install_retrying_replace(task_materialization)
            task_materialization._atomic_write_json = _staging_atomic_write_json
            task_materialization._copy_image_verified = _copy_image_verified_fast
        except Exception:
            pass
        try:
            from core.trainer import resumable_task_snapshot_materialization as resumable_materialization

            _install_retrying_replace(resumable_materialization)
            resumable_materialization._atomic_write_json = _staging_atomic_write_json
            resumable_materialization._copy_image_verified = _copy_image_verified_fast
        except Exception:
            pass
        _INSTALLED = True

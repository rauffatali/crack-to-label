"""Authenticated launcher/worker identity helpers for local execution.

The launcher PID is retained for process-tree ownership.  A worker may be a
different descendant on Windows; after a startup handshake, heartbeats use the
authenticated worker identity instead of assuming PID equality.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Any, Mapping


WORKER_HANDSHAKE_SCHEMA_VERSION = 1
WORKER_IDENTITY_SCHEMA_VERSION = 1


def executable_identity(path: str | Path | None) -> str | None:
    if not path:
        return None
    candidate = Path(path).absolute()
    try:
        if not candidate.is_file() or candidate.is_symlink():
            return None
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"
    except (OSError, ValueError):
        return None


def process_executable(pid: int) -> str | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.Process(int(pid)).exe()
    except Exception:
        return None


def process_parent(pid: int) -> int | None:
    try:
        import psutil  # type: ignore[import-not-found]

        value = int(psutil.Process(int(pid)).ppid())
        return value if value > 0 else None
    except Exception:
        return None


def process_identity(pid: int) -> dict[str, Any]:
    # Imported lazily to avoid a local_execution <-> worker_identity cycle.
    from .local_execution import process_start_identity, process_exists

    executable = process_executable(pid)
    return {
        "pid": int(pid),
        "parent_pid": process_parent(pid),
        "start_identity": process_start_identity(int(pid)),
        "executable_identity": executable_identity(executable),
        "executable_name": Path(executable).name if executable else None,
        "alive": process_exists(int(pid)),
    }


def current_worker_identity() -> dict[str, Any]:
    identity = process_identity(os.getpid())
    identity["schema_version"] = WORKER_IDENTITY_SCHEMA_VERSION
    return identity


def launcher_identity(pid: int, executable: str | Path | None) -> dict[str, Any]:
    from .local_execution import process_start_identity, process_exists

    return {
        "pid": int(pid),
        "start_identity": process_start_identity(int(pid)),
        "executable_identity": executable_identity(executable),
        "executable_name": Path(executable).name if executable else None,
        "alive": process_exists(int(pid)),
    }


def is_descendant(
    worker_pid: int,
    launcher_pid: int,
    *,
    launcher_start_identity: str | None = None,
    max_depth: int = 32,
) -> bool:
    if int(worker_pid) == int(launcher_pid):
        return True
    current = int(worker_pid)
    visited: set[int] = set()
    for _ in range(max_depth):
        if current <= 0 or current in visited:
            return False
        visited.add(current)
        parent = process_parent(current)
        if parent is None:
            return False
        if parent == int(launcher_pid):
            if launcher_start_identity is None:
                return True
            from .local_execution import process_start_identity

            return process_start_identity(int(launcher_pid)) == launcher_start_identity
        current = parent
    return False


def build_handshake(
    *,
    run_id: str,
    attempt_id: str,
    execution_bundle_digest: str,
    worker_token: str,
    started_at: str,
) -> dict[str, Any]:
    identity = current_worker_identity()
    return {
        "schema_version": WORKER_HANDSHAKE_SCHEMA_VERSION,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "execution_bundle_digest": execution_bundle_digest,
        "worker_token": worker_token,
        "worker_pid": identity["pid"],
        "worker_parent_pid": identity["parent_pid"],
        "worker_start_identity": identity["start_identity"],
        "worker_executable_identity": identity["executable_identity"],
        "worker_executable_name": identity["executable_name"],
        "started_at": started_at,
    }


def _same_secret(actual: Any, expected: Any) -> bool:
    return hmac.compare_digest(str(actual or ""), str(expected or ""))


def verify_handshake(
    handshake: Mapping[str, Any],
    *,
    run_id: str,
    attempt_id: str,
    execution_bundle_digest: str,
    worker_token: str,
    launcher_pid: int,
    launcher_start_identity: str | None,
    require_live: bool = True,
) -> tuple[bool, str]:
    if int(handshake.get("schema_version") or 0) != WORKER_HANDSHAKE_SCHEMA_VERSION:
        return False, "WORKER_HANDSHAKE_SCHEMA_UNSUPPORTED"
    if handshake.get("run_id") != run_id or handshake.get("attempt_id") != attempt_id:
        return False, "WORKER_HANDSHAKE_ATTEMPT_MISMATCH"
    if handshake.get("execution_bundle_digest") != execution_bundle_digest:
        return False, "WORKER_HANDSHAKE_BUNDLE_MISMATCH"
    if not _same_secret(handshake.get("worker_token"), worker_token):
        return False, "WORKER_TOKEN_MISMATCH"
    try:
        worker_pid = int(handshake.get("worker_pid") or 0)
        parent_pid = int(handshake.get("worker_parent_pid") or 0)
    except (TypeError, ValueError):
        return False, "WORKER_IDENTITY_INVALID"
    if worker_pid <= 0 or parent_pid <= 0:
        return False, "WORKER_IDENTITY_INVALID"
    from .local_execution import process_exists, process_start_identity

    if require_live and not process_exists(worker_pid):
        return False, "WORKER_NOT_ALIVE"
    actual_start = process_start_identity(worker_pid)
    if not actual_start or actual_start != handshake.get("worker_start_identity"):
        return False, "WORKER_START_IDENTITY_MISMATCH"
    actual_executable = process_executable(worker_pid)
    if executable_identity(actual_executable) != handshake.get("worker_executable_identity"):
        return False, "WORKER_EXECUTABLE_IDENTITY_MISMATCH"
    if not is_descendant(
        worker_pid,
        int(launcher_pid),
        launcher_start_identity=launcher_start_identity,
    ):
        return False, "WORKER_ANCESTRY_INVALID"
    if parent_pid != process_parent(worker_pid) and worker_pid != int(launcher_pid):
        return False, "WORKER_PARENT_MISMATCH"
    return True, "OK"


def verify_heartbeat(
    heartbeat: Mapping[str, Any],
    *,
    handshake: Mapping[str, Any],
    run_id: str,
    attempt_id: str,
    worker_token: str,
) -> tuple[bool, str]:
    if int(heartbeat.get("schema_version") or 0) != 1:
        return False, "HEARTBEAT_SCHEMA_UNSUPPORTED"
    if heartbeat.get("run_id") != run_id or heartbeat.get("attempt_id") != attempt_id:
        return False, "HEARTBEAT_ATTEMPT_MISMATCH"
    if not _same_secret(heartbeat.get("worker_token"), worker_token):
        return False, "HEARTBEAT_TOKEN_MISMATCH"
    for heartbeat_key, handshake_key in (
        ("process_id", "worker_pid"),
        ("process_start_identity", "worker_start_identity"),
        ("executable_identity", "worker_executable_identity"),
    ):
        if heartbeat.get(heartbeat_key) != handshake.get(handshake_key):
            return False, "HEARTBEAT_IDENTITY_MISMATCH"
    if int(heartbeat.get("parent_pid") or 0) != int(handshake.get("worker_parent_pid") or 0):
        return False, "HEARTBEAT_PARENT_MISMATCH"
    return True, "OK"


def verify_authenticated_worker_alive(attempt: Mapping[str, Any]) -> tuple[bool, str]:
    """Revalidate an already accepted worker after supervisor restart."""
    try:
        pid = int(attempt.get("worker_pid") or 0)
    except (TypeError, ValueError):
        return False, "WORKER_IDENTITY_INVALID"
    from .local_execution import process_exists, process_start_identity

    if pid <= 0 or not process_exists(pid):
        return False, "WORKER_NOT_ALIVE"
    if process_start_identity(pid) != attempt.get("worker_start_identity"):
        return False, "WORKER_START_IDENTITY_MISMATCH"
    if executable_identity(process_executable(pid)) != attempt.get("worker_executable_identity"):
        return False, "WORKER_EXECUTABLE_IDENTITY_MISMATCH"
    if process_parent(pid) != int(attempt.get("worker_parent_pid") or 0):
        return False, "WORKER_PARENT_MISMATCH"
    return True, "OK"

"""Durable, dry-run-only local Trainer execution infrastructure.

This module deliberately contains no framework training integration.  It owns
run/attempt identities, a transactional SQLite registry, sealed execution
bundles, allowlisted process launch, reconciliation, cancellation, and
artifact verification.  READY snapshots are consumed read-only.
"""

from __future__ import annotations

from dataclasses import asdict
from contextlib import closing
from datetime import datetime, timezone
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping
import uuid

from .contracts import TrainingExecutor
from .models import ExecutionBundleDescriptor, ExecutorCapability, TrainingEvent
from .snapshot_materialization import (
    READY,
    SnapshotMaterializationError,
    contained_path,
    verify_snapshot_directory,
)
from .worker_identity import (
    WORKER_HANDSHAKE_SCHEMA_VERSION,
    launcher_identity,
    verify_authenticated_worker_alive,
    verify_handshake,
    verify_heartbeat,
)


RUN_REGISTRY_SCHEMA_VERSION = 1
EXECUTION_BUNDLE_SCHEMA_VERSION = 1
EVENT_SCHEMA_VERSION = 1
HEARTBEAT_SCHEMA_VERSION = 1
DRY_RUN_REPORT_SCHEMA_VERSION = 1
ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
LOCAL_EXECUTOR_VERSION = "1.0"
WORKER_PROTOCOL_VERSION = "1"
WORKER_ENTRYPOINT_ID = "trainer-local-dry-run-v1"
EXECUTION_MODE = "structured_dry_run"
REAL_EXECUTION_MODE = "ultralytics-detection-training-v1"
MAX_LOG_BYTES = 256 * 1024
HEARTBEAT_INTERVAL_SECONDS = 0.25
HEARTBEAT_OVERDUE_SECONDS = 2.0
WORKER_STARTUP_TIMEOUT_SECONDS = 10.0
WORKER_TERMINAL_GRACE_SECONDS = 2.0
# Some Windows extension loaders still resolve temporary DLL paths through
# the legacy MAX_PATH boundary even when the rest of the worker uses extended
# path support.  Keep the worker-owned TEMP path, but use a short per-attempt
# scratch directory for TMP when the nested attempt path leaves too little
# headroom for framework-created children.
WINDOWS_WORKER_TMP_PATH_LIMIT = 220
WORKER_TMP_PREFIX = "ctt-worker-"

# Structured liveness outcomes keep Windows inspection races distinct from a
# verified exit or an identity failure.  Callers may still use ``process_exists``
# for a conservative boolean probe, while supervisors use the richer result.
ALIVE_AUTHENTICATED = "ALIVE_AUTHENTICATED"
EXITED = "EXITED"
EXITED_WITH_TERMINAL_EVIDENCE = "EXITED_WITH_TERMINAL_EVIDENCE"
EXITED_WITHOUT_TERMINAL_EVIDENCE = "EXITED_WITHOUT_TERMINAL_EVIDENCE"
IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
INSPECTION_TEMPORARILY_UNAVAILABLE = "INSPECTION_TEMPORARILY_UNAVAILABLE"
INSPECTION_FAILED = "INSPECTION_FAILED"

CREATED = "CREATED"
VALIDATING = "VALIDATING"
QUEUED = "QUEUED"
STARTING = "STARTING"
RUNNING = "RUNNING"
COLLECTING_ARTIFACTS = "COLLECTING_ARTIFACTS"
VERIFYING = "VERIFYING"
COMPLETED = "COMPLETED"
CANCELLING = "CANCELLING"
CANCELLED = "CANCELLED"
FAILED = "FAILED"
INTERRUPTED = "INTERRUPTED"
ORPHANED = "ORPHANED"

ACTIVE_RUN_STATES = {
    VALIDATING, QUEUED, STARTING, RUNNING, COLLECTING_ARTIFACTS, VERIFYING, CANCELLING
}
LOCAL_SLOT_STATES = ACTIVE_RUN_STATES | {CREATED}
TERMINAL_RUN_STATES = {COMPLETED, CANCELLED, FAILED, INTERRUPTED, ORPHANED}
RETRYABLE_RUN_STATES = {FAILED, CANCELLED, INTERRUPTED, ORPHANED}
VALID_TRANSITIONS: dict[str, set[str]] = {
    CREATED: {VALIDATING, FAILED},
    VALIDATING: {QUEUED, FAILED},
    QUEUED: {STARTING, CANCELLING, FAILED},
    STARTING: {RUNNING, CANCELLING, FAILED, INTERRUPTED},
    RUNNING: {COLLECTING_ARTIFACTS, CANCELLING, FAILED, INTERRUPTED, ORPHANED},
    COLLECTING_ARTIFACTS: {VERIFYING, FAILED},
    VERIFYING: {COMPLETED, FAILED},
    CANCELLING: {CANCELLED, FAILED},
    COMPLETED: set(),
    CANCELLED: set(),
    FAILED: set(),
    INTERRUPTED: set(),
    ORPHANED: set(),
}


class LocalExecutionError(RuntimeError):
    """A safe, machine-readable execution error."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = str(code)
        self.safe_message = str(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any, *, pretty: bool = True) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2 if pretty else None,
            separators=(",", ": " if pretty else ":"),
        )
        + ("\n" if pretty else "")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _write_json_atomic(path: Path, value: Any) -> None:
    payload = canonical_json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_id(value: str, prefix: str) -> str:
    normalized = str(value or "")
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
    if not normalized.startswith(prefix) or any(ch not in allowed for ch in normalized):
        raise LocalExecutionError("INVALID_IDENTITY", "An execution identity is invalid.")
    return normalized


def process_start_identity(pid: int, *, raise_errors: bool = False) -> str | None:
    """Return a PID-reuse-resistant process-start identity where available."""
    if pid <= 0:
        return None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(0x0400, False, int(pid))
            if not handle:
                if raise_errors:
                    error = ctypes.get_last_error()
                    if error:
                        raise OSError(error, "OpenProcess failed")
                return None
            try:
                creation = wintypes.FILETIME()
                exit_time = wintypes.FILETIME()
                kernel = wintypes.FILETIME()
                user = wintypes.FILETIME()
                if not kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(creation),
                    ctypes.byref(exit_time),
                    ctypes.byref(kernel),
                    ctypes.byref(user),
                ):
                    if raise_errors:
                        error = ctypes.get_last_error()
                        if error:
                            raise OSError(error, "GetProcessTimes failed")
                    return None
                value = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                return f"win-filetime:{value}"
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            if raise_errors:
                raise
            return None
    try:
        import psutil  # type: ignore[import-not-found]

        created_at = float(psutil.Process(int(pid)).create_time())
        return f"psutil-create-time:{created_at:.6f}"
    except Exception:
        try:
            stat_fields = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").split()
            return f"proc-start-ticks:{stat_fields[21]}"
        except Exception:
            if raise_errors:
                raise
            return None


def inspect_process_liveness(pid: int, expected_start: str | None = None) -> str:
    """Inspect one process without allowing Windows races to crash supervision."""
    if pid <= 0:
        return EXITED
    if os.name == "nt":
        try:
            actual_start = process_start_identity(pid, raise_errors=True)
        except (ProcessLookupError, FileNotFoundError):
            return EXITED
        except OSError as exc:
            # WinError 87 is observed while a Windows handle is transitioning;
            # callers may retry briefly without weakening identity checks.
            if getattr(exc, "winerror", None) in {6, 87, 1168} or getattr(exc, "errno", None) in {6, 87, 1168}:
                return INSPECTION_TEMPORARILY_UNAVAILABLE
            return INSPECTION_FAILED
        except (SystemError, PermissionError):
            return INSPECTION_TEMPORARILY_UNAVAILABLE
        if actual_start is None:
            return EXITED
        if expected_start is not None and actual_start != expected_start:
            return IDENTITY_MISMATCH
        return ALIVE_AUTHENTICATED if expected_start is not None else ALIVE_AUTHENTICATED
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, FileNotFoundError):
        return EXITED
    except OSError as exc:
        return INSPECTION_TEMPORARILY_UNAVAILABLE if getattr(exc, "errno", None) in {errno.EINTR} else INSPECTION_FAILED
    except SystemError:
        return INSPECTION_TEMPORARILY_UNAVAILABLE
    if expected_start is not None:
        try:
            actual_start = process_start_identity(pid, raise_errors=True)
        except (ProcessLookupError, FileNotFoundError):
            return EXITED
        except (OSError, SystemError):
            return INSPECTION_TEMPORARILY_UNAVAILABLE
        if actual_start != expected_start:
            return IDENTITY_MISMATCH
    return ALIVE_AUTHENTICATED


def process_exists(pid: int, expected_start: str | None = None) -> bool:
    """Return whether *pid* is still the expected process without crashing supervision.

    ``os.kill(pid, 0)`` is not a reliable liveness probe on Windows.  On some
    Windows/Python combinations it raises ``WinError 87`` (and can surface as
    ``SystemError``) even while the process handle is transitioning during
    normal exit.  Use the existing start-identity probe on Windows and treat
    inspection failures as a non-live result; callers then rely on the
    authenticated terminal records rather than an unhandled monitor exception.
    """
    return inspect_process_liveness(pid, expected_start) == ALIVE_AUTHENTICATED


def _assert_registry_path_allowed(path: Path, operation: str) -> None:
    """Reject accidental real-registry access when the test guard is enabled.

    Production keeps the existing repository-local default.  Bounded tests and
    backend smokes opt into this guard by setting
    ``CRACK_TO_LABEL_REAL_REGISTRY_GUARD_ROOT`` to the real registry directory;
    any Trainer registry construction or connection under that directory then
    fails before SQLite can create or mutate a file.
    """
    configured = os.environ.get("CRACK_TO_LABEL_REAL_REGISTRY_GUARD_ROOT", "").strip()
    if not configured:
        return
    guard_root = Path(configured).expanduser().absolute()
    candidate = Path(path).expanduser().absolute()
    try:
        blocked = candidate == guard_root or candidate.is_relative_to(guard_root)
    except AttributeError:  # pragma: no cover - Python 3.10 compatibility
        blocked = str(candidate).casefold().startswith(str(guard_root).casefold() + os.sep)
    if blocked:
        raise RuntimeError(
            "REAL_REGISTRY_ACCESS_BLOCKED "
            f"operation={operation} path={candidate} component=RunRegistry "
            f"pid={os.getpid()}"
        )


class RunRegistry:
    """Transactional SQLite registry separate from the snapshot registry."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path).absolute()
        _assert_registry_path_allowed(self.database_path, "construct")
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        _assert_registry_path_allowed(self.database_path, "sqlite_connect")
        connection = sqlite3.connect(
            self.database_path, timeout=15.0, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    snapshot_content_digest TEXT NOT NULL,
                    snapshot_specification_digest TEXT NOT NULL,
                    model_family_id TEXT NOT NULL,
                    training_adapter_id TEXT NOT NULL,
                    executor_id TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT,
                    current_attempt_id TEXT,
                    parameter_digest TEXT NOT NULL,
                    checkpoint_reference_id TEXT,
                    error_code TEXT,
                    safe_error_message TEXT,
                    current_stage TEXT NOT NULL DEFAULT 'created',
                    latest_safe_message TEXT,
                    FOREIGN KEY(current_attempt_id) REFERENCES attempts(attempt_id)
                        DEFERRABLE INITIALLY DEFERRED
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    status TEXT NOT NULL,
                    process_id INTEGER,
                    process_start_time TEXT,
                    worker_token TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    heartbeat_at TEXT,
                    completed_at TEXT,
                    exit_code INTEGER,
                    failure_code TEXT,
                    safe_failure_message TEXT,
                    execution_bundle_digest TEXT,
                    artifact_manifest_digest TEXT
                    ,launcher_pid INTEGER
                    ,launcher_start_identity TEXT
                    ,launcher_executable_identity TEXT
                    ,worker_pid INTEGER
                    ,worker_parent_pid INTEGER
                    ,worker_start_identity TEXT
                    ,worker_executable_identity TEXT
                    ,worker_authenticated INTEGER NOT NULL DEFAULT 0
                    ,handshake_schema_version INTEGER
                    ,handshake_at TEXT
                    ,diagnostic_id TEXT
                    ,failure_stage TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id),
                    sequence_number INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    safe_message TEXT,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY(attempt_id, sequence_number)
                );
                CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS idx_attempts_run ON attempts(run_id, created_at);
                CREATE TABLE IF NOT EXISTS local_training_lease (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id),
                    device TEXT NOT NULL,
                    acquired_at TEXT NOT NULL,
                    released_at TEXT,
                    release_state TEXT NOT NULL,
                    process_id INTEGER,
                    process_start_time TEXT
                );
                """
            )
            row = db.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()
            if row and int(row["value"]) != RUN_REGISTRY_SCHEMA_VERSION:
                raise LocalExecutionError(
                    "REGISTRY_SCHEMA_UNSUPPORTED",
                    "The local run registry schema is unsupported.",
                )
            db.execute(
                "INSERT OR IGNORE INTO metadata(key,value) VALUES('schema_version',?)",
                (str(RUN_REGISTRY_SCHEMA_VERSION),),
            )
            existing_columns = {
                str(row[1]) for row in db.execute("PRAGMA table_info(attempts)").fetchall()
            }
            additive_columns = {
                "launcher_pid": "INTEGER",
                "launcher_start_identity": "TEXT",
                "launcher_executable_identity": "TEXT",
                "worker_pid": "INTEGER",
                "worker_parent_pid": "INTEGER",
                "worker_start_identity": "TEXT",
                "worker_executable_identity": "TEXT",
                "worker_authenticated": "INTEGER NOT NULL DEFAULT 0",
                "handshake_schema_version": "INTEGER",
                "handshake_at": "TEXT",
                "diagnostic_id": "TEXT",
                "failure_stage": "TEXT",
            }
            for name, definition in additive_columns.items():
                if name not in existing_columns:
                    db.execute(f"ALTER TABLE attempts ADD COLUMN {name} {definition}")
            existing_run_columns = {
                str(row[1]) for row in db.execute("PRAGMA table_info(runs)").fetchall()
            }
            if "started_at" not in existing_run_columns:
                db.execute("ALTER TABLE runs ADD COLUMN started_at TEXT")

    def create_run(self, values: Mapping[str, Any]) -> dict[str, Any]:
        now = utc_now()
        run_id = f"train-run-{uuid.uuid4()}"
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute(
                "SELECT run_id FROM runs WHERE status IN ({}) LIMIT 1".format(
                    ",".join("?" for _ in LOCAL_SLOT_STATES)
                ),
                tuple(sorted(LOCAL_SLOT_STATES)),
            ).fetchone()
            if active:
                db.rollback()
                raise LocalExecutionError(
                    "LOCAL_EXECUTION_BUSY",
                    "Another local execution run is already active.",
                )
            db.execute(
                """
                INSERT INTO runs(
                    run_id,display_name,schema_version,snapshot_id,
                    snapshot_content_digest,snapshot_specification_digest,
                    model_family_id,training_adapter_id,executor_id,execution_mode,
                    status,created_at,updated_at,parameter_digest,
                    checkpoint_reference_id,current_stage,latest_safe_message
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    str(values.get("display_name") or f"Execution dry run {run_id[-8:]}"),
                    RUN_REGISTRY_SCHEMA_VERSION,
                    values["snapshot_id"],
                    values["snapshot_content_digest"],
                    values["snapshot_specification_digest"],
                    values["model_family_id"],
                    values["training_adapter_id"],
                    values["executor_id"],
                    str(values.get("execution_mode") or EXECUTION_MODE),
                    CREATED,
                    now,
                    now,
                    values["parameter_digest"],
                    values.get("checkpoint_reference_id"),
                    "created",
                    "Execution record created.",
                ),
            )
            db.commit()
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> dict[str, Any]:
        _safe_id(run_id, "train-run-")
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not row:
                raise LocalExecutionError("RUN_NOT_FOUND", "The training run was not found.")
            result = dict(row)
            result["attempts"] = [
                dict(item)
                for item in db.execute(
                    "SELECT * FROM attempts WHERE run_id=? ORDER BY created_at", (run_id,)
                ).fetchall()
            ]
            return result

    def list_runs(self, statuses: Iterable[str] | None = None) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            if statuses:
                values = tuple(statuses)
                rows = db.execute(
                    "SELECT * FROM runs WHERE status IN ({}) ORDER BY created_at DESC".format(
                        ",".join("?" for _ in values)
                    ),
                    values,
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC"
                ).fetchall()
        return [self.get_run(str(row["run_id"])) for row in rows]

    def transition(
        self,
        run_id: str,
        new_status: str,
        *,
        current_stage: str | None = None,
        message: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not row:
                db.rollback()
                raise LocalExecutionError("RUN_NOT_FOUND", "The training run was not found.")
            old = str(row["status"])
            if new_status != old and new_status not in VALID_TRANSITIONS.get(old, set()):
                db.rollback()
                raise LocalExecutionError(
                    "INVALID_RUN_TRANSITION",
                    f"Run cannot transition from {old} to {new_status}.",
                )
            completed_at = utc_now() if new_status in TERMINAL_RUN_STATES else None
            db.execute(
                """
                UPDATE runs SET status=?,updated_at=?,completed_at=COALESCE(?,completed_at),
                    current_stage=COALESCE(?,current_stage),
                    latest_safe_message=COALESCE(?,latest_safe_message),
                    error_code=?,safe_error_message=?
                WHERE run_id=?
                """,
                (
                    new_status, utc_now(), completed_at, current_stage, message,
                    error_code, error_message, run_id,
                ),
            )
            db.commit()
        return self.get_run(run_id)

    def create_attempt(self, run_id: str) -> dict[str, Any]:
        attempt_id = f"attempt-{uuid.uuid4()}"
        now = utc_now()
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO attempts(attempt_id,run_id,status,created_at) VALUES(?,?,?,?)",
                (attempt_id, run_id, QUEUED, now),
            )
            db.execute(
                "UPDATE runs SET current_attempt_id=?,updated_at=? WHERE run_id=?",
                (attempt_id, now, run_id),
            )
            db.commit()
        return self.get_attempt(attempt_id)

    def get_attempt(self, attempt_id: str) -> dict[str, Any]:
        _safe_id(attempt_id, "attempt-")
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,)
            ).fetchone()
        if not row:
            raise LocalExecutionError("ATTEMPT_NOT_FOUND", "The execution attempt was not found.")
        return dict(row)

    def update_attempt(self, attempt_id: str, **values: Any) -> dict[str, Any]:
        allowed = {
            "status", "process_id", "process_start_time", "worker_token", "started_at",
            "heartbeat_at", "completed_at", "exit_code", "failure_code",
            "safe_failure_message", "execution_bundle_digest", "artifact_manifest_digest",
            "launcher_pid", "launcher_start_identity", "launcher_executable_identity",
            "worker_pid", "worker_parent_pid", "worker_start_identity",
            "worker_executable_identity", "worker_authenticated", "handshake_schema_version",
            "handshake_at", "diagnostic_id", "failure_stage",
        }
        updates = {key: value for key, value in values.items() if key in allowed}
        if not updates:
            return self.get_attempt(attempt_id)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                f"UPDATE attempts SET {','.join(f'{key}=?' for key in updates)} WHERE attempt_id=?",
                (*updates.values(), attempt_id),
            )
            attempt_started_at = updates.get("started_at")
            if attempt_started_at:
                run_row = db.execute(
                    "SELECT run_id FROM attempts WHERE attempt_id=?",
                    (attempt_id,),
                ).fetchone()
                if run_row:
                    db.execute(
                        """
                        UPDATE runs SET started_at=?
                        WHERE run_id=? AND started_at IS NULL
                        """,
                        (str(attempt_started_at), str(run_row["run_id"])),
                    )
            db.commit()
        return self.get_attempt(attempt_id)

    def set_run_started_at_if_null(self, run_id: str, started_at: str) -> dict[str, Any]:
        """Backfill an older active run from its trusted current attempt."""
        _safe_id(run_id, "train-run-")
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "UPDATE runs SET started_at=? WHERE run_id=? AND started_at IS NULL",
                (str(started_at), run_id),
            )
            db.commit()
        return self.get_run(run_id)

    def append_event(self, event: Mapping[str, Any]) -> bool:
        payload = json.dumps(event.get("payload") or {}, sort_keys=True, separators=(",", ":"))
        with self._lock, closing(self._connect()) as db:
            try:
                db.execute(
                    """
                    INSERT INTO events(
                        attempt_id,sequence_number,event_type,timestamp,stage,
                        safe_message,payload_json
                    ) VALUES(?,?,?,?,?,?,?)
                    """,
                    (
                        event["attempt_id"], int(event["sequence_number"]),
                        str(event["event_type"]), str(event["timestamp"]),
                        str(event.get("stage") or "unknown"),
                        str(event.get("safe_message") or "")[:500], payload[:8192],
                    ),
                )
                return True
            except (sqlite3.IntegrityError, KeyError, TypeError, ValueError):
                return False

    def events(self, run_id: str, after: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        run = self.get_run(run_id)
        attempt_id = run.get("current_attempt_id")
        if not attempt_id:
            return []
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT * FROM events WHERE attempt_id=? AND sequence_number>?
                ORDER BY sequence_number LIMIT ?
                """,
                (attempt_id, max(0, int(after)), min(500, max(1, int(limit)))),
            ).fetchall()
        return [
            {
                **dict(row),
                "payload": json.loads(str(row["payload_json"])),
            }
            for row in rows
        ]

    def acquire_training_lease(
        self, *, run_id: str, attempt_id: str, device: str
    ) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM local_training_lease WHERE singleton=1 AND release_state='acquired'"
            ).fetchone()
            if existing:
                db.rollback()
                if existing["run_id"] == run_id and existing["attempt_id"] == attempt_id:
                    return dict(existing)
                raise LocalExecutionError(
                    "LOCAL_TRAINING_LEASE_BUSY",
                    "Another real local training attempt owns the exclusive compute lease.",
                )
            db.execute(
                """
                INSERT INTO local_training_lease(
                    singleton,run_id,attempt_id,device,acquired_at,released_at,
                    release_state,process_id,process_start_time
                ) VALUES(1,?,?,?,?,NULL,'acquired',NULL,NULL)
                ON CONFLICT(singleton) DO UPDATE SET
                    run_id=excluded.run_id,attempt_id=excluded.attempt_id,
                    device=excluded.device,acquired_at=excluded.acquired_at,
                    released_at=NULL,release_state='acquired',process_id=NULL,
                    process_start_time=NULL
                """,
                (run_id, attempt_id, device, utc_now()),
            )
            result = dict(
                db.execute("SELECT * FROM local_training_lease WHERE singleton=1").fetchone()
            )
            db.commit()
            return result

    def bind_training_lease_process(
        self, *, run_id: str, attempt_id: str, process_id: int, process_start_time: str | None
    ) -> None:
        with self._lock, closing(self._connect()) as db:
            updated = db.execute(
                """
                UPDATE local_training_lease SET process_id=?,process_start_time=?
                WHERE singleton=1 AND release_state='acquired' AND run_id=? AND attempt_id=?
                """,
                (process_id, process_start_time, run_id, attempt_id),
            )
            if updated.rowcount != 1:
                raise LocalExecutionError("TRAINING_LEASE_LOST", "The exclusive training lease was lost.")

    def training_lease(self) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM local_training_lease WHERE singleton=1").fetchone()
            return dict(row) if row else None

    def release_training_lease(
        self, *, run_id: str, attempt_id: str, release_state: str
    ) -> bool:
        with self._lock, closing(self._connect()) as db:
            updated = db.execute(
                """
                UPDATE local_training_lease SET release_state=?,released_at=?
                WHERE singleton=1 AND release_state='acquired' AND run_id=? AND attempt_id=?
                """,
                (release_state, utc_now(), run_id, attempt_id),
            )
            return updated.rowcount == 1


def build_execution_bundle(
    *,
    run: Mapping[str, Any],
    attempt_id: str,
    parameters: Mapping[str, Any],
    checkpoint_reference: Mapping[str, Any],
    environment_preflight: Mapping[str, Any],
    resource_preflight: Mapping[str, Any],
) -> dict[str, Any]:
    if any(
        key.lower() in {"command", "shell", "env", "environment_variables", "executable_path"}
        for key in parameters
    ):
        raise LocalExecutionError(
            "UNSAFE_EXECUTION_INPUT", "Free-form execution input is not accepted."
        )
    payload = {
        "schema_version": EXECUTION_BUNDLE_SCHEMA_VERSION,
        "run_id": run["run_id"],
        "attempt_id": attempt_id,
        "snapshot_id": run["snapshot_id"],
        "snapshot_content_digest": run["snapshot_content_digest"],
        "snapshot_specification_digest": run["snapshot_specification_digest"],
        "model_family_id": run["model_family_id"],
        "training_adapter_id": run["training_adapter_id"],
        "executor_id": "local",
        "execution_mode": EXECUTION_MODE,
        "validated_parameters": dict(sorted(parameters.items())),
        "checkpoint_reference": dict(checkpoint_reference),
        "environment_requirements": {
            "worker_protocol_version": WORKER_PROTOCOL_VERSION,
            "preflight_state": environment_preflight.get("state", "UNKNOWN"),
        },
        "resource_requirements": {
            "dry_run_cpu_safe": True,
            "gpu_lease_acquired": False,
            "preflight_state": resource_preflight.get("state", "UNKNOWN"),
        },
        "worker_entrypoint_id": WORKER_ENTRYPOINT_ID,
        "artifact_contract": {
            "required": ["dry_run_report.json", "artifact_manifest.json"],
            "checkpoints_allowed": False,
            "metrics_allowed": False,
        },
        "event_protocol_version": EVENT_SCHEMA_VERSION,
    }
    digest = sha256_bytes(canonical_json_bytes(payload, pretty=False))
    return {
        **payload,
        "bundle_id": f"execution-bundle-{digest[7:31]}",
        "bundle_digest": digest,
        "created_at": utc_now(),
    }


def validate_execution_bundle(bundle: Mapping[str, Any]) -> None:
    if int(bundle.get("schema_version", 0)) != EXECUTION_BUNDLE_SCHEMA_VERSION:
        raise LocalExecutionError("BUNDLE_SCHEMA_UNSUPPORTED", "Execution bundle schema is invalid.")
    if bundle.get("worker_entrypoint_id") != WORKER_ENTRYPOINT_ID:
        raise LocalExecutionError("ENTRYPOINT_REJECTED", "Worker entrypoint is not allowlisted.")
    semantic = {
        key: value
        for key, value in bundle.items()
        if key not in {"bundle_id", "bundle_digest", "created_at"}
    }
    expected = sha256_bytes(canonical_json_bytes(semantic, pretty=False))
    if bundle.get("bundle_digest") != expected:
        raise LocalExecutionError("BUNDLE_DIGEST_MISMATCH", "Execution bundle digest is invalid.")
    serialized = json.dumps(bundle)
    if any(token in serialized for token in ('"command"', '"shell"', '"environment_variables"')):
        raise LocalExecutionError("UNSAFE_EXECUTION_INPUT", "Execution bundle contains unsafe input.")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def local_environment_preflight(
    *, run_root: Path, snapshot_root: Path, active_inference: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    started = time.perf_counter()
    warnings: list[dict[str, str]] = []
    run_root = Path(run_root).absolute()
    run_root.mkdir(parents=True, exist_ok=True)
    writable = os.access(run_root, os.W_OK)
    disk = shutil.disk_usage(run_root)
    torch_version = _package_version("torch")
    ultralytics_version = _package_version("ultralytics")
    if ultralytics_version is None:
        warnings.append({
            "code": "REAL_TRAINING_DEPENDENCY_MISSING",
            "message": "Ultralytics is not installed; the structured dry run remains supported.",
        })
    inference = dict(active_inference or {})
    if inference.get("active_model"):
        warnings.append({
            "code": "INFERENCE_UNLOAD_REQUIRED_FOR_REAL_TRAINING",
            "message": (
                f"Real local training would require unloading the active "
                f"{inference['active_model']} model. No model will be unloaded during this dry run."
            ),
        })
    memory_total = None
    memory_available = None
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            memory_total, memory_available = status.ullTotalPhys, status.ullAvailPhys
        else:
            page = os.sysconf("SC_PAGE_SIZE")
            memory_total = page * os.sysconf("SC_PHYS_PAGES")
            memory_available = page * os.sysconf("SC_AVPHYS_PAGES")
    except Exception:
        warnings.append({"code": "MEMORY_UNKNOWN", "message": "System memory could not be measured."})
    state = "SUPPORTED_WITH_WARNINGS" if warnings else "SUPPORTED"
    if not writable:
        state = "UNSUPPORTED"
    return {
        "schema_version": 1,
        "state": state,
        "reason_codes": [item["code"] for item in warnings],
        "warnings": warnings,
        "python": {
            "executable_identity": Path(sys.executable).name,
            "version": platform.python_version(),
        },
        "platform": platform.platform(),
        "application_worker_module_available": True,
        "process_launch_supported": True,
        "run_root_writable": writable,
        "snapshot_root_readable": os.access(snapshot_root, os.R_OK),
        "free_disk_bytes": disk.free,
        "total_memory_bytes": memory_total,
        "available_memory_bytes": memory_available,
        "cpu_count": os.cpu_count(),
        "cuda": {"availability": "UNKNOWN", "initialized": False},
        "gpu": {
            "identity": None, "total_vram_bytes": None, "free_vram_bytes": None,
            "queried_without_framework_initialization": True,
        },
        "active_inference": inference,
        "framework_metadata": {
            "torch_version": torch_version,
            "ultralytics_version": ultralytics_version,
            "metadata_only": True,
        },
        "training_environment_identity": {
            "worker_protocol_version": WORKER_PROTOCOL_VERSION,
            "local_executor_version": LOCAL_EXECUTOR_VERSION,
            "training_adapter_version": "planning-v1",
        },
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "dry_run_supported": writable,
        "training_supported": False,
        "can_start_training": False,
    }


def resource_preflight(active_inference: Mapping[str, Any] | None = None) -> dict[str, Any]:
    inference = dict(active_inference or {})
    needs_unload = bool(inference.get("active_model"))
    return {
        "schema_version": 1,
        "state": "REQUIRES_INFERENCE_UNLOAD" if needs_unload else "SUPPORTED",
        "active_inference_model": inference.get("active_model"),
        "active_inference_requests": int(inference.get("active_requests") or 0),
        "gpu_identity": None,
        "total_vram_bytes": None,
        "free_vram_bytes": None,
        "exclusive_training_ownership_required": True,
        "inference_unload_required_for_real_training": needs_unload,
        "unsaved_annotation_work": bool(inference.get("unsaved_annotation_work")),
        "gpu_lease_acquired": False,
        "inference_changed": False,
        "dry_run_cpu_safe": True,
    }


class LocalDryRunExecutor(TrainingExecutor):
    """Allowlisted local executor for dry runs and bounded real training."""

    def __init__(
        self,
        training_root: Path | None = None,
        snapshot_registry: Any | None = None,
    ):
        self.training_root = Path(training_root).absolute() if training_root else None
        self.snapshot_registry = snapshot_registry

    def capabilities(self) -> ExecutorCapability:
        return ExecutorCapability(
            executor_id="local",
            display_name="Local Trainer executor",
            local=True,
            remote=False,
            dry_run_supported=True,
            training_supported=True,
        )

    def validate_profile(self, profile: Mapping[str, Any]) -> None:
        if profile.get("execution_mode", EXECUTION_MODE) not in {
            EXECUTION_MODE,
            REAL_EXECUTION_MODE,
        }:
            raise LocalExecutionError("EXECUTION_MODE_REJECTED", "The local execution mode is unsupported.")

    def probe_environment(self, profile: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.training_root is None:
            return {"state": "UNKNOWN", "dry_run_supported": True, "training_supported": False}
        return local_environment_preflight(
            run_root=self.training_root / "runs",
            snapshot_root=self.training_root / "snapshots",
        )

    def estimate(self, bundle: ExecutionBundleDescriptor, profile: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"execution_mode": EXECUTION_MODE, "gpu_required": False}

    def stage_snapshot(self, bundle: ExecutionBundleDescriptor, profile: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"snapshot_copied": False, "snapshot_consumed_read_only": True}

    def start(self, bundle: ExecutionBundleDescriptor, idempotency_key: str) -> Mapping[str, Any]:
        raise LocalExecutionError("USE_RUN_SERVICE", "Use the durable local run service.")

    def reconcile(self, execution_id: str) -> Mapping[str, Any]:
        raise LocalExecutionError("USE_RUN_SERVICE", "Use the durable local run service.")

    def status(self, execution_id: str) -> Mapping[str, Any]:
        raise LocalExecutionError("USE_RUN_SERVICE", "Use the durable local run service.")

    def stream_events(self, execution_id: str, cursor: str | None) -> Iterable[TrainingEvent]:
        return ()

    def cancel(self, execution_id: str) -> None:
        raise LocalExecutionError("USE_RUN_SERVICE", "Use the durable local run service.")

    def collect_artifacts(self, execution_id: str) -> Mapping[str, Any]:
        raise LocalExecutionError("USE_RUN_SERVICE", "Use the durable local run service.")

    def cleanup(self, execution_id: str) -> None:
        return None


class LocalRunService:
    """Durable lifecycle supervisor for one active local dry run."""

    def __init__(
        self,
        training_root: Path,
        snapshot_registry: Any,
        *,
        python_executable: str | None = None,
        weights_root: Path | None = None,
        inference_state_provider: Callable[[], Mapping[str, Any]] | None = None,
        inference_transition: Callable[[str, bool], Mapping[str, Any]] | None = None,
        resource_release: Callable[[Mapping[str, Any]], None] | None = None,
    ):
        self.training_root = Path(training_root).absolute()
        self.runs_root = contained_path(self.training_root, "runs")
        self.snapshots_root = contained_path(self.training_root, "snapshots")
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.registry = RunRegistry(contained_path(self.training_root, "run_registry.sqlite3"))
        self.snapshot_registry = snapshot_registry
        self.python_executable = str(python_executable or sys.executable)
        self.weights_root = (
            Path(weights_root).absolute()
            if weights_root is not None
            else Path(__file__).resolve().parents[2] / "weights"
        )
        self.inference_state_provider = inference_state_provider or (lambda: {})
        self.inference_transition = inference_transition or (
            lambda _device, _confirmed: {
                "inference_unloaded": False,
                "previous_inference": None,
            }
        )
        self.resource_release = resource_release or (lambda _state: None)
        self._lock = threading.RLock()
        self._processes: dict[str, subprocess.Popen[Any]] = {}
        self._monitors: dict[str, threading.Thread] = {}
        self._worker_tmp_paths: dict[str, Path] = {}
        self.reconcile_all()

    def close(self) -> None:
        """Cooperatively stop owned workers and close monitor activity."""
        for run in self.registry.list_runs(ACTIVE_RUN_STATES):
            try:
                self.cancel(str(run["run_id"]))
            except Exception:
                pass
        for monitor in tuple(self._monitors.values()):
            monitor.join(timeout=5)

    def _snapshot(self, snapshot_id: str) -> tuple[dict[str, Any], Path, dict[str, Any]]:
        record = self.snapshot_registry.get_internal(snapshot_id)
        if not record or record.get("state") != READY:
            raise LocalExecutionError(
                "SNAPSHOT_NOT_READY", "Only a READY immutable snapshot may be executed."
            )
        snapshot_dir = contained_path(self.snapshots_root, snapshot_id, must_exist=True)
        verification = verify_snapshot_directory(snapshot_dir)
        if not verification["verified"] or verification["content_digest"] != record.get("content_digest"):
            raise LocalExecutionError(
                "SNAPSHOT_INTEGRITY_FAILED", "Snapshot integrity verification failed."
            )
        return record, snapshot_dir, verification

    def create_run(
        self,
        *,
        snapshot_id: str,
        model_family_id: str,
        training_adapter_id: str,
        executor_id: str,
        execution_mode: str,
        display_name: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        checkpoint_reference_id: str | None = None,
        diagnostic_only: bool = False,
    ) -> dict[str, Any]:
        if executor_id != "local" or execution_mode not in {EXECUTION_MODE, REAL_EXECUTION_MODE}:
            raise LocalExecutionError("EXECUTOR_REJECTED", "The requested local execution mode is unsupported.")
        if diagnostic_only and execution_mode != REAL_EXECUTION_MODE:
            raise LocalExecutionError("DIAGNOSTIC_MODE_REJECTED", "Diagnostics are available only for the allowlisted local worker.")
        record, snapshot_dir, _verification = self._snapshot(snapshot_id)
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        parameters_doc = json.loads((snapshot_dir / "parameters.json").read_text(encoding="utf-8"))
        checkpoint = json.loads((snapshot_dir / "checkpoint_reference.json").read_text(encoding="utf-8"))
        if model_family_id != manifest.get("model_family_id") or training_adapter_id != manifest.get("training_adapter_id"):
            raise LocalExecutionError("SNAPSHOT_ADAPTER_MISMATCH", "Snapshot does not match the selected model and adapter.")
        snapshot_parameters = dict(parameters_doc.get("parameters") or {})
        selected_parameters = snapshot_parameters
        selected_checkpoint = checkpoint.get("registry_id")
        if execution_mode == REAL_EXECUTION_MODE:
            from models.train.ultralytics import validate_real_training_parameters

            selected_parameters = validate_real_training_parameters(
                dict(parameters if isinstance(parameters, Mapping) else {})
            )
            selected_checkpoint = checkpoint_reference_id
            if not selected_checkpoint:
                raise LocalExecutionError(
                    "BASE_CHECKPOINT_REQUIRED",
                    "Select a policy-approved local base checkpoint before real training.",
                )
        parameter_digest = sha256_bytes(
            canonical_json_bytes(selected_parameters, pretty=False)
        )
        run = self.registry.create_run(
            {
                "display_name": display_name or (
                    f"Local YOLO11 training {snapshot_id[-8:]}"
                    if execution_mode == REAL_EXECUTION_MODE
                    else None
                ),
                "snapshot_id": snapshot_id,
                "snapshot_content_digest": record["content_digest"],
                "snapshot_specification_digest": record["specification_digest"],
                "model_family_id": model_family_id,
                "training_adapter_id": training_adapter_id,
                "executor_id": executor_id,
                "execution_mode": execution_mode,
                "parameter_digest": parameter_digest,
                "checkpoint_reference_id": selected_checkpoint,
            }
        )
        run_dir = self._run_dir(str(run["run_id"]))
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json_atomic(
            contained_path(run_dir, "run_manifest.json"),
            {
                "schema_version": RUN_REGISTRY_SCHEMA_VERSION,
                "run_id": run["run_id"],
                "snapshot_id": snapshot_id,
                "snapshot_content_digest": record["content_digest"],
                "snapshot_specification_digest": record["specification_digest"],
                "model_family_id": model_family_id,
                "training_adapter_id": training_adapter_id,
                "executor_id": executor_id,
                "execution_mode": execution_mode,
                "created_at": run["created_at"],
                "validated_parameters": selected_parameters,
                "parameter_digest": parameter_digest,
                "checkpoint_reference_id": selected_checkpoint,
                "model_training_performed": execution_mode == REAL_EXECUTION_MODE and not diagnostic_only,
                "diagnostic_only": bool(diagnostic_only),
                "model_registered": False,
                "model_activated": False,
            },
        )
        return run

    def _run_manifest(self, run_id: str) -> dict[str, Any]:
        path = contained_path(self._run_dir(run_id), "run_manifest.json", must_exist=True)
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}

    def _is_diagnostic_run(self, run_id: str) -> bool:
        try:
            return bool(self._run_manifest(run_id).get("diagnostic_only"))
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            return False

    def _is_diagnostic_attempt(self, run_id: str, attempt_id: str) -> bool:
        try:
            bundle = self._read_bounded_json(
                contained_path(self._attempt_dir(run_id, attempt_id), "execution_bundle.json")
            )
            return bool((bundle or {}).get("diagnostic_only"))
        except (OSError, TypeError, ValueError):
            return False

    def _run_dir(self, run_id: str) -> Path:
        return contained_path(self.runs_root, _safe_id(run_id, "train-run-"))

    def _attempt_dir(self, run_id: str, attempt_id: str) -> Path:
        return contained_path(self._run_dir(run_id), Path("attempts") / _safe_id(attempt_id, "attempt-"))

    def _prepare_worker_tmp(self, attempt_id: str, worker_temp: Path) -> tuple[Path, bool]:
        """Return the TMP path used by the isolated worker.

        The normal attempt-owned path remains the default.  On Windows, a
        deeply nested disposable training root can exceed the legacy path
        limit used by a native extension during import.  In that case create
        a short, uniquely prefixed scratch directory beneath the OS temp
        directory.  It is still owned by this attempt and is removed by the
        monitor after the worker exits.
        """
        worker_temp = Path(worker_temp)
        if os.name != "nt" or len(str(worker_temp)) < WINDOWS_WORKER_TMP_PATH_LIMIT:
            return worker_temp, False
        temp_parent = Path(tempfile.gettempdir()).absolute()
        if len(str(temp_parent)) >= WINDOWS_WORKER_TMP_PATH_LIMIT - 48:
            raise LocalExecutionError(
                "WORKER_TEMP_PATH_TOO_LONG",
                "The isolated worker temporary directory exceeds the Windows path limit.",
            )
        try:
            short_tmp = Path(
                tempfile.mkdtemp(
                    prefix=f"{WORKER_TMP_PREFIX}{str(attempt_id)[-12:]}-",
                    dir=str(temp_parent),
                )
            )
        except OSError as exc:
            raise LocalExecutionError(
                "WORKER_TEMP_PATH_TOO_LONG",
                "The isolated worker temporary directory could not be created safely.",
            ) from exc
        if len(str(short_tmp)) >= WINDOWS_WORKER_TMP_PATH_LIMIT:
            shutil.rmtree(short_tmp, ignore_errors=True)
            raise LocalExecutionError(
                "WORKER_TEMP_PATH_TOO_LONG",
                "The isolated worker temporary directory exceeds the Windows path limit.",
            )
        return short_tmp, True

    def _cleanup_worker_tmp(self, run_id: str, attempt_id: str) -> None:
        """Remove only the short scratch directory created for an attempt."""
        short_tmp = self._worker_tmp_paths.pop(attempt_id, None)
        if short_tmp is None:
            metadata = self._read_bounded_json(
                contained_path(
                    self._attempt_dir(run_id, attempt_id),
                    "worker_environment.json",
                )
            )
            if not metadata or not metadata.get("tmp_is_short_scratch"):
                return
            try:
                short_tmp = Path(str(metadata.get("tmp") or ""))
            except (TypeError, ValueError):
                return
        try:
            expected_parent = Path(tempfile.gettempdir()).absolute()
            if (
                os.path.normcase(str(short_tmp.parent))
                != os.path.normcase(str(expected_parent))
                or not short_tmp.name.startswith(WORKER_TMP_PREFIX)
            ):
                return
            shutil.rmtree(short_tmp, ignore_errors=True)
        except (OSError, ValueError):
            pass

    def start(
        self,
        run_id: str,
        *,
        confirm_inference_unload: bool = False,
        client_safety: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            run = self.registry.get_run(run_id)
            if run["status"] in {STARTING, RUNNING, COLLECTING_ARTIFACTS, VERIFYING}:
                return run
            if run["status"] != CREATED:
                raise LocalExecutionError("RUN_NOT_STARTABLE", "This run cannot be started.")
            if run["execution_mode"] == REAL_EXECUTION_MODE:
                return self._start_real_attempt(
                    run,
                    confirm_inference_unload=confirm_inference_unload,
                    client_safety=client_safety or {},
                    diagnostic_only=self._is_diagnostic_run(run_id),
                )
            return self._start_attempt(run)

    def start_diagnostic(self, run_id: str, *, fault_injection: str | None = None) -> dict[str, Any]:
        """Start the allowlisted real worker in model-load-only diagnostic mode."""
        with self._lock:
            run = self.registry.get_run(run_id)
            if run.get("execution_mode") != REAL_EXECUTION_MODE or not self._is_diagnostic_run(run_id):
                raise LocalExecutionError("DIAGNOSTIC_MODE_REJECTED", "The run is not an allowlisted worker diagnostic.")
            if run.get("status") != CREATED:
                raise LocalExecutionError("RUN_NOT_STARTABLE", "This diagnostic run cannot be started.")
            if fault_injection not in (None, "ultralytics_import_oserror"):
                raise LocalExecutionError("DIAGNOSTIC_FAULT_REJECTED", "The requested diagnostic fault is not allowlisted.")
            return self._start_real_attempt(
                run,
                confirm_inference_unload=False,
                client_safety={"diagnostic_only": True},
                diagnostic_only=True,
                fault_injection=fault_injection,
            )

    def retry(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.registry.get_run(run_id)
            if run["status"] not in RETRYABLE_RUN_STATES:
                raise LocalExecutionError("RUN_NOT_RETRYABLE", "This run cannot be retried.")
            # A retry is explicit but preserves history. Move through VALIDATING
            # without pretending the terminal attempt itself became active.
            with self.registry._lock, closing(self.registry._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "UPDATE runs SET status=?,updated_at=?,completed_at=NULL,error_code=NULL,safe_error_message=NULL WHERE run_id=?",
                    (CREATED, utc_now(), run_id),
                )
                db.commit()
            reset = self.registry.get_run(run_id)
            if reset["execution_mode"] == REAL_EXECUTION_MODE:
                return reset
            return self._start_attempt(reset)

    def _start_attempt(self, run: Mapping[str, Any]) -> dict[str, Any]:
        self.registry.transition(run["run_id"], VALIDATING, current_stage="validating_snapshot", message="Validating immutable snapshot.")
        record, snapshot_dir, verification = self._snapshot(str(run["snapshot_id"]))
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        parameters_doc = json.loads((snapshot_dir / "parameters.json").read_text(encoding="utf-8"))
        checkpoint = json.loads((snapshot_dir / "checkpoint_reference.json").read_text(encoding="utf-8"))
        preflight = local_environment_preflight(
            run_root=self.runs_root, snapshot_root=self.snapshots_root
        )
        resources = resource_preflight()
        if preflight["state"] == "UNSUPPORTED":
            return self.registry.transition(
                run["run_id"], FAILED, current_stage="environment_preflight",
                error_code="ENVIRONMENT_UNSUPPORTED",
                error_message="The local dry-run environment is unsupported.",
            )
        self.registry.transition(run["run_id"], QUEUED, current_stage="queued", message="Execution dry run queued.")
        attempt = self.registry.create_attempt(str(run["run_id"]))
        attempt_dir = self._attempt_dir(str(run["run_id"]), attempt["attempt_id"])
        artifacts = contained_path(attempt_dir, "artifacts")
        logs = contained_path(attempt_dir, "logs")
        artifacts.mkdir(parents=True, exist_ok=False)
        logs.mkdir(parents=True, exist_ok=False)
        bundle = build_execution_bundle(
            run=run,
            attempt_id=attempt["attempt_id"],
            parameters=parameters_doc.get("parameters") or {},
            checkpoint_reference={
                key: checkpoint.get(key)
                for key in ("registry_id", "family_id", "model_size", "pretrained", "status")
            },
            environment_preflight=preflight,
            resource_preflight=resources,
        )
        validate_execution_bundle(bundle)
        bundle_path = contained_path(attempt_dir, "execution_bundle.json")
        _write_json_atomic(bundle_path, bundle)
        try:
            bundle_path.chmod(0o444)
        except OSError:
            pass
        _write_json_atomic(contained_path(attempt_dir, "preflight.json"), {
            "environment": preflight, "resources": resources
        })
        token = secrets.token_urlsafe(32)
        self.registry.update_attempt(
            attempt["attempt_id"],
            status=STARTING,
            worker_token=token,
            execution_bundle_digest=bundle["bundle_digest"],
            started_at=utc_now(),
        )
        self.registry.transition(
            str(run["run_id"]), STARTING, current_stage="launching_worker",
            message="Launching isolated dry-run worker.",
        )
        stdout_path = contained_path(logs, "stdout.log")
        stderr_path = contained_path(logs, "stderr.log")
        argv = [
            self.python_executable,
            "-m",
            "core.trainer.local_dry_run_worker",
            "--training-root",
            str(self.training_root),
            "--bundle",
            str(bundle_path),
            f"--worker-token={token}",
        ]
        environment = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        try:
            stdout_handle = stdout_path.open("wb")
            stderr_handle = stderr_path.open("wb")
            process = subprocess.Popen(
                argv,
                cwd=Path(__file__).resolve().parents[2],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                shell=False,
                creationflags=flags,
            )
        except Exception as exc:
            try:
                stdout_handle.close()
                stderr_handle.close()
            except Exception:
                pass
            self.registry.update_attempt(
                attempt["attempt_id"], status=FAILED, completed_at=utc_now(),
                failure_code="PROCESS_LAUNCH_FAILED",
                safe_failure_message="The isolated dry-run worker could not be launched.",
            )
            return self.registry.transition(
                str(run["run_id"]), FAILED, current_stage="launching_worker",
                error_code="PROCESS_LAUNCH_FAILED",
                error_message="The isolated dry-run worker could not be launched.",
            )
        start_identity = process_start_identity(process.pid)
        self.registry.update_attempt(
            attempt["attempt_id"], status=RUNNING, process_id=process.pid,
            process_start_time=start_identity, heartbeat_at=utc_now(),
        )
        self.registry.transition(
            str(run["run_id"]), RUNNING, current_stage="worker_started",
            message="Dry-run worker started.",
        )
        self._processes[attempt["attempt_id"]] = process
        monitor = threading.Thread(
            target=self._monitor,
            args=(str(run["run_id"]), attempt["attempt_id"], process, stdout_handle, stderr_handle),
            daemon=True,
            name=f"trainer-run-monitor-{attempt['attempt_id'][-8:]}",
        )
        self._monitors[attempt["attempt_id"]] = monitor
        monitor.start()
        return self.registry.get_run(str(run["run_id"]))

    def _start_real_attempt(
        self,
        run: Mapping[str, Any],
        *,
        confirm_inference_unload: bool,
        client_safety: Mapping[str, Any],
        diagnostic_only: bool = False,
        fault_injection: str | None = None,
    ) -> dict[str, Any]:
        from .checkpoints import validate_base_checkpoint_reference
        from models.train.ultralytics import (
            DIAGNOSTIC_FAULTS,
            build_real_execution_bundle,
            prepare_ultralytics_dataset,
            real_training_preflight,
            validate_real_execution_bundle,
        )

        if any(
            bool(client_safety.get(key))
            for key in (
                "unsaved_annotation_work",
                "annotation_save_in_progress",
                "unresolved_preview",
            )
        ):
            raise LocalExecutionError(
                "UNSAVED_ANNOTATION_WORK",
                "Save or cancel current annotation edits and previews before training.",
            )
        if diagnostic_only and str((run.get("execution_mode") or "")) != REAL_EXECUTION_MODE:
            raise LocalExecutionError("DIAGNOSTIC_MODE_REJECTED", "The diagnostic worker must use the real local execution contract.")
        if fault_injection is not None and fault_injection not in DIAGNOSTIC_FAULTS:
            raise LocalExecutionError("DIAGNOSTIC_FAULT_REJECTED", "The requested diagnostic fault is not allowlisted.")
        record, snapshot_dir, _verification = self._snapshot(str(run["snapshot_id"]))
        run_manifest = json.loads(
            contained_path(self._run_dir(str(run["run_id"])), "run_manifest.json", must_exist=True)
            .read_text(encoding="utf-8")
        )
        parameters = dict(run_manifest.get("validated_parameters") or {})
        checkpoint = validate_base_checkpoint_reference(
            weights_root=self.weights_root,
            registry_id=str(run.get("checkpoint_reference_id") or ""),
            family_id=str(run["model_family_id"]),
            model_size=str(parameters.get("model_size") or ""),
            pretrained=True,
        ).to_dict()
        inference_state = {
            **dict(self.inference_state_provider() or {}),
            **{
                key: bool(client_safety.get(key))
                for key in (
                    "unsaved_annotation_work",
                    "annotation_save_in_progress",
                    "unresolved_preview",
                )
            },
        }
        preflight = real_training_preflight(
            run_root=self.runs_root,
            snapshot_root=self.snapshots_root,
            weights_root=self.weights_root,
            parameters=parameters,
            checkpoint_registry_id=str(run.get("checkpoint_reference_id") or ""),
            active_inference=inference_state,
            snapshot_record=record,
        )
        if preflight["reason_codes"]:
            raise LocalExecutionError(
                str(preflight["reason_codes"][0]),
                "Real local training preflight did not pass. Review environment, checkpoint, and resource requirements.",
            )
        if preflight["inference_unload_required"] and not confirm_inference_unload:
            raise LocalExecutionError(
                "INFERENCE_UNLOAD_CONFIRMATION_REQUIRED",
                "Explicitly confirm unloading the active inference model before GPU training.",
            )
        self.registry.transition(
            str(run["run_id"]),
            VALIDATING,
            current_stage="preparing_execution_data",
            message="Preparing a physically isolated Ultralytics dataset.",
        )
        attempt = self.registry.create_attempt(str(run["run_id"]))
        attempt_id = str(attempt["attempt_id"])
        attempt_dir = self._attempt_dir(str(run["run_id"]), attempt_id)
        artifacts = contained_path(attempt_dir, "artifacts")
        logs = contained_path(attempt_dir, "logs")
        workspace = contained_path(attempt_dir, "workspace")
        output = contained_path(attempt_dir, "training_output")
        artifacts.mkdir(parents=True, exist_ok=False)
        logs.mkdir(parents=True, exist_ok=False)
        workspace.mkdir(parents=True, exist_ok=False)
        output.mkdir(parents=True, exist_ok=False)
        try:
            dataset_report = prepare_ultralytics_dataset(
                snapshot_dir=snapshot_dir,
                workspace_dir=workspace,
                expected_snapshot_digest=str(run["snapshot_content_digest"]),
            )
            _write_json_atomic(
                contained_path(attempt_dir, "derived_dataset_report.json"),
                dataset_report,
            )
            self.registry.transition(
                str(run["run_id"]),
                QUEUED,
                current_stage="acquiring_resources",
                message="Acquiring the exclusive local training lease.",
            )
            if diagnostic_only:
                transition_state = {
                    "inference_unloaded": False,
                    "previous_inference": None,
                }
            else:
                self.registry.acquire_training_lease(
                    run_id=str(run["run_id"]),
                    attempt_id=attempt_id,
                    device=str(parameters["device"]),
                )
                transition_state = dict(
                    self.inference_transition(
                        str(parameters["device"]),
                        bool(confirm_inference_unload),
                    )
                )
                if preflight["inference_unload_required"] and not transition_state.get("inference_unloaded"):
                    raise LocalExecutionError(
                        "INFERENCE_UNLOAD_FAILED",
                        "The active inference runner could not be safely unloaded.",
                    )
            resource_state = {
                "exclusive_lease_acquired": not diagnostic_only,
                "device": parameters["device"],
                "inference_unloaded": bool(transition_state.get("inference_unloaded")),
                "previous_inference": transition_state.get("previous_inference"),
            }
            _write_json_atomic(contained_path(attempt_dir, "resource_transition.json"), resource_state)
            bundle = build_real_execution_bundle(
                run=run,
                attempt_id=attempt_id,
                parameters=parameters,
                checkpoint=checkpoint,
                environment=preflight,
                resources=resource_state,
                dataset_report=dataset_report,
                diagnostic_only=diagnostic_only,
            )
            validate_real_execution_bundle(bundle)
            bundle_path = contained_path(attempt_dir, "execution_bundle.json")
            _write_json_atomic(bundle_path, bundle)
            try:
                bundle_path.chmod(0o444)
            except OSError:
                pass
            _write_json_atomic(
                contained_path(attempt_dir, "preflight.json"),
                {"environment": preflight, "resources": resource_state},
            )
            token = secrets.token_urlsafe(32)
            self.registry.update_attempt(
                attempt_id,
                status=STARTING,
                worker_token=token,
                execution_bundle_digest=bundle["bundle_digest"],
                started_at=utc_now(),
            )
            self.registry.transition(
                str(run["run_id"]),
                STARTING,
                current_stage="launching_training_worker",
                message="Launching the isolated Ultralytics training worker.",
            )
            stdout_path = contained_path(logs, "stdout.log")
            stderr_path = contained_path(logs, "stderr.log")
            argv = [
                self.python_executable,
                "-m",
                "models.train.ultralytics.ultralytics_training_worker",
                "--training-root",
                str(self.training_root),
                "--weights-root",
                str(self.weights_root),
                "--bundle",
                str(bundle_path),
                f"--worker-token={token}",
            ]

            worker_environment_root = contained_path(
                attempt_dir,
                "worker_environment",
            )
            worker_home = contained_path(worker_environment_root, "home")
            worker_temp = contained_path(worker_environment_root, "temp")
            worker_appdata = contained_path(worker_environment_root, "appdata")
            worker_local_appdata = contained_path(
                worker_environment_root,
                "localappdata",
            )
            matplotlib_config = contained_path(
                worker_environment_root,
                "matplotlib",
            )
            framework_config = contained_path(
                attempt_dir,
                "framework_config",
            )

            for directory in (
                worker_home,
                worker_temp,
                worker_appdata,
                worker_local_appdata,
                matplotlib_config,
                framework_config,
            ):
                directory.mkdir(parents=True, exist_ok=True)

            environment = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
                # Windows extension modules require the operating-system
                # identity, but the worker otherwise receives a constrained
                # and attempt-owned environment.
                "SystemRoot": os.environ.get(
                    "SystemRoot",
                    os.environ.get("WINDIR", ""),
                ),
                "WINDIR": os.environ.get(
                    "WINDIR",
                    os.environ.get("SystemRoot", ""),
                ),
                "HOME": str(worker_home),
                "USERPROFILE": str(worker_home),
                "TEMP": str(worker_temp),
                "TMP": str(worker_temp),
                "APPDATA": str(worker_appdata),
                "LOCALAPPDATA": str(worker_local_appdata),
                "MPLCONFIGDIR": str(matplotlib_config),
                "YOLO_OFFLINE": "true",
                "WANDB_DISABLED": "true",
                "WANDB_MODE": "disabled",
                "COMET_MODE": "DISABLED",
                "HUB_SDK_OFFLINE": "true",
                "YOLO_CONFIG_DIR": str(framework_config),
                "CUDA_VISIBLE_DEVICES": "",
            }

            worker_tmp, tmp_is_short_scratch = self._prepare_worker_tmp(
                attempt_id,
                worker_temp,
            )
            if tmp_is_short_scratch:
                self._worker_tmp_paths[attempt_id] = worker_tmp
                environment["TMP"] = str(worker_tmp)
            _write_json_atomic(
                contained_path(attempt_dir, "worker_environment.json"),
                {
                    "schema_version": 1,
                    "attempt_id": attempt_id,
                    "temp": str(worker_temp),
                    "tmp": str(worker_tmp),
                    "tmp_is_short_scratch": tmp_is_short_scratch,
                },
            )

            if os.name == "nt":
                home_drive = worker_home.drive
                home_path = (
                    str(worker_home)[len(home_drive):]
                    if home_drive
                    else str(worker_home)
                )
                environment["HOMEDRIVE"] = home_drive
                environment["HOMEPATH"] = home_path

            if diagnostic_only and fault_injection:
                environment["TRAINER_DIAGNOSTIC_FAULT"] = fault_injection
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            stdout_handle = stdout_path.open("wb")
            stderr_handle = stderr_path.open("wb")
            process = subprocess.Popen(
                argv,
                cwd=Path(__file__).resolve().parents[2],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                shell=False,
                creationflags=flags,
            )
        except Exception as exc:
            try:
                stdout_handle.close()  # type: ignore[possibly-undefined]
                stderr_handle.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            self.registry.release_training_lease(
                run_id=str(run["run_id"]),
                attempt_id=attempt_id,
                release_state="launch_failed",
            )
            try:
                state_path = contained_path(attempt_dir, "resource_transition.json")
                state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
                self.resource_release(state)
            except Exception:
                pass
            self._cleanup_worker_tmp(str(run["run_id"]), attempt_id)
            code = exc.code if isinstance(exc, LocalExecutionError) else "PROCESS_LAUNCH_FAILED"
            message = (
                exc.safe_message
                if isinstance(exc, LocalExecutionError)
                else "The isolated training worker could not be launched."
            )
            self.registry.update_attempt(
                attempt_id,
                status=FAILED,
                completed_at=utc_now(),
                failure_code=code,
                safe_failure_message=message,
            )
            return self.registry.transition(
                str(run["run_id"]),
                FAILED,
                current_stage="launching_training_worker",
                error_code=code,
                error_message=message,
            )
        start_identity = process_start_identity(process.pid)
        launch_identity = launcher_identity(process.pid, self.python_executable)
        self.registry.update_attempt(
            attempt_id,
            status=STARTING,
            process_id=process.pid,
            process_start_time=start_identity,
            heartbeat_at=utc_now(),
            launcher_pid=process.pid,
            launcher_start_identity=launch_identity.get("start_identity"),
            launcher_executable_identity=launch_identity.get("executable_identity"),
        )
        if not diagnostic_only:
            self.registry.bind_training_lease_process(
                run_id=str(run["run_id"]),
                attempt_id=attempt_id,
                process_id=process.pid,
                process_start_time=start_identity,
            )
        self._processes[attempt_id] = process
        monitor = threading.Thread(
            target=self._monitor,
            args=(str(run["run_id"]), attempt_id, process, stdout_handle, stderr_handle),
            daemon=True,
            name=f"trainer-real-monitor-{attempt_id[-8:]}",
        )
        self._monitors[attempt_id] = monitor
        monitor.start()
        return self.registry.get_run(str(run["run_id"]))

    @staticmethod
    def _read_bounded_json(path: Path, limit: int = 64 * 1024) -> dict[str, Any] | None:
        try:
            if not path.is_file() or path.stat().st_size > limit:
                return None
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def _authenticate_worker(
        self,
        run_id: str,
        attempt_id: str,
        attempt: Mapping[str, Any],
        handshake: Mapping[str, Any],
    ) -> bool:
        launcher_pid = int(attempt.get("launcher_pid") or attempt.get("process_id") or 0)
        launcher_start = attempt.get("launcher_start_identity") or attempt.get("process_start_time")
        ok, _reason = verify_handshake(
            handshake,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_bundle_digest=str(attempt.get("execution_bundle_digest") or ""),
            worker_token=str(attempt.get("worker_token") or ""),
            launcher_pid=launcher_pid,
            launcher_start_identity=str(launcher_start) if launcher_start else None,
        )
        if not ok:
            # A fast-failing child can publish its terminal ERROR event after
            # exiting but before the monitor's first read.  In that narrow
            # case, authenticate the terminal record from the persisted direct
            # parent/start/executable identities; this never authorizes a live
            # worker or bypasses PID-reuse checks during reconciliation.
            try:
                worker_pid = int(handshake.get("worker_pid") or 0)
                terminal_parent = int(handshake.get("worker_parent_pid") or 0)
                launcher_matches = (
                    launcher_pid > 0
                    and terminal_parent == launcher_pid
                    and launcher_start
                    and process_start_identity(launcher_pid) == launcher_start
                    and handshake.get("worker_start_identity")
                    and handshake.get("worker_executable_identity")
                    and not process_exists(worker_pid)
                )
                if launcher_matches:
                    ok = True
            except (TypeError, ValueError):
                pass
        if not ok:
            return False
        self.registry.update_attempt(
            attempt_id,
            worker_pid=int(handshake["worker_pid"]),
            worker_parent_pid=int(handshake["worker_parent_pid"]),
            worker_start_identity=handshake.get("worker_start_identity"),
            worker_executable_identity=handshake.get("worker_executable_identity"),
            worker_authenticated=1,
            handshake_schema_version=int(handshake.get("schema_version") or 0),
            handshake_at=str(handshake.get("started_at") or utc_now()),
        )
        run = self.registry.get_run(run_id)
        if run.get("status") == STARTING:
            self.registry.transition(
                run_id,
                RUNNING,
                current_stage="loading_base_model",
                message="Authenticated real local training worker started.",
            )
        return True

    def _ingest(self, run_id: str, attempt_id: str) -> None:
        attempt_dir = self._attempt_dir(run_id, attempt_id)
        run = self.registry.get_run(run_id)
        attempt = self.registry.get_attempt(attempt_id)
        is_real = run.get("execution_mode") == REAL_EXECUTION_MODE
        handshake: dict[str, Any] | None = None
        if is_real:
            handshake = self._read_bounded_json(contained_path(attempt_dir, "worker_handshake.json"))
            if handshake and not attempt.get("worker_authenticated"):
                try:
                    self._authenticate_worker(run_id, attempt_id, attempt, handshake)
                    attempt = self.registry.get_attempt(attempt_id)
                except Exception:
                    pass
        events_path = contained_path(attempt_dir, "events.jsonl")
        if events_path.is_file():
            with events_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if len(line) > 16 * 1024:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    authenticated_event = (
                        not is_real
                        or (
                            attempt.get("worker_authenticated")
                            and handshake is not None
                            and secrets.compare_digest(
                                str(event.get("worker_token") or ""),
                                str(attempt.get("worker_token") or ""),
                            )
                            and event.get("execution_bundle_digest") == attempt.get("execution_bundle_digest")
                            and int(event.get("worker_pid") or 0) == int(attempt.get("worker_pid") or 0)
                            and event.get("worker_start_identity") == attempt.get("worker_start_identity")
                            and event.get("worker_executable_identity") == attempt.get("worker_executable_identity")
                        )
                    )
                    if (
                        event.get("schema_version") == EVENT_SCHEMA_VERSION
                        and event.get("run_id") == run_id
                        and event.get("attempt_id") == attempt_id
                        and authenticated_event
                    ):
                        self.registry.append_event(event)
        heartbeat_path = contained_path(attempt_dir, "heartbeat.json")
        if heartbeat_path.is_file():
            try:
                heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
                attempt = self.registry.get_attempt(attempt_id)
                heartbeat_ok = (
                    verify_heartbeat(
                        heartbeat,
                        handshake=handshake or {},
                        run_id=run_id,
                        attempt_id=attempt_id,
                        worker_token=str(attempt.get("worker_token") or ""),
                    )[0]
                    if is_real and attempt.get("worker_authenticated") and handshake
                    else (
                        not is_real
                        and heartbeat.get("schema_version") == HEARTBEAT_SCHEMA_VERSION
                        and heartbeat.get("run_id") == run_id
                        and heartbeat.get("attempt_id") == attempt_id
                        and secrets.compare_digest(
                            str(heartbeat.get("worker_token") or ""),
                            str(attempt.get("worker_token") or ""),
                        )
                        and int(heartbeat.get("process_id") or 0) == int(attempt.get("process_id") or 0)
                    )
                )
                if (
                    heartbeat_ok
                ):
                    self.registry.update_attempt(attempt_id, heartbeat_at=heartbeat["timestamp"])
            except Exception:
                pass

    @staticmethod
    def _close_monitor_handle(handle: Any) -> None:
        try:
            handle.close()
        except Exception:
            pass

    @staticmethod
    def _terminate_owned_launcher(process: Any) -> None:
        """Terminate and reap the launcher process owned by this monitor."""
        try:
            if process.poll() is not None:
                return
        except Exception:
            return
        try:
            process.terminate()
        except Exception:
            return
        try:
            process.wait(timeout=1)
            return
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
        try:
            process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=1)
            return
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
        # A Windows launcher can retain inherited log handles after a direct
        # kill.  The Popen handle and PID are owned by this service, so the
        # final bounded taskkill is still identity-bound to that launcher.
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    check=False,
                    capture_output=True,
                    shell=False,
                    timeout=5,
                )
            except Exception:
                pass
            try:
                process.wait(timeout=1)
            except Exception:
                pass

    def _record_monitor_failure(
        self,
        run_id: str,
        attempt_id: str,
        error: BaseException,
    ) -> None:
        """Retain a safe terminal record when supervision itself fails."""
        attempt_dir = self._attempt_dir(run_id, attempt_id)
        failure_path = contained_path(attempt_dir, "worker_failure.json")
        if self._read_bounded_json(failure_path):
            return
        _write_json_atomic(
            failure_path,
            {
                "code": "SUPERVISOR_MONITOR_FAILED",
                "stage": "supervisor_monitor",
                "message": "The local training supervisor encountered an internal monitoring failure.",
                "exception_type": type(error).__name__,
                "retryable": True,
            },
        )

    def _fail_after_monitor_exception(
        self,
        run_id: str,
        attempt_id: str,
        error: BaseException,
    ) -> None:
        """Fail an active attempt without leaving its lease acquired."""
        try:
            run = self.registry.get_run(run_id)
            if run.get("status") in TERMINAL_RUN_STATES:
                return
            worker_failure = self._read_bounded_json(
                contained_path(self._attempt_dir(run_id, attempt_id), "worker_failure.json")
            ) or {}
            code = str(worker_failure.get("code") or "SUPERVISOR_MONITOR_FAILED")
            stage = str(worker_failure.get("stage") or "supervisor_monitor")
            message = str(
                worker_failure.get("message")
                or "The local training supervisor encountered an internal monitoring failure."
            )
            self.registry.update_attempt(
                attempt_id,
                status=FAILED,
                exit_code=2,
                completed_at=utc_now(),
                failure_code=code,
                failure_stage=stage,
                safe_failure_message=message,
                diagnostic_id=worker_failure.get("diagnostic_id"),
            )
            if (
                run.get("execution_mode") == REAL_EXECUTION_MODE
                and not self._is_diagnostic_attempt(run_id, attempt_id)
            ):
                self._release_real_resources(run_id, attempt_id, "supervisor_failed")
            self.registry.transition(
                run_id,
                FAILED,
                current_stage=stage,
                error_code=code,
                error_message=message,
            )
        except Exception:
            # The monitor has already closed/reaped its owned resources.  A
            # later reconciliation pass can surface any registry failure.
            pass

    def _monitor(
        self,
        run_id: str,
        attempt_id: str,
        process: subprocess.Popen[Any],
        stdout_handle: Any,
        stderr_handle: Any,
    ) -> None:
        monitor_error: BaseException | None = None
        try:
            self._monitor_loop(run_id, attempt_id, process)
        except BaseException as error:
            monitor_error = error
        finally:
            self._close_monitor_handle(stdout_handle)
            self._close_monitor_handle(stderr_handle)
            self._terminate_owned_launcher(process)
            self._cleanup_worker_tmp(run_id, attempt_id)
            self._processes.pop(attempt_id, None)
            self._monitors.pop(attempt_id, None)

        if monitor_error is not None:
            try:
                self._record_monitor_failure(run_id, attempt_id, monitor_error)
            except Exception:
                pass

        try:
            # A worker writes its terminal event before atomically publishing
            # worker_exit.json, but the launcher can disappear in the same
            # tick. Re-ingest for a bounded grace window after all monitor
            # handles have been closed and the launcher has been reaped.
            evidence_deadline = time.monotonic() + WORKER_TERMINAL_GRACE_SECONDS
            while True:
                self._ingest(run_id, attempt_id)
                attempt = self.registry.get_attempt(attempt_id)
                attempt_dir = self._attempt_dir(run_id, attempt_id)
                worker_exit = self._authenticated_worker_exit(run_id, attempt_id, attempt)
                worker_failure = self._read_bounded_json(
                    contained_path(attempt_dir, "worker_failure.json")
                )
                if worker_exit and (worker_failure or self.registry.events(run_id, 0, 10000)):
                    break
                if time.monotonic() >= evidence_deadline:
                    break
                time.sleep(0.05)

            run = self.registry.get_run(run_id)
            real_training = run.get("execution_mode") == REAL_EXECUTION_MODE
            diagnostic_only = self._is_diagnostic_attempt(run_id, attempt_id)
            exit_code = int(process.returncode or 0)
            attempt_dir = self._attempt_dir(run_id, attempt_id)
            attempt = self.registry.get_attempt(attempt_id)
            worker_exit = self._authenticated_worker_exit(run_id, attempt_id, attempt)
            if worker_exit is None:
                worker_exit = self._read_bounded_json(
                    contained_path(attempt_dir, "worker_exit.json")
                )
            if worker_exit and isinstance(worker_exit.get("exit_code"), int):
                exit_code = int(worker_exit["exit_code"])
            if self._read_bounded_json(contained_path(attempt_dir, "worker_failure.json")):
                exit_code = 2
            elif (
                real_training
                and not diagnostic_only
                and not contained_path(attempt_dir, Path("artifacts") / "training_report.json").is_file()
            ):
                # A launcher may exit successfully while its worker fails; do
                # not let that process status masquerade as completed training.
                exit_code = max(exit_code, 2)
            self._finalize_exit(run_id, attempt_id, exit_code)
        except BaseException as error:
            try:
                self._record_monitor_failure(run_id, attempt_id, error)
            except Exception:
                pass
            self._fail_after_monitor_exception(run_id, attempt_id, error)

    def _monitor_loop(
        self,
        run_id: str,
        attempt_id: str,
        process: subprocess.Popen[Any],
    ) -> None:
        real_training = self.registry.get_run(run_id).get("execution_mode") == REAL_EXECUTION_MODE
        terminal_grace_deadline: float | None = None
        while True:
            self._ingest(run_id, attempt_id)
            if real_training:
                attempt = self.registry.get_attempt(attempt_id)
                if attempt.get("worker_authenticated"):
                    # The authenticated child is authoritative for real
                    # training. It may finish before the Windows launcher
                    # exits, so do not gate this check on launcher.poll().
                    if self._authenticated_worker_exit(run_id, attempt_id, attempt):
                        if process.poll() is None:
                            self._terminate_owned_launcher(process)
                        break
            if process.poll() is not None:
                if not real_training:
                    break
                attempt = self.registry.get_attempt(attempt_id)
                if not attempt.get("worker_authenticated"):
                    if terminal_grace_deadline is None:
                        terminal_grace_deadline = time.monotonic() + WORKER_TERMINAL_GRACE_SECONDS
                    if time.monotonic() < terminal_grace_deadline:
                        time.sleep(0.05)
                        continue
                worker_liveness = (
                    inspect_process_liveness(
                        int(attempt.get("worker_pid") or 0),
                        attempt.get("worker_start_identity"),
                    )
                    if attempt.get("worker_authenticated")
                    else EXITED
                )
                inspection_liveness = worker_liveness
                if inspection_liveness == INSPECTION_TEMPORARILY_UNAVAILABLE:
                    if terminal_grace_deadline is None:
                        terminal_grace_deadline = time.monotonic() + WORKER_TERMINAL_GRACE_SECONDS
                    if time.monotonic() < terminal_grace_deadline:
                        time.sleep(0.05)
                        continue
                terminal_worker_exit = self._authenticated_worker_exit(
                    run_id, attempt_id, self.registry.get_attempt(attempt_id)
                )
                inspection_exhausted = (
                    inspection_liveness == INSPECTION_TEMPORARILY_UNAVAILABLE
                    and terminal_grace_deadline is not None
                    and time.monotonic() >= terminal_grace_deadline
                )
                if (
                    inspection_liveness in {INSPECTION_FAILED, IDENTITY_MISMATCH}
                    or inspection_exhausted
                ) and not terminal_worker_exit:
                    _write_json_atomic(
                        contained_path(self._attempt_dir(run_id, attempt_id), "worker_failure.json"),
                        {
                            "code": (
                                "WORKER_IDENTITY_MISMATCH"
                                if inspection_liveness == IDENTITY_MISMATCH
                                else "PROCESS_INSPECTION_FAILED"
                            ),
                            "stage": "worker_liveness",
                            "message": (
                                "The authenticated worker process identity changed during supervision."
                                if inspection_liveness == IDENTITY_MISMATCH
                                else "The supervisor could not inspect the authenticated worker process."
                            ),
                            "retryable": inspection_liveness == INSPECTION_FAILED,
                        },
                    )
                worker_alive = inspection_liveness == ALIVE_AUTHENTICATED
                if not worker_alive:
                    worker_exit = self._authenticated_worker_exit(
                        run_id, attempt_id, self.registry.get_attempt(attempt_id)
                    )
                    if worker_exit:
                        # The child is terminal even if a Windows launcher
                        # remains alive briefly; close the owned launcher too.
                        if process.poll() is None:
                            self._terminate_owned_launcher(process)
                        break
                if not worker_alive:
                    break
            time.sleep(0.1)

    def _finalize_exit(self, run_id: str, attempt_id: str, exit_code: int) -> dict[str, Any]:
        run = self.registry.get_run(run_id)
        real_training = run.get("execution_mode") == REAL_EXECUTION_MODE
        diagnostic_only = self._is_diagnostic_attempt(run_id, attempt_id)
        if run["status"] == CANCELLING:
            self.registry.update_attempt(
                attempt_id, status=CANCELLED, exit_code=exit_code, completed_at=utc_now()
            )
            if real_training and not diagnostic_only:
                self._release_real_resources(run_id, attempt_id, "cancelled")
            result = self.registry.transition(
                run_id, CANCELLED, current_stage="cancelled",
                message=(
                    "Training cancelled. No model was registered."
                    if real_training and not diagnostic_only
                    else "Execution dry run was cancelled. Logs and attempt history were preserved."
                ),
            )
            return result
        if exit_code != 0:
            attempt_dir = self._attempt_dir(run_id, attempt_id)
            worker_failure = self._read_bounded_json(contained_path(attempt_dir, "worker_failure.json"))
            fallback_failure_code = (
                "TRAINING_CUDA_OOM"
                if real_training and exit_code == 10
                else "TRAINING_MPS_OOM"
                if real_training and exit_code == 11
                else "WORKER_EXIT_FAILED"
            )
            failure_code = str(
                (worker_failure or {}).get("code")
                or fallback_failure_code
            )
            failure_stage = str((worker_failure or {}).get("stage") or ("worker_failed" if real_training else "worker_failed"))
            failure_message = str(
                (worker_failure or {}).get("message")
                or (
                    "CUDA memory was exhausted. Reduce batch or image size, use YOLO11 Nano, or select CPU."
                    if failure_code == "TRAINING_CUDA_OOM"
                    else "Apple GPU memory was exhausted. Reduce batch or image size, use YOLO11 Nano, or select CPU."
                    if failure_code == "TRAINING_MPS_OOM"
                    else (
                        "The real-training worker exited unsuccessfully."
                        if real_training
                        else "The dry-run worker exited unsuccessfully."
                    )
                )
            )
            if real_training and worker_failure:
                existing_events = self.registry.events(run_id, 0, 10000)
                if not any(event.get("event_type") == "ERROR" for event in existing_events):
                    self.registry.append_event(
                        {
                            "schema_version": EVENT_SCHEMA_VERSION,
                            "sequence_number": max(
                                [0, *(int(event.get("sequence_number") or 0) for event in existing_events)]
                            ) + 1,
                            "event_type": "ERROR",
                            "run_id": run_id,
                            "attempt_id": attempt_id,
                            "timestamp": utc_now(),
                            "stage": failure_stage,
                            "safe_message": failure_message,
                            "payload": {
                                "failure_code": failure_code,
                                "failure_stage": failure_stage,
                                "diagnostic_id": worker_failure.get("diagnostic_id"),
                            },
                        }
                    )
            self.registry.update_attempt(
                attempt_id, status=FAILED, exit_code=exit_code, completed_at=utc_now(),
                failure_code=failure_code,
                safe_failure_message=failure_message,
                failure_stage=failure_stage,
                diagnostic_id=(worker_failure or {}).get("diagnostic_id"),
            )
            if real_training and not diagnostic_only:
                # Release compute resources before publishing the terminal run
                # state so clients cannot observe FAILED with an active lease.
                self._release_real_resources(run_id, attempt_id, "failed")
            result = self.registry.transition(
                run_id, FAILED, current_stage=failure_stage,
                error_code=failure_code,
                error_message=failure_message,
            )
            return result
        try:
            self.registry.transition(
                run_id, COLLECTING_ARTIFACTS, current_stage="collecting_artifacts",
                message=(
                    "Collecting allowlisted checkpoints and metrics."
                    if real_training
                    else "Collecting allowlisted dry-run artifacts."
                ),
            )
            self.registry.transition(
                run_id, VERIFYING, current_stage="verifying_artifacts",
                message=(
                    "Verifying training report, metrics, checkpoints, and snapshot immutability."
                    if real_training
                    else "Verifying dry-run artifacts."
                ),
            )
            result = self.verify_artifacts(run_id, attempt_id)
            self.registry.update_attempt(
                attempt_id, status=COMPLETED, exit_code=0, completed_at=utc_now(),
                artifact_manifest_digest=result["artifact_manifest_digest"],
            )
            if real_training and not diagnostic_only:
                self._release_real_resources(run_id, attempt_id, "completed")
            completed = self.registry.transition(
                run_id, COMPLETED, current_stage="completed",
                message=(
                    "Real worker import and model construction diagnostic completed. No training was performed."
                    if diagnostic_only
                    else "Training completed with verified checkpoints and metrics. No model was registered or activated."
                    if real_training
                    else "Execution infrastructure validated. No model training was performed."
                ),
            )
            return completed
        except LocalExecutionError as exc:
            self.registry.update_attempt(
                attempt_id, status=FAILED, exit_code=exit_code, completed_at=utc_now(),
                failure_code=exc.code, safe_failure_message=exc.safe_message,
            )
            failed = self.registry.transition(
                run_id, FAILED, current_stage="artifact_verification_failed",
                error_code=exc.code, error_message=exc.safe_message,
            )
            if real_training and not diagnostic_only:
                self._release_real_resources(run_id, attempt_id, "verification_failed")
            return failed

    def _release_real_resources(
        self, run_id: str, attempt_id: str, release_state: str
    ) -> None:
        self.registry.release_training_lease(
            run_id=run_id,
            attempt_id=attempt_id,
            release_state=release_state,
        )
        state_path = contained_path(
            self._attempt_dir(run_id, attempt_id), "resource_transition.json"
        )
        try:
            state = (
                json.loads(state_path.read_text(encoding="utf-8"))
                if state_path.is_file()
                else {}
            )
            self.resource_release(state)
        except Exception:
            pass

    def verify_artifacts(self, run_id: str, attempt_id: str) -> dict[str, Any]:
        run = self.registry.get_run(run_id)
        if run.get("execution_mode") == REAL_EXECUTION_MODE:
            if self._is_diagnostic_attempt(run_id, attempt_id):
                return self._verify_diagnostic_artifacts(run_id, attempt_id)
            return self._verify_training_artifacts(run_id, attempt_id)
        attempt_dir = self._attempt_dir(run_id, attempt_id)
        artifact_root = contained_path(attempt_dir, "artifacts", must_exist=True)
        actual = {
            path.relative_to(artifact_root).as_posix()
            for path in artifact_root.rglob("*")
            if path.is_file()
        }
        if actual != {"dry_run_report.json", "artifact_manifest.json"}:
            raise LocalExecutionError("ARTIFACT_SET_INVALID", "Dry-run artifact set is invalid.")
        for path in artifact_root.rglob("*"):
            if path.is_symlink():
                raise LocalExecutionError("LINKED_ARTIFACT_REJECTED", "Linked artifacts are rejected.")
        manifest_path = contained_path(artifact_root, "artifact_manifest.json", must_exist=True)
        report_path = contained_path(artifact_root, "dry_run_report.json", must_exist=True)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LocalExecutionError("ARTIFACT_MALFORMED", "Dry-run artifacts are malformed.") from exc
        attempt = self.registry.get_attempt(attempt_id)
        if (
            manifest.get("schema_version") != ARTIFACT_MANIFEST_SCHEMA_VERSION
            or manifest.get("run_id") != run_id
            or manifest.get("attempt_id") != attempt_id
            or report.get("schema_version") != DRY_RUN_REPORT_SCHEMA_VERSION
            or report.get("run_id") != run_id
            or report.get("attempt_id") != attempt_id
            or report.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or report.get("result") != "SUCCESS"
            or any(
                bool(report.get(key))
                for key in (
                    "model_training_performed", "model_loaded",
                    "checkpoint_deserialized", "gpu_training_performed",
                )
            )
        ):
            raise LocalExecutionError(
                "DRY_RUN_REPORT_INVALID", "The dry-run success report is invalid."
            )
        entries = manifest.get("artifacts")
        if not isinstance(entries, list) or len(entries) != 1:
            raise LocalExecutionError("ARTIFACT_MANIFEST_INVALID", "Artifact manifest is invalid.")
        entry = entries[0]
        if entry.get("relative_path") != "dry_run_report.json":
            raise LocalExecutionError("ARTIFACT_PATH_REJECTED", "Artifact path is not allowlisted.")
        if (
            int(entry.get("byte_size", -1)) != report_path.stat().st_size
            or entry.get("sha256") != sha256_file(report_path)
        ):
            raise LocalExecutionError("ARTIFACT_DIGEST_MISMATCH", "Dry-run report integrity failed.")
        return {
            "verified": True,
            "artifact_manifest_digest": sha256_file(manifest_path),
            "report": report,
        }

    def _verify_diagnostic_artifacts(self, run_id: str, attempt_id: str) -> dict[str, Any]:
        artifact_root = contained_path(
            self._attempt_dir(run_id, attempt_id), "artifacts", must_exist=True
        )
        actual = {
            path.relative_to(artifact_root).as_posix()
            for path in artifact_root.rglob("*")
            if path.is_file()
        }
        if actual != {"diagnostic_report.json", "artifact_manifest.json"}:
            raise LocalExecutionError("DIAGNOSTIC_ARTIFACT_SET_INVALID", "Diagnostic artifact set is invalid.")
        for path in artifact_root.rglob("*"):
            if path.is_symlink():
                raise LocalExecutionError("LINKED_ARTIFACT_REJECTED", "Linked diagnostic artifacts are rejected.")
        manifest_path = contained_path(artifact_root, "artifact_manifest.json", must_exist=True)
        report_path = contained_path(artifact_root, "diagnostic_report.json", must_exist=True)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LocalExecutionError("DIAGNOSTIC_ARTIFACT_MALFORMED", "Diagnostic artifacts are malformed.") from exc
        attempt = self.registry.get_attempt(attempt_id)
        run = self.registry.get_run(run_id)
        run_manifest = self._run_manifest(run_id)
        stages = report.get("stages") if isinstance(report.get("stages"), Mapping) else {}
        if (
            manifest.get("schema_version") != 1
            or manifest.get("run_id") != run_id
            or manifest.get("attempt_id") != attempt_id
            or manifest.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or manifest.get("diagnostic_only") is not True
            or report.get("schema_version") != 1
            or report.get("run_id") != run_id
            or report.get("attempt_id") != attempt_id
            or report.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or report.get("snapshot_id") != run.get("snapshot_id")
            or report.get("snapshot_content_digest") != run.get("snapshot_content_digest")
            or run_manifest.get("diagnostic_only") is not True
            or report.get("training_invoked") is not False
            or report.get("prediction_invoked") is not False
            or report.get("validation_invoked") is not False
            or report.get("export_invoked") is not False
            or report.get("cuda_initialized") is not False
            or not stages
            or any(value != "passed" for value in stages.values())
        ):
            raise LocalExecutionError("DIAGNOSTIC_REPORT_INVALID", "The worker diagnostic report is invalid.")
        entries = manifest.get("artifacts")
        if not isinstance(entries, list) or len(entries) != 1:
            raise LocalExecutionError("DIAGNOSTIC_MANIFEST_INVALID", "The diagnostic artifact manifest is invalid.")
        entry = entries[0]
        if entry.get("relative_path") != "diagnostic_report.json":
            raise LocalExecutionError("ARTIFACT_PATH_REJECTED", "Diagnostic artifact path is not allowlisted.")
        if (
            int(entry.get("byte_size", -1)) != report_path.stat().st_size
            or entry.get("sha256") != sha256_file(report_path)
        ):
            raise LocalExecutionError("ARTIFACT_DIGEST_MISMATCH", "Diagnostic report integrity failed.")
        snapshot_record, _snapshot_dir, verification = self._snapshot(str(run["snapshot_id"]))
        if (
            verification.get("content_digest") != run["snapshot_content_digest"]
            or snapshot_record.get("content_digest") != run["snapshot_content_digest"]
        ):
            raise LocalExecutionError("SNAPSHOT_MUTATED", "Snapshot integrity changed during diagnostic.")
        return {
            "verified": True,
            "artifact_manifest_digest": sha256_file(manifest_path),
            "report": report,
        }

    def _verify_training_artifacts(self, run_id: str, attempt_id: str) -> dict[str, Any]:
        artifact_root = contained_path(
            self._attempt_dir(run_id, attempt_id), "artifacts", must_exist=True
        )
        for path in artifact_root.rglob("*"):
            if path.is_symlink():
                raise LocalExecutionError("LINKED_ARTIFACT_REJECTED", "Linked artifacts are rejected.")
            if path.is_file() and path.suffix.casefold() in {
                ".exe", ".dll", ".bat", ".cmd", ".ps1", ".py", ".sh",
            }:
                raise LocalExecutionError("EXECUTABLE_ARTIFACT_REJECTED", "Executable artifacts are rejected.")
        manifest_path = contained_path(artifact_root, "artifact_manifest.json", must_exist=True)
        report_path = contained_path(artifact_root, "training_report.json", must_exist=True)
        metrics_path = contained_path(artifact_root, "final_metrics.json", must_exist=True)
        last_path = contained_path(artifact_root, "checkpoints/last.pt", must_exist=True)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LocalExecutionError("ARTIFACT_MALFORMED", "Training artifacts are malformed.") from exc
        attempt = self.registry.get_attempt(attempt_id)
        run = self.registry.get_run(run_id)
        run_manifest = json.loads(
            contained_path(self._run_dir(run_id), "run_manifest.json", must_exist=True)
            .read_text(encoding="utf-8")
        )
        required_metrics = {"precision", "recall", "map50", "map50_95"}
        final_metrics = metrics.get("final") if isinstance(metrics.get("final"), Mapping) else {}
        if (
            manifest.get("schema_version") != 1
            or manifest.get("run_id") != run_id
            or manifest.get("attempt_id") != attempt_id
            or manifest.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or report.get("schema_version") != 1
            or report.get("run_id") != run_id
            or report.get("attempt_id") != attempt_id
            or report.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or report.get("snapshot_content_digest") != run["snapshot_content_digest"]
            or report.get("snapshot_digest_before") != run["snapshot_content_digest"]
            or report.get("snapshot_digest_after") != run["snapshot_content_digest"]
            or report.get("parameter_digest") != run_manifest.get("parameter_digest")
            or not report.get("snapshot_unchanged")
            or report.get("status") != "SUCCESS"
            or report.get("model_training_performed") is not True
            or report.get("checkpoint_collected") is not True
            or report.get("metrics_collected") is not True
            or report.get("model_registered") is not False
            or report.get("model_activated") is not False
            or not required_metrics.issubset(final_metrics)
            or last_path.stat().st_size <= 0
        ):
            raise LocalExecutionError("TRAINING_REPORT_INVALID", "The training completion report is invalid.")
        entries = manifest.get("artifacts")
        if not isinstance(entries, list) or manifest.get("unexpected_artifacts") not in (None, []):
            raise LocalExecutionError("ARTIFACT_MANIFEST_INVALID", "The training artifact manifest is invalid.")
        declared: set[str] = set()
        allowed_exact = {
            "training_report.json",
            "final_metrics.json",
            "checkpoints/best.pt",
            "checkpoints/last.pt",
            "results.csv",
            "args.yaml",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
        }
        for entry in entries:
            relative = str(entry.get("relative_path") or "")
            if relative not in allowed_exact or relative in declared:
                raise LocalExecutionError("ARTIFACT_PATH_REJECTED", "A training artifact path is not allowlisted.")
            path = contained_path(artifact_root, relative, must_exist=True)
            if (
                int(entry.get("byte_size", -1)) != path.stat().st_size
                or entry.get("sha256") != sha256_file(path)
            ):
                raise LocalExecutionError("ARTIFACT_DIGEST_MISMATCH", "Training artifact integrity failed.")
            declared.add(relative)
        actual = {
            path.relative_to(artifact_root).as_posix()
            for path in artifact_root.rglob("*")
            if path.is_file() and path != manifest_path
        }
        if actual != declared or not {
            "training_report.json", "final_metrics.json", "checkpoints/last.pt"
        }.issubset(declared):
            raise LocalExecutionError("ARTIFACT_SET_INVALID", "The training artifact set is invalid.")
        snapshot_record, _snapshot_dir, verification = self._snapshot(str(run["snapshot_id"]))
        if (
            verification["content_digest"] != run["snapshot_content_digest"]
            or snapshot_record.get("content_digest") != run["snapshot_content_digest"]
        ):
            raise LocalExecutionError("SNAPSHOT_MUTATED", "Snapshot integrity changed during training.")
        return {
            "verified": True,
            "artifact_manifest_digest": sha256_file(manifest_path),
            "report": report,
        }

    def cancel(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.registry.get_run(run_id)
            if run["status"] in {CANCELLED, FAILED, COMPLETED, INTERRUPTED, ORPHANED}:
                return run
            if run["status"] not in ACTIVE_RUN_STATES:
                raise LocalExecutionError("RUN_NOT_CANCELLABLE", "This run cannot be cancelled.")
            self.registry.transition(
                run_id, CANCELLING, current_stage="cancelling",
                message="Cancellation requested; waiting for the worker process tree.",
            )
            attempt_id = str(run.get("current_attempt_id") or "")
            if not attempt_id:
                return self.registry.transition(run_id, CANCELLED, current_stage="cancelled")
            attempt_dir = self._attempt_dir(run_id, attempt_id)
            _write_json_atomic(contained_path(attempt_dir, "cancel.request"), {
                "run_id": run_id, "attempt_id": attempt_id, "requested_at": utc_now()
            })
            process = self._processes.get(attempt_id)
            grace_seconds = 5.0 if run.get("execution_mode") == REAL_EXECUTION_MODE else 1.5
            deadline = time.monotonic() + grace_seconds
            while process and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if process and process.poll() is None:
                attempt = self.registry.get_attempt(attempt_id)
                if process_exists(process.pid, attempt.get("process_start_time")):
                    process.terminate()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                check=False, capture_output=True, shell=False, timeout=5,
                            )
                        else:
                            try:
                                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                            except OSError:
                                process.kill()
            elif process is None:
                attempt = self.registry.get_attempt(attempt_id)
                pid = int(attempt.get("process_id") or 0)
                if process_exists(pid, attempt.get("process_start_time")):
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            check=False, capture_output=True, shell=False, timeout=5,
                        )
                    else:
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGTERM)
                        except OSError:
                            os.kill(pid, signal.SIGTERM)
            if run.get("execution_mode") == REAL_EXECUTION_MODE:
                # If a Windows launcher exited before cancellation reached the
                # supervisor, terminate only the previously authenticated child
                # identity; never fall back to PID-only ownership.
                attempt = self.registry.get_attempt(attempt_id)
                worker_pid = int(attempt.get("worker_pid") or 0)
                if (
                    attempt.get("worker_authenticated")
                    and worker_pid > 0
                    and process_exists(worker_pid, attempt.get("worker_start_identity"))
                    and (not process or process.poll() is not None or worker_pid != int(process.pid))
                ):
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(worker_pid), "/T", "/F"],
                            check=False, capture_output=True, shell=False, timeout=5,
                        )
                    else:
                        try:
                            os.killpg(os.getpgid(worker_pid), signal.SIGTERM)
                        except OSError:
                            os.kill(worker_pid, signal.SIGTERM)
            return self.registry.get_run(run_id)

    def _authenticated_worker_exit(
        self,
        run_id: str,
        attempt_id: str,
        attempt: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Return worker_exit.json only after binding it to the accepted worker."""
        if not attempt.get("worker_authenticated"):
            return None
        record = self._read_bounded_json(
            contained_path(self._attempt_dir(run_id, attempt_id), "worker_exit.json")
        )
        if not record:
            return None
        if (
            record.get("schema_version") != 1
            or record.get("run_id") != run_id
            or record.get("attempt_id") != attempt_id
            or record.get("execution_bundle_digest") != attempt.get("execution_bundle_digest")
            or not secrets.compare_digest(
                str(record.get("worker_token") or ""),
                str(attempt.get("worker_token") or ""),
            )
            or int(record.get("worker_pid") or 0) != int(attempt.get("worker_pid") or 0)
            or record.get("worker_start_identity") != attempt.get("worker_start_identity")
            or record.get("worker_executable_identity") != attempt.get("worker_executable_identity")
        ):
            return None
        return record

    def _reconcile_terminal_worker_evidence(
        self,
        run_id: str,
        attempt_id: str,
        run: Mapping[str, Any],
        attempt: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Apply authenticated terminal evidence before missing-process logic."""
        if run.get("execution_mode") != REAL_EXECUTION_MODE or not attempt.get("worker_authenticated"):
            return None
        attempt_dir = self._attempt_dir(run_id, attempt_id)
        worker_failure = self._read_bounded_json(contained_path(attempt_dir, "worker_failure.json"))
        events = self.registry.events(run_id, 0, 10000)
        terminal_error = next(
            (event for event in reversed(events) if event.get("event_type") == "ERROR"),
            None,
        )
        worker_exit = self._authenticated_worker_exit(run_id, attempt_id, attempt)
        if worker_failure or terminal_error:
            payload = (terminal_error or {}).get("payload") if terminal_error else {}
            payload = payload if isinstance(payload, Mapping) else {}
            code = str(
                (worker_failure or {}).get("code")
                or payload.get("failure_code")
                or "TRAINING_WORKER_FAILED"
            )
            stage = str(
                (worker_failure or {}).get("stage")
                or payload.get("failure_stage")
                or (terminal_error or {}).get("stage")
                or "worker_failed"
            )
            message = str(
                (worker_failure or {}).get("message")
                or (terminal_error or {}).get("safe_message")
                or "The real-training worker failed safely."
            )
            diagnostic_id = (worker_failure or {}).get("diagnostic_id") or payload.get("diagnostic_id")
            self.registry.update_attempt(
                attempt_id,
                status=FAILED,
                exit_code=int((worker_exit or {}).get("exit_code") or 2),
                completed_at=utc_now(),
                failure_code=code,
                failure_stage=stage,
                safe_failure_message=message,
                diagnostic_id=diagnostic_id,
            )
            if not self._is_diagnostic_attempt(run_id, attempt_id):
                self._release_real_resources(run_id, attempt_id, "failed_after_restart")
            return self.registry.transition(
                run_id,
                FAILED,
                current_stage=stage,
                error_code=code,
                error_message=message,
            )
        if worker_exit and int(worker_exit.get("exit_code") or 0) != 0:
            if str(worker_exit.get("exit_category") or "").casefold() == "cancelled":
                self.registry.update_attempt(
                    attempt_id,
                    status=CANCELLED,
                    exit_code=int(worker_exit.get("exit_code") or 3),
                    completed_at=utc_now(),
                )
                if not self._is_diagnostic_attempt(run_id, attempt_id):
                    self._release_real_resources(run_id, attempt_id, "cancelled_after_restart")
                return self.registry.transition(
                    run_id, CANCELLED, current_stage="cancelled",
                    message="Training cancelled. No model was registered.",
                )
            code = str(worker_exit.get("exit_category") or "WORKER_EXIT_FAILED")
            message = "The authenticated real-training worker exited unsuccessfully."
            self.registry.update_attempt(
                attempt_id,
                status=FAILED,
                exit_code=int(worker_exit.get("exit_code") or 2),
                completed_at=utc_now(),
                failure_code=code,
                failure_stage="worker_exit",
                safe_failure_message=message,
                diagnostic_id=worker_exit.get("diagnostic_id"),
            )
            if not self._is_diagnostic_attempt(run_id, attempt_id):
                self._release_real_resources(run_id, attempt_id, "failed_after_restart")
            return self.registry.transition(
                run_id, FAILED, current_stage="worker_exit",
                error_code=code, error_message=message,
            )
        if worker_exit and int(worker_exit.get("exit_code") or 0) == 0:
            # A clean process exit is not success without a verified report.
            try:
                self.verify_artifacts(run_id, attempt_id)
            except Exception:
                message = "The worker exited cleanly without a verified success report."
                self.registry.update_attempt(
                    attempt_id,
                    status=FAILED,
                    exit_code=0,
                    completed_at=utc_now(),
                    failure_code="WORKER_EXIT_WITHOUT_VERIFIED_SUCCESS",
                    failure_stage="worker_exit",
                    safe_failure_message=message,
                )
                if not self._is_diagnostic_attempt(run_id, attempt_id):
                    self._release_real_resources(run_id, attempt_id, "failed_after_restart")
                return self.registry.transition(
                    run_id, FAILED, current_stage="worker_exit",
                    error_code="WORKER_EXIT_WITHOUT_VERIFIED_SUCCESS",
                    error_message=message,
                )
        return None

    def reconcile(self, run_id: str) -> dict[str, Any]:
        run = self.registry.get_run(run_id)
        if run["status"] not in ACTIVE_RUN_STATES:
            return run
        attempt_id = run.get("current_attempt_id")
        if not attempt_id:
            return self.registry.transition(
                run_id, INTERRUPTED, current_stage="interrupted",
                error_code="ATTEMPT_MISSING", error_message="Active run has no execution attempt.",
            )
        self._ingest(run_id, str(attempt_id))
        run = self.registry.get_run(run_id)
        attempt = self.registry.get_attempt(str(attempt_id))
        if not run.get("started_at") and attempt.get("started_at"):
            run = self.registry.set_run_started_at_if_null(
                run_id,
                str(attempt["started_at"]),
            )
        terminal = self._reconcile_terminal_worker_evidence(
            run_id, str(attempt_id), run, attempt
        )
        if terminal is not None:
            self._cleanup_worker_tmp(run_id, str(attempt_id))
            return terminal
        launcher_pid = int(attempt.get("launcher_pid") or attempt.get("process_id") or 0)
        launcher_alive = process_exists(
            launcher_pid,
            attempt.get("launcher_start_identity") or attempt.get("process_start_time"),
        )
        if run.get("execution_mode") == REAL_EXECUTION_MODE:
            worker_alive = False
            if attempt.get("worker_authenticated"):
                worker_alive, _identity_reason = verify_authenticated_worker_alive(attempt)
            elif launcher_alive and run.get("status") == STARTING:
                # A bounded startup window is supervised by the monitor; do not
                # fabricate a live worker before its handshake is accepted.
                try:
                    age = (
                        datetime.now(timezone.utc)
                        - datetime.fromisoformat(str(attempt.get("started_at")))
                    ).total_seconds()
                except (TypeError, ValueError):
                    age = 0.0
                if age <= WORKER_STARTUP_TIMEOUT_SECONDS:
                    return run
                result = self.registry.transition(
                    run_id,
                    INTERRUPTED,
                    current_stage="worker_handshake_timeout",
                    error_code="WORKER_HANDSHAKE_TIMEOUT",
                    error_message="The training worker did not complete its authenticated startup handshake.",
                )
                self._release_real_resources(run_id, str(attempt_id), "handshake_timeout")
                return result
            if worker_alive:
                lease = self.registry.training_lease()
                if not lease or lease.get("release_state") != "acquired":
                    self.registry.acquire_training_lease(
                        run_id=run_id,
                        attempt_id=str(attempt_id),
                        device=json.loads(
                            contained_path(
                                self._attempt_dir(run_id, str(attempt_id)),
                                "resource_transition.json",
                                must_exist=True,
                            ).read_text(encoding="utf-8")
                        ).get("device", "cpu"),
                    )
                    self.registry.bind_training_lease_process(
                        run_id=run_id,
                        attempt_id=str(attempt_id),
                        process_id=launcher_pid,
                        process_start_time=attempt.get("launcher_start_identity") or attempt.get("process_start_time"),
                    )
                return run
            if launcher_alive and run.get("status") == STARTING:
                return run
        elif launcher_alive:
            heartbeat_path = contained_path(self._attempt_dir(run_id, str(attempt_id)), "heartbeat.json")
            try:
                heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
                if not secrets.compare_digest(
                    str(heartbeat.get("worker_token") or ""), str(attempt.get("worker_token") or "")
                ):
                    return self.registry.transition(
                        run_id, ORPHANED, current_stage="identity_mismatch",
                        error_code="WORKER_IDENTITY_MISMATCH",
                        error_message="The recorded process could not be authenticated as this worker.",
                    )
            except Exception:
                pass
            return run
        try:
            self.verify_artifacts(run_id, str(attempt_id))
            if run["status"] in {RUNNING, COLLECTING_ARTIFACTS, VERIFYING}:
                # Restore the transition chain transactionally.
                if run["status"] == RUNNING:
                    self.registry.transition(run_id, COLLECTING_ARTIFACTS)
                current = self.registry.get_run(run_id)
                if current["status"] == COLLECTING_ARTIFACTS:
                    self.registry.transition(run_id, VERIFYING)
                self.registry.update_attempt(
                    str(attempt_id), status=COMPLETED, exit_code=0, completed_at=utc_now()
                )
                result = self.registry.transition(
                    run_id, COMPLETED, current_stage="completed",
                    message=(
                        "Training completed with verified checkpoints and metrics. No model was registered or activated."
                        if run.get("execution_mode") == REAL_EXECUTION_MODE
                        else "Execution infrastructure validated. No model training was performed."
                    ),
                )
                if run.get("execution_mode") == REAL_EXECUTION_MODE:
                    self._release_real_resources(run_id, str(attempt_id), "completed_after_restart")
                self._cleanup_worker_tmp(run_id, str(attempt_id))
                return result
        except Exception:
            pass
        result = self.registry.transition(
            run_id, INTERRUPTED, current_stage="interrupted",
            error_code="WORKER_MISSING",
            error_message="The worker is no longer running and no valid completion artifacts exist.",
        )
        if run.get("execution_mode") == REAL_EXECUTION_MODE:
            self._release_real_resources(run_id, str(attempt_id), "interrupted")
        self._cleanup_worker_tmp(run_id, str(attempt_id))
        return result

    def reconcile_all(self) -> list[dict[str, Any]]:
        results = []
        for run in self.registry.list_runs(ACTIVE_RUN_STATES):
            try:
                results.append(self.reconcile(str(run["run_id"])))
            except Exception:
                continue
        return results

    def events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        run = self.registry.get_run(run_id)
        if run.get("current_attempt_id"):
            self._ingest(run_id, str(run["current_attempt_id"]))
        return self.registry.events(run_id, after)

    def log_tail(self, run_id: str, stream: str = "stdout", max_bytes: int = 8192) -> str:
        run = self.registry.get_run(run_id)
        attempt_id = run.get("current_attempt_id")
        if not attempt_id or stream not in {"stdout", "stderr"}:
            return ""
        path = contained_path(
            self._attempt_dir(run_id, str(attempt_id)), Path("logs") / f"{stream}.log"
        )
        if not path.is_file():
            return ""
        size = min(path.stat().st_size, min(MAX_LOG_BYTES, max(1, int(max_bytes))))
        with path.open("rb") as handle:
            handle.seek(-size, os.SEEK_END)
            return handle.read(size).decode("utf-8", errors="replace")

    def public_run(self, run: Mapping[str, Any]) -> dict[str, Any]:
        attempts = [
            {
                key: item.get(key)
                for key in (
                    "attempt_id", "status", "created_at", "started_at", "heartbeat_at",
                    "completed_at", "exit_code", "failure_code", "safe_failure_message",
                    "execution_bundle_digest", "artifact_manifest_digest", "failure_stage",
                    "diagnostic_id", "launcher_pid", "worker_pid", "worker_parent_pid",
                    "worker_authenticated", "handshake_at",
                )
            }
            for item in run.get("attempts", [])
        ]
        heartbeat_health = "not_started"
        if attempts:
            current = attempts[-1]
            if current.get("heartbeat_at"):
                try:
                    age = (
                        datetime.now(timezone.utc)
                        - datetime.fromisoformat(str(current["heartbeat_at"]))
                    ).total_seconds()
                    heartbeat_health = "healthy" if age <= HEARTBEAT_OVERDUE_SECONDS else "overdue"
                except ValueError:
                    heartbeat_health = "unknown"
        real_training = run.get("execution_mode") == REAL_EXECUTION_MODE
        current_epoch = None
        total_epochs = None
        latest_metrics: dict[str, Any] = {}
        best_metric = None
        checkpoint_state = "not_applicable" if not real_training else "pending"
        parameters: dict[str, Any] = {}
        previous_inference = None
        try:
            manifest = json.loads(
                contained_path(
                    self._run_dir(str(run["run_id"])), "run_manifest.json", must_exist=True
                ).read_text(encoding="utf-8")
            )
            parameters = dict(manifest.get("validated_parameters") or {})
            total_epochs = parameters.get("epochs")
        except Exception:
            pass
        if real_training:
            try:
                event_rows = self.registry.events(str(run["run_id"]), 0, 10000)
                for event in event_rows:
                    payload = event.get("payload") or {}
                    if event.get("event_type") in {"EPOCH_STARTED", "EPOCH_COMPLETED", "BATCH_PROGRESS"}:
                        current_epoch = payload.get("epoch", current_epoch)
                        total_epochs = payload.get("total_epochs", total_epochs)
                    if event.get("event_type") in {"EPOCH_COMPLETED", "VALIDATION_COMPLETED"}:
                        latest_metrics = {
                            key: payload[key]
                            for key in (
                                "box_loss", "cls_loss", "dfl_loss",
                                "precision", "recall", "map50", "map50_95",
                            )
                            if key in payload
                        }
                        best_metric = latest_metrics.get("map50_95", best_metric)
                attempt_id = str(run.get("current_attempt_id") or "")
                if attempt_id:
                    resource_path = contained_path(
                        self._attempt_dir(str(run["run_id"]), attempt_id),
                        "resource_transition.json",
                    )
                    if resource_path.is_file():
                        previous_inference = json.loads(
                            resource_path.read_text(encoding="utf-8")
                        ).get("previous_inference")
                    artifact_root = contained_path(
                        self._attempt_dir(str(run["run_id"]), attempt_id), "artifacts"
                    )
                    if (artifact_root / "checkpoints" / "last.pt").is_file():
                        checkpoint_state = (
                            "verified"
                            if run.get("status") == COMPLETED
                            else "non_final"
                        )
                    elif any(
                        path.is_file()
                        for path in contained_path(
                            self._attempt_dir(str(run["run_id"]), attempt_id),
                            "training_output",
                        ).glob("*/weights/*.pt")
                    ):
                        checkpoint_state = "non_final"
                    report_path = artifact_root / "training_report.json"
                    if report_path.is_file() and run.get("status") == COMPLETED:
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                        latest_metrics = dict(report.get("final_metrics") or latest_metrics)
                        current_epoch = report.get("completed_epochs", current_epoch)
                        best_metric = latest_metrics.get("map50_95", best_metric)
            except Exception:
                pass
        current_attempt = attempts[-1] if attempts else {}
        return {
            **{
                key: run.get(key)
                for key in (
                    "run_id", "display_name", "schema_version", "snapshot_id",
                    "snapshot_content_digest", "snapshot_specification_digest",
                    "model_family_id", "training_adapter_id", "executor_id",
                    "execution_mode", "status", "created_at", "started_at", "updated_at",
                    "completed_at", "current_attempt_id", "parameter_digest",
                    "checkpoint_reference_id", "error_code", "safe_error_message",
                    "current_stage", "latest_safe_message",
                )
            },
            "failure_stage": current_attempt.get("failure_stage") or (
                run.get("current_stage") if run.get("status") in {FAILED, ORPHANED, INTERRUPTED} else None
            ),
            "diagnostic_id": current_attempt.get("diagnostic_id"),
            "attempts": attempts,
            "heartbeat_health": heartbeat_health,
            "cancellable": run.get("status") in ACTIVE_RUN_STATES,
            "retryable": run.get("status") in RETRYABLE_RUN_STATES,
            "dry_run": not real_training,
            "model_training_performed": real_training and run.get("status") == COMPLETED,
            "can_start_training": False,
            "current_epoch": current_epoch,
            "total_epochs": total_epochs,
            "latest_metrics": latest_metrics,
            "best_metric": best_metric,
            "checkpoint_state": checkpoint_state,
            "parameters": parameters,
            "previous_inference": previous_inference,
            "model_registered": False,
            "model_activated": False,
            "training_lease": (
                {
                    key: value
                    for key, value in (self.registry.training_lease() or {}).items()
                    if key in {"device", "acquired_at", "released_at", "release_state"}
                }
                if real_training
                else None
            ),
        }

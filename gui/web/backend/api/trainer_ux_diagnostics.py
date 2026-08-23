"""Small persistent diagnostic sink for the guided Trainer UX.

This intentionally records only workflow identifiers/states and bounded operational
metadata. It never records dataset contents, annotations, credentials, model bytes,
or file paths from user data. It exists to diagnose frontend/backend handoff and
long-running Trainer lifecycle bugs on clean-VM runs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any

from fastapi import APIRouter, Body

router = APIRouter(prefix="/api/trainer", tags=["trainer"])

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_LOG_PATH = _PROJECT_ROOT / ".trainer" / "diagnostics" / "trainer-ux.jsonl"
_MAX_LINES = 500
_LOG_LOCK = threading.RLock()


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "event",
        "step",
        "furthest_step",
        "specification_id",
        "specification_digest",
        "snapshot_id",
        "snapshot_state",
        "current_snapshot_ready",
        "reason",
        "source",
        "operation",
        "stage",
        "request_key",
        "processed",
        "total",
        "active",
        "success",
        "duration_ms",
        "error_type",
    }
    return {key: payload.get(key) for key in allowed if key in payload}


def append_backend_diagnostic(payload: dict[str, Any]) -> None:
    """Append a sanitized backend lifecycle record without exposing user content."""
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **_safe_payload(payload),
    }
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with _LOG_LOCK:
        with _LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line)


@router.post("/ux-diagnostics")
def append_trainer_ux_diagnostic(
    payload: dict[str, Any] = Body(default_factory=dict),
) -> dict[str, Any]:
    append_backend_diagnostic(payload)
    return {"ok": True, "path": str(_LOG_PATH)}


@router.get("/ux-diagnostics")
def read_trainer_ux_diagnostics() -> dict[str, Any]:
    if not _LOG_PATH.exists():
        return {"path": str(_LOG_PATH), "records": []}
    with _LOG_LOCK:
        lines = _LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-_MAX_LINES:]
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return {"path": str(_LOG_PATH), "records": records}

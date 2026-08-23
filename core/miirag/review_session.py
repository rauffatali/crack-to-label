"""Durable Human Loop review-session context.

The Annotator remains unaware of MIIRAG workflow controls.  Human Loop creates a
small dataset-scoped context before routing the user to Annotator so Setup and
Human Loop can later resume the same review cycle without relying on browser
state. Feedback records continue to be captured by the existing transparent
backend observer and remain authoritative for learning data.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4


SCHEMA_VERSION = 1
ACTIVE = "active"
COMPLETED = "completed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _root(workspace: Path) -> Path:
    path = Path(workspace) / "review_sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def active_path(workspace: Path) -> Path:
    return _root(workspace) / "active.json"


def load_active_review_session(workspace: Path) -> dict[str, Any] | None:
    path = active_path(workspace)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        return None
    if value.get("status") != ACTIVE:
        return None
    return value


def start_review_session(
    workspace: Path,
    *,
    dataset_path: Path,
    model_version: str,
    feedback_target: int,
    starting_feedback_count: int,
) -> dict[str, Any]:
    existing = load_active_review_session(workspace)
    if existing is not None:
        if str(existing.get("model_version") or "") == str(model_version):
            return existing
        complete_review_session(workspace, reason="active-model-changed")

    value = {
        "schema_version": SCHEMA_VERSION,
        "review_session_id": f"review-{uuid4().hex[:12]}",
        "status": ACTIVE,
        "dataset_path": str(Path(dataset_path).resolve()),
        "model_version": str(model_version),
        "feedback_target": max(1, int(feedback_target)),
        "starting_feedback_count": max(0, int(starting_feedback_count)),
        "started_at": _now(),
        "completed_at": None,
        "completion_reason": None,
    }
    path = active_path(workspace)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return value


def complete_review_session(workspace: Path, *, reason: str) -> dict[str, Any] | None:
    current = load_active_review_session(workspace)
    if current is None:
        return None
    value = dict(current)
    value["status"] = COMPLETED
    value["completed_at"] = _now()
    value["completion_reason"] = str(reason or "completed")

    root = _root(workspace)
    archive = root / f"{value['review_session_id']}.json"
    temporary = archive.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(archive)
    active_path(workspace).unlink(missing_ok=True)
    return value

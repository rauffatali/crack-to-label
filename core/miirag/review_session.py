"""Durable Human Loop review-session context.

Review sessions are short-lived visits to Annotator inside a longer model-bound
review campaign.  The campaign may span several compatible datasets; each review
session records exactly which enrolled dataset is active while feedback remains
pooled against the same model/campaign.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4


SCHEMA_VERSION = 2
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
    if not isinstance(value, dict) or int(value.get("schema_version", 0) or 0) not in {1, SCHEMA_VERSION}:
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
    campaign_id: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    existing = load_active_review_session(workspace)
    if existing is not None:
        same_context = (
            str(existing.get("model_version") or "") == str(model_version)
            and str(existing.get("campaign_id") or "") == str(campaign_id or "")
            and str(existing.get("dataset_id") or "") == str(dataset_id or "")
        )
        if same_context:
            return existing
        complete_review_session(workspace, reason="review-context-changed")

    value = {
        "schema_version": SCHEMA_VERSION,
        "review_session_id": f"review-{uuid4().hex[:12]}",
        "status": ACTIVE,
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_id": None if dataset_id is None else str(dataset_id),
        "campaign_id": None if campaign_id is None else str(campaign_id),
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

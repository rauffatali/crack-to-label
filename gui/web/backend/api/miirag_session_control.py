"""Explicit user controls for cancelling Human Loop review and detaching Setup data.

These endpoints deliberately preserve experiment evidence. Cancelling a review
closes the short-lived review session and active campaign, while detaching a
dataset clears only the live backend/browser binding and the machine-local
configured dataset path. Images, labels, feedback, models and Trainer artifacts
remain on disk.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.project_config import (
    DATASET_ENV_VAR,
    DEFAULT_LOCAL_CONFIG,
    resolve_project_config,
    update_local_config,
)
from core.miirag.proposals import PendingProposalStore
from core.miirag.review_session import (
    active_path as review_active_path,
    complete_review_session,
    load_active_review_session,
)
from core.miirag.workspace_lock import shared_workspace_lock
from ..session import get_session
from ..services.miirag_campaign_context import experiment_service
from .miirag_workflow import get_workflow_state


router = APIRouter(tags=["miirag-session-control"])

_LOCKED_DETACH_STATES = frozenset({
    "TRAINING_IN_PROGRESS",
    "CANDIDATE_READY",
    "DECISION_REQUIRED",
})


class CancelReviewPayload(BaseModel):
    reason: str = Field(default="Cancelled by user", min_length=1, max_length=500)


class DetachDatasetPayload(BaseModel):
    cancel_human_loop_review: bool = False
    reason: str = Field(default="Dataset detached by user", min_length=1, max_length=500)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _snapshot_file(path: Path) -> bytes | None:
    """Capture exact file bytes, using ``None`` to represent an absent file."""

    try:
        return path.read_bytes() if path.is_file() else None
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Unable to snapshot state before mutation: {path}: {exc}") from exc


def _restore_file(path: Path, snapshot: bytes | None) -> None:
    """Restore a previously captured file exactly and atomically when possible."""

    if snapshot is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".rollback.tmp")
    temporary.write_bytes(snapshot)
    temporary.replace(path)


def _restore_snapshots(snapshots: dict[Path, bytes | None]) -> None:
    """Restore a group of file snapshots and surface any rollback failures."""

    failures: list[str] = []
    for path, snapshot in snapshots.items():
        try:
            _restore_file(path, snapshot)
        except OSError as exc:
            failures.append(f"{path}: {exc}")
    if failures:
        raise RuntimeError("; ".join(failures))


def _write_cancellation_audit(*, root: Path, campaign: Any, completed_campaign: Any, reason: str) -> Path:
    """Persist the durable user-cancellation marker used by lifecycle filtering."""

    audit_dir = root / "campaign_cancellations"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "schema_version": 1,
        "campaign_id": campaign.campaign_id,
        "model_version": campaign.model_version,
        "cancelled_at": _now(),
        "reason": str(reason),
        "preserved_campaign": completed_campaign.to_dict(),
    }
    destination = audit_dir / f"{campaign.campaign_id}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def _restore_live_dataset_session(dataset_path: Path, labels: list[str]) -> None:
    """Rebuild the live backend dataset session after a failed detach transaction."""

    from ..schemas import DatasetLoadRequest
    from .dataset import load_dataset

    response = load_dataset(
        DatasetLoadRequest(
            path=str(Path(dataset_path)),
            skip_validation=True,
            labels=list(labels or []),
        )
    )
    if not bool(getattr(response, "success", False)):
        raise RuntimeError("Dataset reload did not report success.")


def _cancel_review_state(*, reason: str, root: Path | None = None) -> dict[str, Any]:
    """Atomically close active review/campaign state and discard unresolved proposals."""

    if root is None:
        service = experiment_service()
        if service is None:
            return {
                "cancelled": False,
                "review_session_cancelled": False,
                "campaign_cancelled": False,
                "pending_proposals_cleared": 0,
                "message": "No Human Loop experiment is currently attached.",
            }
        root = Path(service.root)
    else:
        root = Path(root)

    store = ReviewCampaignStore(root)
    proposal_store = PendingProposalStore(root / "proposals")
    with shared_workspace_lock(root):
        review_session = load_active_review_session(root)
        campaign = store.active()
        if review_session is None and campaign is None:
            return {
                "cancelled": False,
                "review_session_cancelled": False,
                "campaign_cancelled": False,
                "pending_proposals_cleared": 0,
                "review_session_id": None,
                "campaign_id": None,
                "message": "There is no active Human Loop review session or campaign to cancel.",
            }

        watched: set[Path] = {proposal_store.path}
        if review_session is not None:
            watched.add(review_active_path(root))
            watched.add(root / "review_sessions" / f"{review_session['review_session_id']}.json")
        if campaign is not None:
            watched.add(store.active_path)
            watched.add(root / "campaigns" / f"{campaign.campaign_id}.json")
            watched.add(root / "campaign_cancellations" / f"{campaign.campaign_id}.json")
        snapshots = {path: _snapshot_file(path) for path in watched}

        completed_session = None
        completed_campaign = None
        pending_proposals_cleared = 0
        try:
            completed_session = complete_review_session(root, reason="cancelled-by-user")
            if campaign is not None:
                completed_campaign = store.complete(campaign.campaign_id)
                _write_cancellation_audit(
                    root=root,
                    campaign=campaign,
                    completed_campaign=completed_campaign,
                    reason=reason,
                )
            pending_proposals_cleared = proposal_store.clear()
        except Exception as exc:
            try:
                _restore_snapshots(snapshots)
            except Exception as rollback_exc:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Human Loop cancellation failed and rollback could not fully restore the active state: "
                        f"{rollback_exc}"
                    ),
                ) from exc
            if isinstance(exc, HTTPException):
                raise
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise HTTPException(status_code=500, detail=f"Unable to cancel the Human Loop review safely: {exc}") from exc

    return {
        "cancelled": True,
        "review_session_cancelled": review_session is not None,
        "campaign_cancelled": campaign is not None,
        "pending_proposals_cleared": pending_proposals_cleared,
        "review_session_id": None if completed_session is None else completed_session.get("review_session_id"),
        "campaign_id": None if completed_campaign is None else completed_campaign.campaign_id,
        "message": "Current Human Loop review cancelled. Feedback and model evidence were preserved for audit.",
    }


def _resolved_configured_dataset() -> str:
    """Return the currently resolved dataset path, or an empty string when unavailable."""

    try:
        resolved = resolve_project_config()
    except Exception:
        return ""
    return str(dict(resolved.get("dataset") or {}).get("path", "") or "").strip()


def _detach_workspace_root() -> tuple[Path | None, Any | None]:
    """Resolve the canonical workspace lock shared with adaptation preparation."""

    service = experiment_service()
    if service is not None:
        return Path(service.root), service
    session_path = getattr(get_session(), "dataset_path", None)
    raw = str(session_path or _resolved_configured_dataset() or "").strip()
    if not raw:
        return None, None
    try:
        dataset = Path(raw).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        dataset = Path(raw).expanduser().absolute()
    return dataset / "output" / "miirag", None


@router.post("/api/miirag/workflow/cancel-review")
def cancel_human_loop_review(body: CancelReviewPayload) -> dict[str, Any]:
    """Cancel an active Human Loop review/campaign without deleting evidence."""

    reason = str(body.reason or "Cancelled by user").strip() or "Cancelled by user"
    return _cancel_review_state(reason=reason)


def _detach_dataset_locked(body: DetachDatasetPayload, attached_service: Any | None) -> dict[str, Any]:
    """Commit detach while the canonical workspace transition lock is held."""

    workflow = get_workflow_state()
    state = str(workflow.get("state") or "")
    pending_handoff = workflow.get("pending_handoff")
    candidate_model_id = str(workflow.get("candidate_model_id") or "").strip()
    if state in _LOCKED_DETACH_STATES or bool(pending_handoff) or bool(candidate_model_id):
        raise HTTPException(
            status_code=409,
            detail="Cancel the current frozen Trainer/candidate cycle before detaching the dataset.",
        )

    has_review_state = bool(workflow.get("review_session") or workflow.get("campaign_id"))
    service = attached_service or experiment_service()
    cancellation_root: Path | None = None
    if has_review_state:
        if not body.cancel_human_loop_review:
            raise HTTPException(
                status_code=409,
                detail="Cancel the current Human Loop review/campaign before detaching, or request both atomically.",
            )
        if service is None:
            raise HTTPException(
                status_code=409,
                detail="The active Human Loop review cannot be resolved safely for cancellation.",
            )
        cancellation_root = Path(service.root)

    session = get_session()
    previous_dataset = getattr(session, "dataset_path", None)
    previous_labels = list(getattr(session, "labels", []) or [])
    previous_configured_dataset = _resolved_configured_dataset()
    local_config_path = Path(DEFAULT_LOCAL_CONFIG)
    local_config_snapshot = _snapshot_file(local_config_path)

    proposal_store: PendingProposalStore | None = None
    proposal_path: Path | None = None
    proposal_snapshot: bytes | None = None
    if service is not None:
        proposal_store = PendingProposalStore(Path(service.root) / "proposals")
        proposal_path = proposal_store.path
        proposal_snapshot = _snapshot_file(proposal_path)

    try:
        update_local_config({"dataset": {"path": ""}})
    except OSError as exc:
        try:
            _restore_file(local_config_path, local_config_snapshot)
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"Unable to clear the machine-local dataset binding: {exc}") from exc

    try:
        session.reset()
    except Exception as exc:
        try:
            _restore_file(local_config_path, local_config_snapshot)
        except OSError as rollback_exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Unable to clear the live dataset session: {exc}. "
                    f"The local dataset binding also could not be restored: {rollback_exc}"
                ),
            ) from exc
        raise HTTPException(status_code=500, detail=f"Unable to clear the live dataset session: {exc}") from exc

    pending_proposals_cleared = 0
    if proposal_store is not None:
        try:
            pending_proposals_cleared = proposal_store.clear()
        except Exception as proposal_exc:
            rollback_failures: list[str] = []
            try:
                _restore_file(local_config_path, local_config_snapshot)
            except OSError as rollback_exc:
                rollback_failures.append(f"local configuration: {rollback_exc}")
            if proposal_path is not None:
                try:
                    _restore_file(proposal_path, proposal_snapshot)
                except OSError as rollback_exc:
                    rollback_failures.append(f"pending proposals: {rollback_exc}")
            if previous_dataset is not None:
                try:
                    _restore_live_dataset_session(Path(previous_dataset), previous_labels)
                except Exception as rollback_exc:
                    rollback_failures.append(f"live dataset session: {rollback_exc}")
            detail = f"Unable to clear dataset-scoped pending proposals safely: {proposal_exc}"
            if rollback_failures:
                detail += " Detach rollback was incomplete: " + "; ".join(rollback_failures)
            raise HTTPException(status_code=500, detail=detail) from proposal_exc

    cancellation = None
    if cancellation_root is not None:
        try:
            cancellation = _cancel_review_state(reason=str(body.reason), root=cancellation_root)
        except HTTPException as cancellation_exc:
            rollback_failures: list[str] = []
            try:
                _restore_file(local_config_path, local_config_snapshot)
            except OSError as rollback_exc:
                rollback_failures.append(f"local configuration: {rollback_exc}")
            if proposal_path is not None:
                try:
                    _restore_file(proposal_path, proposal_snapshot)
                except OSError as rollback_exc:
                    rollback_failures.append(f"pending proposals: {rollback_exc}")
            if previous_dataset is not None:
                try:
                    _restore_live_dataset_session(Path(previous_dataset), previous_labels)
                except Exception as rollback_exc:
                    rollback_failures.append(f"live dataset session: {rollback_exc}")
            if rollback_failures:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"{cancellation_exc.detail} Detach rollback was incomplete: "
                        + "; ".join(rollback_failures)
                    ),
                ) from cancellation_exc
            raise cancellation_exc

    return {
        "detached": True,
        "previous_dataset_path": None if previous_dataset is None else str(Path(previous_dataset)),
        "previous_configured_dataset_path": previous_configured_dataset or None,
        "pending_proposals_cleared": pending_proposals_cleared,
        "human_loop_cancellation": cancellation,
        "message": "Dataset detached from Setup. Files and experiment evidence were not deleted.",
    }


@router.post("/api/dataset/detach")
def detach_dataset(body: DetachDatasetPayload) -> dict[str, Any]:
    """Detach the current dataset as one workspace-serialized lifecycle transition."""

    env_dataset = str(os.environ.get(DATASET_ENV_VAR, "") or "").strip()
    if env_dataset:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot detach while {DATASET_ENV_VAR} is set. Unset that environment variable and restart "
                "the app so the dataset is not immediately rebound."
            ),
        )

    workspace, service = _detach_workspace_root()
    if workspace is None:
        return _detach_dataset_locked(body, service)
    with shared_workspace_lock(workspace):
        # The workflow/candidate facts are read only after the same lock used by
        # adaptation preparation has been acquired, closing the TOCTOU window.
        return _detach_dataset_locked(body, service)

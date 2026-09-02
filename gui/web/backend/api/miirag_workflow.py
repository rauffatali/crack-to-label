"""Cross-surface MIIRAG workflow state for Setup, Human Loop and Trainer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.domain import FeedbackOutcome, HumanLoopConfig
from core.miirag.project_config import resolve_project_config
from core.miirag.review_session import complete_review_session, load_active_review_session
from core.miirag.service import HumanLoopService
from core.miirag.workflow_state import decide_workflow_state
from core.trainer.local_execution import ACTIVE_RUN_STATES, LocalExecutionError
from . import trainer_task_dispatch
from ..session import get_session
from ..services.miirag_campaign_context import experiment_service, loaded_class_names
from ..services.trainer_dataset_context import clear_trainer_dataset


router = APIRouter(prefix="/api/miirag", tags=["miirag-workflow"])
_CANCELLABLE_CYCLE_STATES = frozenset({
    "TRAINING_IN_PROGRESS",
    "CANDIDATE_READY",
    "DECISION_REQUIRED",
})
_FINAL_HANDOFF_STATUSES = frozenset({"candidate_registered", "cancelled"})


class CancelWorkflowCyclePayload(BaseModel):
    reason: str = Field(default="Cancelled by user", min_length=1, max_length=500)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _configured_dataset() -> Path | None:
    try:
        config = resolve_project_config()
    except Exception:
        return None
    raw = str(dict(config.get("dataset") or {}).get("path", "") or "").strip()
    if not raw:
        return None
    try:
        candidate = Path(raw).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        candidate = Path(raw).expanduser().absolute()
    return candidate if candidate.is_dir() else None


def _dataset_context() -> tuple[Path | None, bool]:
    session_path = getattr(get_session(), "dataset_path", None)
    if session_path is not None:
        try:
            path = Path(session_path).expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            path = Path(session_path).expanduser().absolute()
        if path.is_dir():
            return path, True
    return _configured_dataset(), False


def _matching_trainer_run(handoff: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve only the exact Trainer run durably bound to this handoff.

    Older code guessed by looking for the newest run that shared the parent
    checkpoint. That was insufficient because an independent experiment may use
    the same parent. Barbosa handoffs are now bound at Trainer run creation, so
    no parent-checkpoint heuristic is allowed in the authoritative workflow.
    """

    explicit = str(handoff.get("trainer_run_id") or "").strip()
    if not explicit:
        return None
    try:
        trainer_task_dispatch.initialize_task_aware_services()
        registry = trainer_task_dispatch._task_run_service().registry
        return registry.get_run(explicit)
    except (LocalExecutionError, OSError, ValueError, Exception):
        return None


def _reconciled_matching_trainer_run(handoff: dict[str, Any]) -> dict[str, Any] | None:
    """Refresh a cancellation-bound Trainer run before deciding it stopped."""

    explicit = str(handoff.get("trainer_run_id") or "").strip()
    if not explicit:
        return None
    try:
        trainer_task_dispatch.initialize_task_aware_services()
        service = trainer_task_dispatch._task_run_service()
        run = service.registry.get_run(explicit)
        if str(run.get("status") or "").upper() in ACTIVE_RUN_STATES:
            run = service.reconcile(explicit)
        return run
    except (LocalExecutionError, OSError, ValueError, Exception):
        return None


def _handoff_path(service: HumanLoopService, handoff_id: str) -> Path | None:
    identifier = str(handoff_id or "").strip()
    if not identifier or Path(identifier).name != identifier:
        return None
    if any(not (char.isalnum() or char in "-._") for char in identifier):
        return None
    return service.root / "trainer_handoffs" / f"{identifier}.json"


def _write_handoff(service: HumanLoopService, handoff: dict[str, Any]) -> None:
    path = _handoff_path(service, str(handoff.get("handoff_id") or ""))
    if path is None:
        raise ValueError("The Human Loop Trainer handoff identity is invalid.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with service._lock:
        temporary.write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)


def _mark_handoff_cancellation_requested(
    service: HumanLoopService,
    handoff: dict[str, Any],
    *,
    reason: str,
    run_status: str | None,
) -> dict[str, Any]:
    updated = dict(handoff)
    previous = str(updated.get("status") or "prepared")
    if previous != "cancellation_requested":
        updated["status_before_cancellation"] = previous
        updated["cancellation_requested_at"] = _now()
    updated["status"] = "cancellation_requested"
    updated["cancellation_reason"] = str(reason)
    updated["trainer_run_status_at_cancellation_request"] = run_status
    _write_handoff(service, updated)
    return updated


def _mark_handoff_cancelled(
    service: HumanLoopService,
    handoff: dict[str, Any],
    *,
    reason: str,
    run_status: str | None,
) -> dict[str, Any]:
    updated = dict(handoff)
    previous = str(updated.get("status") or "prepared")
    if previous != "cancellation_requested":
        updated["status_before_cancellation"] = previous
        updated.setdefault("cancellation_requested_at", _now())
    updated["status"] = "cancelled"
    updated["cancellation_reason"] = str(reason)
    updated["cancelled_at"] = _now()
    updated["trainer_run_status_at_cancel"] = run_status
    _write_handoff(service, updated)
    handoff_id = str(updated.get("handoff_id") or "").strip()
    if handoff_id:
        clear_trainer_dataset(handoff_id=handoff_id)
    return updated


def _read_handoff(service: HumanLoopService, handoff_id: str) -> dict[str, Any] | None:
    path = _handoff_path(service, handoff_id)
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or str(payload.get("handoff_id") or "") != handoff_id:
        return None
    return payload


def _latest_pending_handoff(service: HumanLoopService) -> dict[str, Any] | None:
    root = service.root / "trainer_handoffs"
    if not root.is_dir():
        return None
    candidates: list[dict[str, Any]] = []
    for path in root.glob("handoff-*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        status = str(payload.get("status") or "").casefold()
        if status in _FINAL_HANDOFF_STATUSES:
            continue
        if status == "cancellation_requested":
            run = _reconciled_matching_trainer_run(payload)
            run_status = None if run is None else str(run.get("status") or "").upper()
            if run is None or run_status not in ACTIVE_RUN_STATES:
                try:
                    _mark_handoff_cancelled(
                        service,
                        payload,
                        reason=str(payload.get("cancellation_reason") or "Cancelled by user"),
                        run_status=run_status,
                    )
                except (OSError, ValueError):
                    # Keep the cancellation request visible/retryable if its
                    # durable audit update could not be promoted safely.
                    pass
                else:
                    continue
        try:
            payload["_path_mtime"] = path.stat().st_mtime
        except OSError:
            payload["_path_mtime"] = 0.0
        candidates.append(payload)
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (str(item.get("created_at") or ""), float(item.get("_path_mtime") or 0)),
        reverse=True,
    )
    handoff = dict(candidates[0])
    handoff.pop("_path_mtime", None)
    run = _matching_trainer_run(handoff)
    if run is not None:
        handoff["trainer_run_id"] = run.get("run_id")
        handoff["trainer_run_status"] = run.get("status")
        handoff["trainer_run_retryable"] = bool(run.get("retryable"))
        handoff["trainer_run_current_epoch"] = run.get("current_epoch")
        handoff["trainer_run_total_epochs"] = run.get("total_epochs")
    return handoff


def _candidate_and_evaluation(service: HumanLoopService) -> tuple[Any | None, dict[str, Any] | None]:
    candidate = next(
        (entry for entry in service.model_registry.versions() if entry.status.value == "candidate"),
        None,
    )
    if candidate is None:
        return None, None
    path = service.root / "evaluations" / f"{candidate.version_id}.json"
    if not path.is_file():
        return candidate, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return candidate, None
    return candidate, payload if isinstance(payload, dict) else None


def _campaign_config(campaign, service: HumanLoopService) -> HumanLoopConfig:
    current = service.load_config()
    return HumanLoopConfig(
        enabled=True,
        threshold=int(campaign.feedback_target),
        minimum_corrected=int(campaign.minimum_corrected),
        eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
        manual_promotion=current.manual_promotion,
    )


def _empty_payload(decision: Any) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "dataset_available": False,
        "dataset_loaded": False,
        "dataset_path": None,
        "human_loop_enabled": False,
        "active_model_id": None,
        "candidate_model_id": None,
        "feedback_count": 0,
        "feedback_target": 0,
        "review_session": None,
        "pending_handoff": None,
        "training_run_id": None,
        "training_run_status": None,
        "campaign_id": None,
        "campaign_dataset_count": 0,
        "campaign_remaining": 0,
        "campaign_current_dataset_compatible": None,
        "campaign_current_dataset_enrolled": False,
        **decision.to_dict(),
    }


@router.get("/workflow-state")
def get_workflow_state() -> dict[str, Any]:
    dataset, dataset_loaded = _dataset_context()
    service = experiment_service()
    if dataset is None or service is None:
        decision = decide_workflow_state(human_loop_enabled=False, active_model_id=None)
        return _empty_payload(decision)

    config = service.load_config()
    versions = service.model_registry.versions()
    active = next((entry for entry in versions if entry.status.value == "active"), None)

    campaign_store = ReviewCampaignStore(service.root)
    campaign = campaign_store.active()
    feedback = None
    if active is not None:
        try:
            if campaign is not None and campaign.model_version == active.version_id:
                feedback = service.feedback_store.status(
                    active.version_id,
                    _campaign_config(campaign, service),
                    campaign_id=campaign.campaign_id,
                )
            else:
                feedback = service.feedback_status(active.version_id)
        except (OSError, ValueError):
            feedback = None

    handoff = _latest_pending_handoff(service)
    candidate, evaluation = _candidate_and_evaluation(service)
    review_session = load_active_review_session(service.root)
    if review_session is not None and active is not None and review_session.get("model_version") != active.version_id:
        review_session = None
    if review_session is not None and campaign is not None:
        session_campaign = str(review_session.get("campaign_id") or "")
        if session_campaign and session_campaign != campaign.campaign_id:
            review_session = None

    evaluated = evaluation is not None
    passed = None if evaluation is None else bool(evaluation.get("passed"))
    feedback_count = int(getattr(feedback, "eligible_records", 0) or 0)
    feedback_target = int(getattr(feedback, "threshold", config.threshold) or config.threshold)
    feedback_ready = bool(getattr(feedback, "ready", False))

    campaign_id = None
    campaign_dataset_count = 0
    campaign_remaining = max(0, feedback_target - feedback_count)
    campaign_current_dataset_compatible = None
    campaign_current_dataset_enrolled = False
    if campaign is not None:
        campaign_id = campaign.campaign_id
        campaign_dataset_count = len(campaign.datasets)
        current_id = None
        try:
            from core.miirag.dataset_roles import canonical_dataset_id

            current_id = canonical_dataset_id(dataset)
        except Exception:
            current_id = None
        campaign_current_dataset_enrolled = bool(
            current_id and any(item.dataset_id == current_id for item in campaign.datasets)
        )
        try:
            compatibility = campaign_store.compatibility(
                campaign,
                dataset_path=dataset,
                class_names=loaded_class_names(),
                task="segmentation",
                model_family=campaign.model_family,
                annotation_format="polygon",
            )
            campaign_current_dataset_compatible = bool(compatibility.get("compatible")) if isinstance(compatibility, dict) else bool(getattr(compatibility, "compatible", False))
        except Exception:
            campaign_current_dataset_compatible = False

    decision = decide_workflow_state(
        human_loop_enabled=bool(config.enabled),
        active_model_id=None if active is None else active.version_id,
        feedback_eligible=feedback_count,
        feedback_threshold=feedback_target,
        feedback_ready=feedback_ready,
        review_session_active=review_session is not None,
        pending_handoff=handoff,
        candidate_model_id=None if candidate is None else candidate.version_id,
        candidate_evaluated=evaluated,
        candidate_evaluation_passed=passed,
    )

    return {
        "schema_version": 2,
        "dataset_available": True,
        "dataset_loaded": dataset_loaded,
        "dataset_path": str(dataset),
        "human_loop_enabled": bool(config.enabled),
        "active_model_id": None if active is None else active.version_id,
        "candidate_model_id": None if candidate is None else candidate.version_id,
        "feedback_count": feedback_count,
        "feedback_target": feedback_target,
        "review_session": review_session,
        "pending_handoff": handoff,
        "training_run_id": None if handoff is None else handoff.get("trainer_run_id"),
        "training_run_status": None if handoff is None else handoff.get("trainer_run_status"),
        "campaign_id": campaign_id,
        "campaign_dataset_count": campaign_dataset_count,
        "campaign_remaining": campaign_remaining,
        "campaign_current_dataset_compatible": campaign_current_dataset_compatible,
        "campaign_current_dataset_enrolled": campaign_current_dataset_enrolled,
        **decision.to_dict(),
    }


@router.post("/workflow/cancel-cycle")
def cancel_workflow_cycle(body: CancelWorkflowCyclePayload) -> dict[str, Any]:
    """Abandon the frozen/training/candidate cycle without deleting evidence.

    The active model is never changed. Candidate checkpoints, Trainer runs,
    feedback batches, evaluation reports and handoff files remain on disk for
    audit/debugging. A live Trainer run receives its normal cooperative cancel
    request first; the dataset remains locked until that run has actually left
    an active state.
    """

    service = experiment_service()
    if service is None:
        raise HTTPException(status_code=409, detail="No Human Loop experiment is available to cancel.")

    current = get_workflow_state()
    state = str(current.get("state") or "")
    if state not in _CANCELLABLE_CYCLE_STATES:
        raise HTTPException(
            status_code=409,
            detail="There is no frozen training/candidate cycle that can be cancelled from the current workflow state.",
        )

    reason = str(body.reason or "Cancelled by user").strip() or "Cancelled by user"
    candidate_id = str(current.get("candidate_model_id") or "").strip()
    if candidate_id:
        try:
            candidate = service.model_registry.get(candidate_id)
            candidate_run_id = str(candidate.metadata.get("trainer_run_id") or "").strip()
            candidate_run_status: str | None = None
            if candidate_run_id:
                try:
                    trainer_task_dispatch.initialize_task_aware_services()
                    trainer_service = trainer_task_dispatch._task_run_service()
                    trainer_run = trainer_service.registry.get_run(candidate_run_id)
                    candidate_run_status = str(trainer_run.get("status") or "").upper() or None
                except (LocalExecutionError, OSError, ValueError):
                    # Candidate rejection is still valid when historical Trainer
                    # state cannot be re-opened. Preserve the run id in existing
                    # candidate/handoff metadata without fabricating a status.
                    candidate_run_status = None
            if candidate.status.value == "candidate":
                service.model_registry.reject(
                    candidate_id,
                    reason=f"cycle_cancelled_by_user: {reason}",
                )
            handoff_id = str(candidate.metadata.get("handoff_id") or "").strip()
            if handoff_id:
                handoff = _read_handoff(service, handoff_id)
                if handoff is not None:
                    _mark_handoff_cancelled(
                        service,
                        handoff,
                        reason=reason,
                        run_status=candidate_run_status,
                    )
                else:
                    clear_trainer_dataset(handoff_id=handoff_id)
            complete_review_session(service.root, reason="cycle-cancelled-by-user")
        except (KeyError, ValueError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "cancelled": True,
            "cancellation_pending": False,
            "previous_state": state,
            "active_model_id": current.get("active_model_id"),
            "candidate_model_id": candidate_id,
            "training_run_id": candidate_run_id or None,
            "training_run_status": candidate_run_status,
            "message": "Candidate rejected and current active model kept. Cycle evidence was preserved for audit.",
        }

    handoff = current.get("pending_handoff")
    if not isinstance(handoff, dict):
        raise HTTPException(status_code=409, detail="The frozen Trainer handoff could not be resolved.")

    run_id = str(handoff.get("trainer_run_id") or "").strip()
    run_status = str(handoff.get("trainer_run_status") or "").upper() or None
    if run_id:
        try:
            trainer_task_dispatch.initialize_task_aware_services()
            trainer_service = trainer_task_dispatch._task_run_service()
            run = trainer_service.registry.get_run(run_id)
            run_status = str(run.get("status") or "").upper() or None
            if run_status in ACTIVE_RUN_STATES:
                run = trainer_service.cancel(run_id)
                run_status = str(run.get("status") or "").upper() or None
                if run_status in ACTIVE_RUN_STATES:
                    _mark_handoff_cancellation_requested(
                        service,
                        handoff,
                        reason=reason,
                        run_status=run_status,
                    )
                    complete_review_session(service.root, reason="cycle-cancellation-requested")
                    return {
                        "cancelled": False,
                        "cancellation_pending": True,
                        "previous_state": state,
                        "active_model_id": current.get("active_model_id"),
                        "candidate_model_id": None,
                        "training_run_id": run_id,
                        "training_run_status": run_status,
                        "message": "Trainer cancellation was requested. The dataset stays locked until the worker stops safely.",
                    }
        except LocalExecutionError as exc:
            # A missing/already-terminal run must not strand a durable handoff;
            # the preserved handoff still records the run id for audit.
            if exc.code not in {"RUN_NOT_FOUND", "ATTEMPT_NOT_FOUND"}:
                raise HTTPException(status_code=409, detail=exc.safe_message) from exc

    try:
        _mark_handoff_cancelled(
            service,
            handoff,
            reason=reason,
            run_status=run_status,
        )
        complete_review_session(service.root, reason="cycle-cancelled-by-user")
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "cancelled": True,
        "cancellation_pending": False,
        "previous_state": state,
        "active_model_id": current.get("active_model_id"),
        "candidate_model_id": None,
        "training_run_id": run_id or None,
        "training_run_status": run_status,
        "message": "Current Human Loop cycle cancelled. Feedback, Trainer artifacts and handoff evidence were preserved for audit.",
    }

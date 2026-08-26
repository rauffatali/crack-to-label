"""Cross-surface MIIRAG workflow state for Setup, Human Loop and Trainer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.domain import FeedbackOutcome, HumanLoopConfig
from core.miirag.project_config import resolve_project_config
from core.miirag.review_session import load_active_review_session
from core.miirag.service import HumanLoopService
from core.miirag.workflow_state import decide_workflow_state
from core.trainer.local_execution import LocalExecutionError, REAL_EXECUTION_MODE
from . import trainer_task_dispatch
from ..session import get_session
from ..services.miirag_campaign_context import experiment_service, loaded_class_names


router = APIRouter(prefix="/api/miirag", tags=["miirag-workflow"])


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
    """Resolve a handoff to its Trainer run without browser/session state."""

    try:
        trainer_task_dispatch.initialize_task_aware_services()
        registry = trainer_task_dispatch._task_run_service().registry
    except Exception:
        return None

    explicit = str(handoff.get("trainer_run_id") or "").strip()
    if explicit:
        try:
            return registry.get_run(explicit)
        except (LocalExecutionError, OSError, ValueError):
            return None

    parent_reference = str(handoff.get("parent_checkpoint_registry_id") or "").strip()
    if not parent_reference:
        return None
    created_at = str(handoff.get("created_at") or "")
    candidates = []
    try:
        for run in registry.list_runs():
            if run.get("execution_mode") != REAL_EXECUTION_MODE:
                continue
            if str(run.get("checkpoint_reference_id") or "") != parent_reference:
                continue
            if created_at and str(run.get("created_at") or "") < created_at:
                continue
            candidates.append(run)
    except (LocalExecutionError, OSError, ValueError):
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda run: str(run.get("created_at") or ""), reverse=True)
    return candidates[0]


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
        if str(payload.get("status") or "") == "candidate_registered":
            continue
        payload["_path_mtime"] = path.stat().st_mtime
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

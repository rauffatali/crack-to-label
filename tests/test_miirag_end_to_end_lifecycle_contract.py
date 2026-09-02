from __future__ import annotations

from core.miirag.workflow_state import (
    CANDIDATE_READY,
    DECISION_REQUIRED,
    FEEDBACK_READY,
    NEEDS_BASELINE,
    NOT_CONFIGURED,
    READY_FOR_REVIEW,
    REVIEW_IN_PROGRESS,
    TRAINING_IN_PROGRESS,
    decide_workflow_state,
)


def _decision(**kwargs):
    return decide_workflow_state(**kwargs)


def test_trainer_to_human_loop_lifecycle_contract_end_to_end() -> None:
    """Exercise the authoritative lifecycle in the same order a user traverses it.

    This deliberately stays at the orchestration boundary: Trainer owns training,
    while Human Loop owns feedback, lineage, candidate evaluation and decisions.
    The lower-level suites independently verify checkpoint trust, dataset binding,
    run identity and registry mutations.
    """
    configured = _decision(human_loop_enabled=False, active_model_id=None)
    assert (configured.state, configured.action) == (NOT_CONFIGURED, "configure_human_loop")

    needs_baseline = _decision(human_loop_enabled=True, active_model_id=None)
    assert (needs_baseline.state, needs_baseline.action, needs_baseline.destination) == (
        NEEDS_BASELINE,
        "choose_baseline",
        "/trainer?purpose=baseline",
    )

    baseline_active = _decision(human_loop_enabled=True, active_model_id="v0")
    assert (baseline_active.state, baseline_active.action) == (READY_FOR_REVIEW, "start_review")

    reviewing = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        review_session_active=True,
    )
    assert (reviewing.state, reviewing.action) == (REVIEW_IN_PROGRESS, "continue_review")

    feedback_ready = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_ready=True,
    )
    assert (feedback_ready.state, feedback_ready.action) == (FEEDBACK_READY, "prepare_adaptation")

    trainer_running = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "RUNNING"},
    )
    assert (trainer_running.state, trainer_running.action, trainer_running.destination) == (
        TRAINING_IN_PROGRESS,
        "continue_candidate_training",
        "/trainer?handoff=handoff-1",
    )

    trainer_completed = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "COMPLETED"},
    )
    assert (trainer_completed.state, trainer_completed.action, trainer_completed.destination) == (
        TRAINING_IN_PROGRESS,
        "register_candidate",
        "/human-loop",
    )

    candidate_registered = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        candidate_model_id="v1",
    )
    assert (candidate_registered.state, candidate_registered.action) == (CANDIDATE_READY, "evaluate_candidate")

    decision_required = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        candidate_model_id="v1",
        candidate_evaluated=True,
        candidate_evaluation_passed=True,
    )
    assert (decision_required.state, decision_required.action) == (DECISION_REQUIRED, "decide_candidate")

    promoted = _decision(human_loop_enabled=True, active_model_id="v1")
    assert (promoted.state, promoted.action) == (READY_FOR_REVIEW, "start_review")

    rolled_back = _decision(human_loop_enabled=True, active_model_id="v0")
    assert (rolled_back.state, rolled_back.action) == (READY_FOR_REVIEW, "start_review")


def test_failed_trainer_run_remains_recoverable_without_creating_candidate() -> None:
    failed = _decision(
        human_loop_enabled=True,
        active_model_id="v0",
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "FAILED"},
    )
    assert failed.state == TRAINING_IN_PROGRESS
    assert failed.action == "continue_candidate_training"
    assert failed.destination == "/trainer?handoff=handoff-1"
    assert failed.action_label == "Recover training"

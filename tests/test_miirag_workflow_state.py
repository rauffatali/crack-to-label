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


def test_not_configured_owns_configuration_action():
    value = decide_workflow_state(human_loop_enabled=False, active_model_id=None)
    assert value.state == NOT_CONFIGURED
    assert value.action == "configure_human_loop"
    assert value.destination.startswith("/human-loop")


def test_enabled_loop_without_model_needs_baseline():
    value = decide_workflow_state(human_loop_enabled=True, active_model_id=None)
    assert value.state == NEEDS_BASELINE
    assert value.destination.startswith("/trainer")


def test_active_model_without_feedback_is_ready_for_review():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_threshold=50,
    )
    assert value.state == READY_FOR_REVIEW
    assert value.destination == "/annotate"


def test_started_review_is_in_progress_before_first_feedback():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=0,
        feedback_threshold=50,
        review_session_active=True,
    )
    assert value.state == REVIEW_IN_PROGRESS
    assert value.action == "continue_review"


def test_partial_feedback_is_review_in_progress():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=31,
        feedback_threshold=50,
    )
    assert value.state == REVIEW_IN_PROGRESS
    assert value.action_label == "Continue reviewing"
    assert "19 more" in value.description


def test_feedback_threshold_moves_to_feedback_ready():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=50,
        feedback_threshold=50,
        feedback_ready=True,
        review_session_active=True,
    )
    assert value.state == FEEDBACK_READY
    assert value.action == "prepare_adaptation"
    assert value.destination == "/human-loop"


def test_persisted_handoff_outranks_feedback_ready():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=50,
        feedback_threshold=50,
        feedback_ready=True,
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "RUNNING"},
    )
    assert value.state == TRAINING_IN_PROGRESS
    assert value.action_label == "View training progress"
    assert value.destination == "/trainer?handoff=handoff-1"


def test_interrupted_training_routes_to_recovery_without_refreezing_feedback():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=60,
        feedback_threshold=50,
        feedback_ready=True,
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "INTERRUPTED"},
    )
    assert value.state == TRAINING_IN_PROGRESS
    assert value.action_label == "Recover training"
    assert value.destination == "/trainer?handoff=handoff-1"


def test_completed_training_returns_to_human_loop_for_candidate_registration():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=50,
        feedback_threshold=50,
        pending_handoff={"handoff_id": "handoff-1", "trainer_run_status": "COMPLETED"},
    )
    assert value.state == TRAINING_IN_PROGRESS
    assert value.action == "register_candidate"
    assert value.action_label == "Return to Human Loop"
    assert value.destination == "/human-loop"


def test_candidate_outranks_pending_feedback():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=80,
        feedback_threshold=50,
        feedback_ready=True,
        candidate_model_id="v1-candidate",
    )
    assert value.state == CANDIDATE_READY
    assert value.action == "evaluate_candidate"
    assert value.destination == "/human-loop"


def test_evaluated_candidate_requires_human_decision():
    value = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        candidate_model_id="v1-candidate",
        candidate_evaluated=True,
        candidate_evaluation_passed=True,
    )
    assert value.state == DECISION_REQUIRED
    assert value.action == "decide_candidate"
    assert value.destination == "/human-loop"
    assert "passed" in value.description.lower()

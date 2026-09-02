from pathlib import Path

import pytest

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


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "gui" / "web" / "frontend" / "src"


@pytest.mark.parametrize(
    "kwargs,state,action,destination",
    [
        ({"human_loop_enabled": False, "active_model_id": None}, NOT_CONFIGURED, "configure_human_loop", "/human-loop"),
        ({"human_loop_enabled": True, "active_model_id": None}, NEEDS_BASELINE, "choose_baseline", "/trainer?purpose=baseline"),
        ({"human_loop_enabled": True, "active_model_id": "v0"}, READY_FOR_REVIEW, "start_review", "/annotate"),
        ({"human_loop_enabled": True, "active_model_id": "v0", "review_session_active": True}, REVIEW_IN_PROGRESS, "continue_review", "/annotate"),
        ({"human_loop_enabled": True, "active_model_id": "v0", "feedback_ready": True}, FEEDBACK_READY, "prepare_adaptation", "/human-loop"),
        ({"human_loop_enabled": True, "active_model_id": "v0", "pending_handoff": {"handoff_id": "h1", "trainer_run_status": "RUNNING"}}, TRAINING_IN_PROGRESS, "continue_candidate_training", "/trainer?handoff=h1"),
        ({"human_loop_enabled": True, "active_model_id": "v0", "candidate_model_id": "v1"}, CANDIDATE_READY, "evaluate_candidate", "/human-loop"),
        ({"human_loop_enabled": True, "active_model_id": "v0", "candidate_model_id": "v1", "candidate_evaluated": True, "candidate_evaluation_passed": True}, DECISION_REQUIRED, "decide_candidate", "/human-loop"),
    ],
)
def test_authoritative_workflow_state_action_matrix(kwargs, state, action, destination):
    decision = decide_workflow_state(**kwargs)
    assert decision.state == state
    assert decision.action == action
    assert decision.destination == destination
    assert decision.action_label.strip()


def test_partial_feedback_without_active_visit_is_still_review_in_progress():
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=3,
        feedback_threshold=10,
        review_session_active=False,
    )
    assert decision.state == REVIEW_IN_PROGRESS
    assert decision.action == "continue_review"


def test_candidate_precedence_over_handoff_and_review():
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        review_session_active=True,
        feedback_ready=True,
        pending_handoff={"trainer_run_status": "RUNNING"},
        candidate_model_id="v1",
    )
    assert decision.state == CANDIDATE_READY
    assert decision.action == "evaluate_candidate"


def test_handoff_precedence_over_feedback_and_review():
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        review_session_active=True,
        feedback_ready=True,
        pending_handoff={"handoff_id": "h1", "trainer_run_status": "RUNNING"},
    )
    assert decision.state == TRAINING_IN_PROGRESS
    assert decision.action == "continue_candidate_training"


def test_completed_handoff_routes_back_to_human_loop_registration():
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        pending_handoff={"handoff_id": "h1", "trainer_run_status": "COMPLETED"},
    )
    assert decision.state == TRAINING_IN_PROGRESS
    assert decision.action == "register_candidate"
    assert decision.destination == "/human-loop"


def test_failed_handoff_stays_recoverable_in_trainer():
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        pending_handoff={"handoff_id": "h1", "trainer_run_status": "FAILED"},
    )
    assert decision.state == TRAINING_IN_PROGRESS
    assert decision.action == "continue_candidate_training"
    assert decision.action_label == "Recover training"


def test_human_loop_workspace_never_mutates_global_annotator_dataset():
    source = (FRONTEND / "pages" / "HumanLoopWorkspacePage.tsx").read_text(encoding="utf-8")
    assert "api.loadDataset" not in source
    assert "await import('../api/client')" not in source
    assert "stored.source_dataset_path" not in source


def test_setup_resume_button_matches_active_workflow_context():
    source = (FRONTEND / "pages" / "SetupEntryPage.tsx").read_text(encoding="utf-8")
    assert "onClick={resumeActiveSession}" in source
    assert "Continue Human Loop review" in source
    assert "Resume annotation" in source
    resume = source[source.index("const resumeActiveSession"):source.index("const openAnnotateOrReview")]
    assert "if (!reviewInProgress)" in resume
    assert "enterAnnotator('standard')" in resume
    assert "await startHumanLoopReview()" in resume
    assert "enterAnnotator('human-loop')" in resume


def test_shared_workflow_review_actions_reestablish_session_and_active_model():
    source = (FRONTEND / "components" / "miirag" / "WorkflowStatusCard.tsx").read_text(encoding="utf-8")
    assert "workflow.action === 'start_review' || workflow.action === 'continue_review'" in source
    assert "/miirag/review-session/start" in source
    assert "await ensureActiveMiiragModelLoaded()" in source
    assert "navigate('/annotate')" in source


def test_workflow_polling_is_visibility_aware_single_flight_and_not_duplicated_on_setup():
    card = (FRONTEND / "components" / "miirag" / "WorkflowStatusCard.tsx").read_text(encoding="utf-8")
    setup = (FRONTEND / "pages" / "SetupEntryPage.tsx").read_text(encoding="utf-8")
    workspace = (FRONTEND / "pages" / "HumanLoopWorkspacePage.tsx").read_text(encoding="utf-8")

    assert "refreshInFlight" in card
    assert "document.visibilityState === 'visible'" in card
    assert "pollIntervalMs = 12000" in card
    assert "pollIntervalMs={0}" in setup
    assert "document.visibilityState !== 'visible'" in setup
    assert "fetchInFlight" in workspace
    assert "runningJob ? 2500 : 15000" in workspace
    assert "document.visibilityState === 'visible'" in workspace


def test_candidate_buttons_match_decision_rules():
    source = (FRONTEND / "pages" / "HumanLoopWorkspacePage.tsx").read_text(encoding="utf-8")
    assert "candidate && !evaluation" in source
    assert "Evaluate candidate" in source
    assert "Reject candidate / keep current" in source
    assert "evaluation.passed && <button" in source
    assert "Promote candidate" in source
    assert "Preview in Annotator" in source
    assert "if (!candidate || !evaluation?.passed" in source


def test_dataset_switch_matrix_preserves_multi_dataset_campaigns():
    setup = (FRONTEND / "pages" / "SetupEntryPage.tsx").read_text(encoding="utf-8")
    lock_block = setup[setup.index("const lifecycleLocksDataset"):setup.index("const annotationSafetyLocksDataset")]
    assert "REVIEW_IN_PROGRESS" not in lock_block
    for state in ("FEEDBACK_READY", "TRAINING_IN_PROGRESS", "CANDIDATE_READY", "DECISION_REQUIRED"):
        assert state in lock_block
    assert "datasetSwitchBlocked" in setup
    assert "dirty || saving || Boolean(preview)" in setup


def test_active_cycle_locks_policy_and_lineage_mutation():
    workspace = (FRONTEND / "pages" / "HumanLoopWorkspacePage.tsx").read_text(encoding="utf-8")
    for state in ("REVIEW_IN_PROGRESS", "FEEDBACK_READY", "TRAINING_IN_PROGRESS", "CANDIDATE_READY", "DECISION_REQUIRED"):
        assert state in workspace
    assert "policyLocked" in workspace
    assert "lineageMutationLocked" in workspace

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "gui" / "web" / "frontend" / "src"


def read(relative: str) -> str:
    return (FRONTEND / relative).read_text(encoding="utf-8")


def test_setup_distinguishes_loaded_dataset_from_active_annotation_session():
    source = read("pages/SetupEntryPage.tsx")
    assert "session?.lastImageId != null" in source
    assert "hasActiveAnnotationSession &&" in source
    assert "Resume annotation" in source


def test_setup_locks_dataset_switch_during_unsafe_or_active_human_loop_work():
    source = read("pages/SetupEntryPage.tsx")
    for state in (
        "REVIEW_IN_PROGRESS",
        "FEEDBACK_READY",
        "TRAINING_IN_PROGRESS",
        "CANDIDATE_READY",
        "DECISION_REQUIRED",
    ):
        assert state in source
    assert "annotationSafetyLocksDataset" in source
    assert "disabled={datasetSwitchBlocked || reviewStarting || detaching}" in source


def test_setup_exposes_safe_dataset_detach_without_deleting_evidence():
    source = read("pages/SetupEntryPage.tsx")
    persistence = read("lib/sessionPersistence.ts")
    assert "Detach dataset" in source
    assert "/dataset/detach" in source
    assert "cancel_human_loop_review: true" in source
    assert "clearWebSession()" in source
    assert "window.location.assign('/setup')" in source
    assert "will NOT be deleted" in source
    assert "function clearWebSession" in persistence


def test_setup_uses_contextual_workspace_actions_without_parallel_human_loop_card():
    source = read("pages/SetupEntryPage.tsx")
    assert "Continue reviewing" in source
    assert "Configure Human Loop" in source
    assert "Continue Human Loop" in source
    assert "Standard annotation" in source
    assert "Annotation with Human Loop" in source
    assert "Improve with Human Loop" not in source
    assert "workflow?.human_loop_enabled &&" in source
    assert "trainerDestination" in source


def test_trainer_has_manual_and_automatic_backend_resync():
    trainer = read("pages/TrainerPageV2.tsx")
    policy = read("api/installTrainerHttpPolicy.ts")
    helper = read("lib/trainerSync.ts")
    local = read("components/trainer/LocalTrainingPanel.tsx")
    assert "Sync with backend" in trainer
    assert "requestTrainerResync('manual')" in trainer
    assert "requestTrainerResync('backend-reconnected')" in policy
    assert "backendConnectivityLost" in policy
    assert "trainer-backend-resync" in helper
    assert "TRAINER_RESYNC_EVENT" in local
    assert "refreshRunState" in local


def test_trainer_prevents_parallel_training_and_invalid_results_actions():
    trainer = read("pages/TrainerPageV2.tsx")
    local = read("components/trainer/LocalTrainingPanel.tsx")
    assert "activeRuns > 0" in trainer
    assert "startBlocked" in trainer
    assert "hasVerifiedResults = isModel && run.checkpoint_state === 'verified'" in trainer
    assert "otherActiveRun" in local
    assert "disabled={!preflight.can_start_training || startBlocked || busy}" in local


def test_human_loop_v1_cannot_be_faked_from_query_or_arbitrary_snapshot():
    trainer = read("pages/TrainerPageV2.tsx")
    snapshots = read("components/trainer/SnapshotWorkspace.tsx")
    assert "requestedPurpose === 'baseline' || requestedPurpose === 'experiment'" in trainer
    assert "requestedPurpose === 'miirag-v1'" not in trainer
    assert "type ReusedTrainingPurpose = 'baseline' | 'experiment'" in snapshots
    assert "Human Loop V1 is intentionally unavailable here" in snapshots


def test_human_loop_handoff_shows_only_the_locked_candidate_purpose():
    source = read("pages/TrainerPageV2.tsx")
    assert "const options = lockedPurpose ? [lockedPurpose]" in source
    assert "Return to Human Loop" in source
    assert "Baseline and Experiment are intentionally unavailable here" in source


def test_recovery_is_disabled_before_click_when_annotation_state_is_unsafe():
    source = read("components/trainer/TrainingRecoveryPanel.tsx")
    assert "const safetyBlocked = dirty || saving || Boolean(preview)" in source
    assert "disabled={busy || safetyBlocked}" in source
    assert "Save or cancel annotation edits and previews before restarting training." in source


def test_human_loop_policy_is_locked_once_a_cycle_is_underway():
    source = read("pages/HumanLoopWorkspacePage.tsx")
    assert "LOCKED_CYCLE_STATES" in source
    assert "const policyLocked" in source
    assert "<fieldset disabled={policyLocked || busy}" in source
    assert "disabled={!settingsDirty || busy || policyLocked || !policyValid}" in source


def test_candidate_actions_follow_evaluation_state():
    source = read("pages/HumanLoopWorkspacePage.tsx")
    assert "Reject candidate / keep current" in source
    assert "Preview in Annotator" in source
    assert "evaluation.passed && <button className=\"btn-primary\"" in source
    assert "Keep current model / reject candidate" in source


def test_lineage_rollback_is_locked_during_active_cycle_and_trainer_link_targets_run():
    source = read("pages/HumanLoopWorkspacePage.tsx")
    wrapper = read("pages/TrainerPageV2Scrollable.tsx")
    assert "lineageMutationLocked" in source
    assert "disabled={busy || lineageMutationLocked}" in source
    assert "/trainer?run=" in source
    assert "useLocation" in wrapper
    assert "directRunIdFromSearch(location.search)" in wrapper
    assert "[location.search]" in wrapper
    assert "TrainingResultsWorkspace runId={directRunId}" in wrapper
    assert "onClose={() => navigate('/trainer')}" in wrapper


def test_empty_recovery_workspace_is_not_advertised():
    wrapper = read("pages/TrainerPageV2Scrollable.tsx")
    assert "hasRecoveryData" in wrapper
    assert "!humanLoopHandoff && hasRecoveryData" in wrapper

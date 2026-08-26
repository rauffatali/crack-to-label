from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gui" / "web" / "frontend" / "src"


def _text(relative: str) -> str:
    return (SRC / relative).read_text(encoding="utf-8")


def test_root_entry_prefers_setup_unless_annotation_session_exists():
    app = _text("App.tsx")
    assert "images.length > 0 ? '/annotate' : '/setup'" in app
    assert "Setup is the normal project entry" in app


def test_setup_hub_keeps_one_annotator_and_two_top_level_paths():
    page = _text("pages/SetupEntryPage.tsx")
    assert "Resume annotation" in page
    assert "Annotate or review" in page
    assert "Train a model" in page
    assert "Standard annotation" in page
    assert "Annotation with Human Loop" in page
    assert "Human Loop is a review mode around the existing Annotator" in page
    assert "Improve with Human Loop" not in page
    assert "navigate('/annotate')" in page
    assert "trainerDestination" in page
    assert "navigate(trainerDestination)" in page
    assert "workflow?.state === 'TRAINING_IN_PROGRESS'" in page
    assert "navigate('/human-loop')" in page
    assert "WorkflowStatusCard" in page


def test_human_loop_configuration_requires_loaded_setup_dataset():
    page = _text("pages/HumanLoopEntryPage.tsx")
    assert "if (!workflow?.dataset_loaded)" in page
    assert "Human Loop never owns a second dataset selector" in page
    assert "navigate('/setup')" in page


def test_human_loop_initializer_keeps_training_controls_out_of_human_loop():
    page = _text("pages/HumanLoopEntryPage.tsx")
    assert "Feedback target" in page
    assert "Use an existing trained model" in page
    assert "Train a new baseline first" in page
    assert "eligible_outcomes: ['accepted', 'corrected', 'redrawn']" in page
    assert "manual_promotion: true" in page
    assert "epochs" not in page
    assert "batch_size" not in page
    assert "image_size" not in page


def test_enabled_human_loop_routes_to_authoritative_workspace_not_legacy_page():
    page = _text("pages/HumanLoopEntryPage.tsx")
    assert "HumanLoopWorkspacePage" in page
    assert "if (workflow.human_loop_enabled) return <HumanLoopWorkspacePage />" in page
    assert "MiiragPage" not in page


def test_human_loop_restores_pending_trainer_handoff_from_durable_workflow_state():
    page = _text("pages/HumanLoopEntryPage.tsx")
    assert "pending_handoff?: MiiragAdaptationHandoff | null" in page
    assert "synchronizeDurableHandoff(next)" in page
    assert "window.sessionStorage.setItem(HANDOFF_STORAGE_KEY" in page
    assert "workflow.state !== 'TRAINING_IN_PROGRESS'" in page
    assert "window.sessionStorage.removeItem(HANDOFF_STORAGE_KEY)" in page


def test_human_loop_has_canonical_route_with_legacy_alias():
    app = _text("App.tsx")
    assert 'path="/human-loop"' in app
    assert 'path="/miirag" element={<Navigate to="/human-loop" replace />}' in app


def test_workflow_surfaces_do_not_add_full_viewport_scroll_hacks():
    setup = _text("pages/SetupEntryPage.tsx")
    human = _text("pages/HumanLoopEntryPage.tsx")
    workspace = _text("pages/HumanLoopWorkspacePage.tsx")
    for text in (setup, human, workspace):
        assert "100vh" not in text
        assert "h-screen" not in text

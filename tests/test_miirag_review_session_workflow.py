from pathlib import Path

from core.miirag.review_session import (
    complete_review_session,
    load_active_review_session,
    start_review_session,
)
from core.miirag.workflow_state import REVIEW_IN_PROGRESS, decide_workflow_state


def test_review_session_is_idempotent_and_dataset_scoped(tmp_path: Path):
    workspace = tmp_path / "output" / "miirag"
    first = start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v0",
        feedback_target=50,
        starting_feedback_count=0,
    )
    second = start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v0",
        feedback_target=50,
        starting_feedback_count=0,
    )
    assert first["review_session_id"] == second["review_session_id"]
    assert load_active_review_session(workspace) == first


def test_review_session_marks_workflow_active_before_first_feedback(tmp_path: Path):
    workspace = tmp_path / "output" / "miirag"
    start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v0",
        feedback_target=50,
        starting_feedback_count=0,
    )
    decision = decide_workflow_state(
        human_loop_enabled=True,
        active_model_id="v0",
        feedback_eligible=0,
        feedback_threshold=50,
        review_session_active=True,
    )
    assert decision.state == REVIEW_IN_PROGRESS
    assert decision.destination == "/annotate"


def test_model_change_archives_previous_review_session(tmp_path: Path):
    workspace = tmp_path / "output" / "miirag"
    first = start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v0",
        feedback_target=50,
        starting_feedback_count=0,
    )
    second = start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v1",
        feedback_target=50,
        starting_feedback_count=0,
    )
    assert first["review_session_id"] != second["review_session_id"]
    assert (workspace / "review_sessions" / f"{first['review_session_id']}.json").is_file()
    assert load_active_review_session(workspace)["model_version"] == "v1"


def test_review_session_can_be_completed_explicitly(tmp_path: Path):
    workspace = tmp_path / "output" / "miirag"
    started = start_review_session(
        workspace,
        dataset_path=tmp_path,
        model_version="v0",
        feedback_target=50,
        starting_feedback_count=3,
    )
    completed = complete_review_session(workspace, reason="feedback-batch-frozen")
    assert completed is not None
    assert completed["review_session_id"] == started["review_session_id"]
    assert completed["status"] == "completed"
    assert load_active_review_session(workspace) is None


def test_frontend_starts_review_session_before_opening_annotator():
    root = Path(__file__).resolve().parents[1]
    card = (root / "gui" / "web" / "frontend" / "src" / "components" / "miirag" / "WorkflowStatusCard.tsx").read_text(encoding="utf-8")
    assert "/miirag/review-session/start" in card
    assert "await refresh()" in card
    assert "navigate('/annotate')" in card


def test_annotator_capture_inherits_review_session_without_ui_contract_change():
    root = Path(__file__).resolve().parents[1]
    capture = (root / "gui" / "web" / "backend" / "miirag_capture.py").read_text(encoding="utf-8")
    annotator = (root / "gui" / "web" / "frontend" / "src" / "pages" / "AnnotatorPage.tsx").read_text(encoding="utf-8")
    assert "load_active_review_session" in capture
    assert '"review_session_id": review_session_id' in capture
    assert "review_session_id" not in annotator


def test_feedback_handoff_closes_review_only_after_handoff_is_durable():
    root = Path(__file__).resolve().parents[1]
    bridge = (root / "gui" / "web" / "backend" / "api" / "miirag_trainer_bridge.py").read_text(encoding="utf-8")
    persist = bridge.index("temporary.replace(path)", bridge.index("def prepare_trainer_adaptation"))
    close = bridge.index('complete_review_session(service.root, reason="feedback-batch-frozen")')
    assert close > persist

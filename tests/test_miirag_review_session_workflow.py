from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event, Thread

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.domain import HumanLoopConfig
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.review_session import (
    complete_review_session,
    load_active_review_session,
    start_review_session,
)
from core.miirag.service import HumanLoopService
from core.miirag.workflow_state import REVIEW_IN_PROGRESS, decide_workflow_state
from gui.web.backend.api import miirag_review_session as review_api
from gui.web.backend.api import miirag_session_control as control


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


def test_start_review_repairs_stale_campaign_after_out_of_band_model_switch(tmp_path: Path, monkeypatch):
    workspace = tmp_path / "output" / "miirag"
    service = HumanLoopService(workspace)
    service.save_config(HumanLoopConfig(enabled=True, threshold=5, minimum_corrected=0))
    checkpoint = tmp_path / "active.pt"
    checkpoint.write_bytes(b"active")
    service.model_registry.register(
        ModelVersionEntry(
            version_id="new-active-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(checkpoint),
            parent_version=None,
            created_at=datetime.now(timezone.utc),
            status=ModelVersionStatus.ACTIVE,
        )
    )
    store = ReviewCampaignStore(workspace)
    stale = store.start(
        model_version="old-manual-v0",
        model_family="yolo-segmentation",
        feedback_target=5,
        minimum_corrected=0,
        eligible_outcomes=("accepted", "corrected", "redrawn"),
        class_names=("crack",),
        dataset_path=tmp_path,
        annotation_format="polygon",
    )
    start_review_session(
        workspace,
        dataset_path=tmp_path,
        dataset_id=stale.datasets[0].dataset_id,
        campaign_id=stale.campaign_id,
        model_version="old-manual-v0",
        feedback_target=5,
        starting_feedback_count=0,
    )
    monkeypatch.setattr(
        review_api,
        "_context",
        lambda: (tmp_path, ("crack",), service, store),
    )

    started = review_api.start_current_review_session(
        review_api.StartReviewSessionRequest(expected_dataset_path=str(tmp_path))
    )

    fresh = store.active()
    assert fresh is not None
    assert fresh.campaign_id != stale.campaign_id
    assert fresh.model_version == "new-active-v0"
    assert started["model_version"] == "new-active-v0"
    assert started["campaign_id"] == fresh.campaign_id
    archived = json.loads((workspace / "campaigns" / f"{stale.campaign_id}.json").read_text(encoding="utf-8"))
    assert archived["status"] == "completed"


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


def test_review_start_and_cancellation_are_serialized(tmp_path: Path, monkeypatch):
    """Cancellation cannot archive a campaign before its review session is durable."""

    workspace = tmp_path / "output" / "miirag"
    service = HumanLoopService(workspace)
    service.save_config(HumanLoopConfig(enabled=True, threshold=5, minimum_corrected=0))
    checkpoint = tmp_path / "active.pt"
    checkpoint.write_bytes(b"active")
    service.model_registry.register(
        ModelVersionEntry(
            version_id="active-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(checkpoint),
            parent_version=None,
            created_at=datetime.now(timezone.utc),
            status=ModelVersionStatus.ACTIVE,
        )
    )
    store = ReviewCampaignStore(workspace)
    monkeypatch.setattr(review_api, "_context", lambda: (tmp_path, ("crack",), service, store))

    entered_session_write = Event()
    release_session_write = Event()
    original_start = review_api.start_review_session

    def paused_start(*args, **kwargs):
        entered_session_write.set()
        assert release_session_write.wait(timeout=2)
        return original_start(*args, **kwargs)

    monkeypatch.setattr(review_api, "start_review_session", paused_start)
    start_errors: list[Exception] = []
    cancel_errors: list[Exception] = []
    cancelled: list[dict] = []
    cancellation_finished = Event()

    def start_review():
        try:
            review_api.start_current_review_session()
        except Exception as exc:  # pragma: no cover - asserted below
            start_errors.append(exc)

    def cancel_review():
        try:
            cancelled.append(control._cancel_review_state(reason="manual", root=workspace))
        except Exception as exc:  # pragma: no cover - asserted below
            cancel_errors.append(exc)
        finally:
            cancellation_finished.set()

    starter = Thread(target=start_review)
    starter.start()
    assert entered_session_write.wait(timeout=2)

    canceller = Thread(target=cancel_review)
    canceller.start()
    assert not cancellation_finished.wait(timeout=0.1)

    release_session_write.set()
    starter.join(timeout=2)
    canceller.join(timeout=2)

    assert not starter.is_alive()
    assert not canceller.is_alive()
    assert start_errors == []
    assert cancel_errors == []
    assert cancelled and cancelled[0]["cancelled"] is True
    assert store.active() is None
    assert load_active_review_session(workspace) is None

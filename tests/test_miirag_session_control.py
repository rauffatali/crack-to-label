from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.miirag import project_config
from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.review_session import load_active_review_session, start_review_session
from gui.web.backend.api import miirag_session_control as control


def _start_review(root: Path, dataset: Path):
    dataset.mkdir(parents=True, exist_ok=True)
    store = ReviewCampaignStore(root)
    campaign = store.start(
        model_version="V0",
        model_family="yolo-segmentation",
        feedback_target=5,
        class_names=["crack"],
        dataset_path=dataset,
        task="segmentation",
        annotation_format="polygon",
    )
    session = start_review_session(
        root,
        dataset_path=dataset,
        model_version="V0",
        feedback_target=5,
        starting_feedback_count=0,
        campaign_id=campaign.campaign_id,
        dataset_id=campaign.datasets[0].dataset_id,
    )
    return store, campaign, session


def _isolate_local_config(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / ".miirag" / "local.yaml"
    monkeypatch.setattr(control, "DEFAULT_LOCAL_CONFIG", path)
    monkeypatch.setattr(project_config, "DEFAULT_LOCAL_CONFIG", path)
    return path


def test_cancel_review_closes_session_and_campaign_but_preserves_audit(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session = _start_review(root, dataset)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))

    result = control.cancel_human_loop_review(control.CancelReviewPayload(reason="manual reset"))

    assert result["cancelled"] is True
    assert result["review_session_cancelled"] is True
    assert result["campaign_cancelled"] is True
    assert result["review_session_id"] == session["review_session_id"]
    assert result["campaign_id"] == campaign.campaign_id
    assert load_active_review_session(root) is None
    assert store.active() is None
    assert (root / "review_sessions" / f"{session['review_session_id']}.json").is_file()
    assert (root / "campaigns" / f"{campaign.campaign_id}.json").is_file()
    audit = root / "campaign_cancellations" / f"{campaign.campaign_id}.json"
    assert audit.is_file()
    text = audit.read_text(encoding="utf-8")
    assert "manual reset" in text
    assert "V0" in text


def test_cancel_review_is_idempotent_when_nothing_is_active(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))

    first = control.cancel_human_loop_review(control.CancelReviewPayload(reason="nothing to close"))
    second = control.cancel_human_loop_review(control.CancelReviewPayload(reason="still nothing"))

    assert first["cancelled"] is False
    assert second["cancelled"] is False


def test_cancel_review_rolls_back_when_session_completion_fails(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session = _start_review(root, dataset)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "complete_review_session", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("session archive failed")))

    with pytest.raises(HTTPException) as caught:
        control.cancel_human_loop_review(control.CancelReviewPayload(reason="failure injection"))

    assert caught.value.status_code == 500
    assert load_active_review_session(root)["review_session_id"] == session["review_session_id"]
    assert store.active().campaign_id == campaign.campaign_id
    assert not (root / "review_sessions" / f"{session['review_session_id']}.json").exists()
    assert not (root / "campaigns" / f"{campaign.campaign_id}.json").exists()
    assert not (root / "campaign_cancellations" / f"{campaign.campaign_id}.json").exists()


def test_cancel_review_rolls_back_when_campaign_completion_fails(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session = _start_review(root, dataset)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))

    def fail_campaign(_self, _campaign_id):
        raise ValueError("campaign archive failed")

    monkeypatch.setattr(ReviewCampaignStore, "complete", fail_campaign)

    with pytest.raises(HTTPException) as caught:
        control.cancel_human_loop_review(control.CancelReviewPayload(reason="failure injection"))

    assert caught.value.status_code == 409
    assert load_active_review_session(root)["review_session_id"] == session["review_session_id"]
    assert store.active().campaign_id == campaign.campaign_id
    assert not (root / "review_sessions" / f"{session['review_session_id']}.json").exists()
    assert not (root / "campaigns" / f"{campaign.campaign_id}.json").exists()
    assert not (root / "campaign_cancellations" / f"{campaign.campaign_id}.json").exists()


def test_cancel_review_rolls_back_when_audit_write_fails(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session = _start_review(root, dataset)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(
        control,
        "_write_cancellation_audit",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("audit write failed")),
    )

    with pytest.raises(HTTPException) as caught:
        control.cancel_human_loop_review(control.CancelReviewPayload(reason="failure injection"))

    assert caught.value.status_code == 500
    assert load_active_review_session(root)["review_session_id"] == session["review_session_id"]
    assert store.active().campaign_id == campaign.campaign_id
    assert not (root / "review_sessions" / f"{session['review_session_id']}.json").exists()
    assert not (root / "campaigns" / f"{campaign.campaign_id}.json").exists()
    assert not (root / "campaign_cancellations" / f"{campaign.campaign_id}.json").exists()


class _FakeSession:
    def __init__(self, dataset: Path):
        self.dataset_path = dataset
        self.labels = ["crack"]
        self.reset_called = False

    def reset(self):
        self.reset_called = True
        self.dataset_path = None


class _FailingSession(_FakeSession):
    def reset(self):
        self.reset_called = True
        raise RuntimeError("reset failed")


def test_detach_clears_live_session_and_machine_local_dataset_binding(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _FakeSession(dataset)
    writes = []
    _isolate_local_config(tmp_path, monkeypatch)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "READY_FOR_REVIEW",
        "review_session": None,
        "campaign_id": None,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})
    monkeypatch.setattr(control, "update_local_config", lambda patch: writes.append(patch) or patch)

    result = control.detach_dataset(control.DetachDatasetPayload())

    assert result["detached"] is True
    assert result["previous_dataset_path"] == str(dataset)
    assert session.reset_called is True
    assert session.dataset_path is None
    assert writes == [{"dataset": {"path": ""}}]


def test_detach_can_cancel_active_review_after_reset_commits(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, _session_record = _start_review(root, dataset)
    session = _FakeSession(dataset)
    writes = []
    _isolate_local_config(tmp_path, monkeypatch)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": {"review_session_id": "active"},
        "campaign_id": campaign.campaign_id,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})
    monkeypatch.setattr(control, "update_local_config", lambda patch: writes.append(patch) or patch)

    result = control.detach_dataset(control.DetachDatasetPayload(
        cancel_human_loop_review=True,
        reason="detach from setup",
    ))

    assert result["detached"] is True
    assert result["human_loop_cancellation"]["cancelled"] is True
    assert store.active() is None
    assert load_active_review_session(root) is None
    assert session.reset_called is True
    assert writes == [{"dataset": {"path": ""}}]


def test_detach_config_failure_does_not_cancel_active_review(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session_record = _start_review(root, dataset)
    session = _FakeSession(dataset)
    _isolate_local_config(tmp_path, monkeypatch)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": session_record,
        "campaign_id": campaign.campaign_id,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})

    def fail_write(_patch):
        raise OSError("read only")

    monkeypatch.setattr(control, "update_local_config", fail_write)

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 500
    assert session.reset_called is False
    assert store.active() is not None
    assert store.active().campaign_id == campaign.campaign_id
    assert load_active_review_session(root) is not None
    assert not (root / "campaign_cancellations" / f"{campaign.campaign_id}.json").exists()


def test_detach_reset_failure_restores_raw_local_config_and_does_not_cancel_review(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    store, campaign, session_record = _start_review(root, dataset)
    session = _FailingSession(dataset)
    local_config = _isolate_local_config(tmp_path, monkeypatch)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": session_record,
        "campaign_id": campaign.campaign_id,
    })
    # Simulates a path inherited from shared project config while local.yaml has
    # no dataset.path override at all.
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 500
    assert "Unable to clear the live dataset session" in str(caught.value.detail)
    assert session.reset_called is True
    assert not local_config.exists()
    assert store.active() is not None
    assert store.active().campaign_id == campaign.campaign_id
    assert load_active_review_session(root) is not None
    assert not (root / "campaign_cancellations" / f"{campaign.campaign_id}.json").exists()


def test_detach_reset_failure_restores_existing_local_file_byte_for_byte(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _FailingSession(dataset)
    local_config = _isolate_local_config(tmp_path, monkeypatch)
    local_config.parent.mkdir(parents=True)
    original = b"dataset:\n  profile: custom\nother:\n  keep: true\n"
    local_config.write_bytes(original)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "READY_FOR_REVIEW",
        "review_session": None,
        "campaign_id": None,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})

    with pytest.raises(HTTPException):
        control.detach_dataset(control.DetachDatasetPayload())

    assert local_config.read_bytes() == original


def test_detach_cancellation_failure_restores_live_session_and_local_binding(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    _store, campaign, session_record = _start_review(root, dataset)
    session = _FakeSession(dataset)
    local_config = _isolate_local_config(tmp_path, monkeypatch)
    local_config.parent.mkdir(parents=True)
    original = b"dataset:\n  path: C:/original\n  profile: custom\n"
    local_config.write_bytes(original)
    restored = []

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": session_record,
        "campaign_id": campaign.campaign_id,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})
    monkeypatch.setattr(
        control,
        "_cancel_review_state",
        lambda **_kwargs: (_ for _ in ()).throw(HTTPException(status_code=500, detail="audit failed")),
    )
    monkeypatch.setattr(
        control,
        "_restore_live_dataset_session",
        lambda path, labels: restored.append((Path(path), list(labels))),
    )

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 500
    assert str(caught.value.detail) == "audit failed"
    assert session.reset_called is True
    assert local_config.read_bytes() == original
    assert restored == [(dataset, ["crack"])]


def test_detach_cancellation_failure_reports_incomplete_live_session_rollback(tmp_path, monkeypatch):
    root = tmp_path / "miirag"
    dataset = tmp_path / "dataset"
    _store, campaign, session_record = _start_review(root, dataset)
    session = _FakeSession(dataset)
    _isolate_local_config(tmp_path, monkeypatch)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: SimpleNamespace(root=root))
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": session_record,
        "campaign_id": campaign.campaign_id,
    })
    monkeypatch.setattr(control, "resolve_project_config", lambda: {"dataset": {"path": str(dataset)}})
    monkeypatch.setattr(
        control,
        "_cancel_review_state",
        lambda **_kwargs: (_ for _ in ()).throw(HTTPException(status_code=500, detail="audit failed")),
    )
    monkeypatch.setattr(
        control,
        "_restore_live_dataset_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("reload failed")),
    )

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 500
    assert "Detach rollback was incomplete" in str(caught.value.detail)
    assert "live dataset session: reload failed" in str(caught.value.detail)


def test_detach_refuses_live_candidate_or_training_cycle(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _FakeSession(dataset)
    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "TRAINING_IN_PROGRESS",
        "review_session": None,
        "campaign_id": "campaign-1",
    })

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 409
    assert "Cancel the current frozen Trainer/candidate cycle" in str(caught.value.detail)
    assert session.reset_called is False


def test_detach_refuses_active_review_without_explicit_atomic_cancel(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _FakeSession(dataset)
    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "review_session": {"review_session_id": "review-1"},
        "campaign_id": "campaign-1",
    })

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=False))

    assert caught.value.status_code == 409
    assert "cancel" in str(caught.value.detail).lower()
    assert session.reset_called is False


def test_detach_refuses_environment_dataset_override(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _FakeSession(dataset)
    monkeypatch.setenv("MIIRAG_DATASET", str(dataset))
    monkeypatch.setattr(control, "get_session", lambda: session)

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload())

    assert caught.value.status_code == 409
    assert "MIIRAG_DATASET" in str(caught.value.detail)
    assert session.reset_called is False

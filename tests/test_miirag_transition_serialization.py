from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.miirag import project_adaptation
from core.miirag.store import FrozenFeedbackBatch
from gui.web.backend.api import miirag_session_control as control


def test_recoverable_batch_excludes_cancelled_campaign() -> None:
    """A durable frozen batch from cancelled work must never be recovered."""

    cancelled = FrozenFeedbackBatch(
        batch_id="batch-cancelled",
        model_version="V0",
        created_at=datetime.now(timezone.utc),
        feedback_session_ids=("feedback-1",),
        threshold=1,
        corrected_records=0,
        campaign_id="campaign-cancelled",
    )
    valid = FrozenFeedbackBatch(
        batch_id="batch-valid",
        model_version="V0",
        created_at=datetime.now(timezone.utc),
        feedback_session_ids=("feedback-2",),
        threshold=1,
        corrected_records=0,
        campaign_id="campaign-valid",
    )
    feedback_store = SimpleNamespace(
        frozen_batches=lambda _model: [cancelled, valid],
        _cancelled_campaign_ids=lambda: {"campaign-cancelled"},
    )
    model_registry = SimpleNamespace(versions=lambda: [])
    service = SimpleNamespace(feedback_store=feedback_store, model_registry=model_registry)

    recovered = project_adaptation._recoverable_batch(service, "V0")

    assert recovered is valid


def test_prepare_holds_workspace_transition_lock_for_full_implementation(tmp_path, monkeypatch) -> None:
    """Adaptation implementation executes while the canonical workspace lock is held."""

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    workspace = dataset / "output" / "miirag"
    lock_state = {"active": False, "root": None}
    sentinel = object()

    @contextmanager
    def fake_lock(root):
        lock_state["root"] = Path(root)
        lock_state["active"] = True
        try:
            yield
        finally:
            lock_state["active"] = False

    def fake_locked(_config, **_kwargs):
        assert lock_state["active"] is True
        assert lock_state["root"] == workspace
        return sentinel

    monkeypatch.setattr(project_adaptation, "shared_workspace_lock", fake_lock)
    monkeypatch.setattr(project_adaptation, "_prepare_configured_adaptation_locked", fake_locked)

    result = project_adaptation.prepare_configured_adaptation({"dataset": {"path": str(dataset)}})

    assert result is sentinel
    assert lock_state["active"] is False


def test_detach_rechecks_durable_facts_inside_workspace_transition_lock(tmp_path, monkeypatch) -> None:
    """Detach cannot observe a pre-lock workflow snapshot while preparation races it."""

    workspace = tmp_path / "dataset" / "output" / "miirag"
    workspace.mkdir(parents=True)
    lock_state = {"active": False}
    service = SimpleNamespace(root=workspace)

    @contextmanager
    def fake_lock(root):
        assert Path(root) == workspace
        lock_state["active"] = True
        try:
            yield
        finally:
            lock_state["active"] = False

    def guarded_workflow():
        assert lock_state["active"] is True
        return {
            "state": "NOT_CONFIGURED",
            "pending_handoff": {"handoff_id": "handoff-racing"},
            "candidate_model_id": None,
            "review_session": None,
            "campaign_id": None,
        }

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "experiment_service", lambda: service)
    monkeypatch.setattr(control, "shared_workspace_lock", fake_lock)
    monkeypatch.setattr(control, "get_workflow_state", guarded_workflow)

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload())

    assert caught.value.status_code == 409
    assert lock_state["active"] is False

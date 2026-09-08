from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.proposals import AnnotationSnapshot, PendingProposal, PendingProposalStore
from core.miirag.review_session import load_active_review_session, start_review_session
from gui.web.backend.api import miirag_session_control as control


class _Session:
    def __init__(self, dataset: Path) -> None:
        self.dataset_path = dataset
        self.labels = ["crack"]
        self.reset_called = False

    def reset(self) -> None:
        self.reset_called = True
        self.dataset_path = None


def _proposal(image_id: str = "image-1.jpg") -> PendingProposal:
    return PendingProposal.create(
        image_id=image_id,
        model_version="V0",
        created_at=datetime.now(timezone.utc),
        before_annotation=AnnotationSnapshot(),
        initial_proposal=AnnotationSnapshot.from_geometry(
            polygons=[[(0.1, 0.1), (0.2, 0.1), (0.15, 0.2)]],
            polygon_labels=["crack"],
        ),
    )


def _setup(tmp_path: Path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    workspace = dataset / "output" / "miirag"
    workspace.mkdir(parents=True)
    service = SimpleNamespace(root=workspace)
    session = _Session(dataset)
    local_config = tmp_path / ".miirag" / "local.yaml"

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "DEFAULT_LOCAL_CONFIG", local_config)
    monkeypatch.setattr(control, "experiment_service", lambda: service)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(control, "_resolved_configured_dataset", lambda: str(dataset))
    monkeypatch.setattr(control, "update_local_config", lambda _patch: None)
    return dataset, workspace, service, session


def _start_review(workspace: Path, dataset: Path):
    store = ReviewCampaignStore(workspace)
    campaign = store.start(
        model_version="V0",
        model_family="yolo-segmentation",
        feedback_target=5,
        class_names=["crack"],
        dataset_path=dataset,
        task="segmentation",
        annotation_format="polygon",
    )
    review = start_review_session(
        workspace,
        dataset_path=dataset,
        model_version="V0",
        feedback_target=5,
        starting_feedback_count=0,
        campaign_id=campaign.campaign_id,
        dataset_id=campaign.datasets[0].dataset_id,
    )
    return store, campaign, review


def test_cancel_review_clears_unresolved_pending_proposals(tmp_path, monkeypatch) -> None:
    """Cancelled review proposals must not leak into a later campaign on the same image."""

    dataset, workspace, _service, _session = _setup(tmp_path, monkeypatch)
    campaign_store, campaign, review = _start_review(workspace, dataset)
    proposal_store = PendingProposalStore(workspace / "proposals")
    proposal = _proposal()
    proposal_store.put(proposal)

    result = control.cancel_human_loop_review(control.CancelReviewPayload(reason="restart review"))

    assert result["cancelled"] is True
    assert result["review_session_id"] == review["review_session_id"]
    assert result["campaign_id"] == campaign.campaign_id
    assert result["pending_proposals_cleared"] == 1
    assert campaign_store.active() is None
    assert load_active_review_session(workspace) is None
    assert proposal_store.get(proposal.image_id) is None


def test_cancel_review_restores_proposals_and_review_state_if_cleanup_fails(tmp_path, monkeypatch) -> None:
    """Proposal cleanup is inside the same rollback boundary as campaign/session cancellation."""

    dataset, workspace, _service, _session = _setup(tmp_path, monkeypatch)
    campaign_store, campaign, review = _start_review(workspace, dataset)
    proposal_store = PendingProposalStore(workspace / "proposals")
    proposal = _proposal()
    proposal_store.put(proposal)
    original = proposal_store.path.read_bytes()

    def fail_after_delete(self) -> int:
        self.path.unlink(missing_ok=True)
        raise OSError("proposal cleanup failed")

    monkeypatch.setattr(PendingProposalStore, "clear", fail_after_delete)

    with pytest.raises(HTTPException) as caught:
        control.cancel_human_loop_review(control.CancelReviewPayload(reason="restart review"))

    assert caught.value.status_code == 500
    assert "Unable to cancel the Human Loop review safely" in str(caught.value.detail)
    assert campaign_store.active().campaign_id == campaign.campaign_id
    assert load_active_review_session(workspace)["review_session_id"] == review["review_session_id"]
    assert proposal_store.path.read_bytes() == original
    restored = proposal_store.get(proposal.image_id)
    assert restored is not None
    assert restored.proposal_id == proposal.proposal_id


def test_detach_clears_dataset_scoped_pending_proposals(tmp_path, monkeypatch) -> None:
    """A successful detach must discard unresolved annotation proposals for that dataset."""

    _dataset, workspace, _service, session = _setup(tmp_path, monkeypatch)
    store = PendingProposalStore(workspace / "proposals")
    proposal = _proposal()
    store.put(proposal)
    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "READY_FOR_REVIEW",
        "pending_handoff": None,
        "candidate_model_id": None,
        "review_session": None,
        "campaign_id": None,
    })

    result = control.detach_dataset(control.DetachDatasetPayload())

    assert result["detached"] is True
    assert result["pending_proposals_cleared"] == 1
    assert session.reset_called is True
    assert store.get(proposal.image_id) is None
    assert not store.path.exists()


def test_detach_restores_pending_proposals_when_later_cancellation_fails(tmp_path, monkeypatch) -> None:
    """Proposal cleanup participates in rollback if review cancellation cannot commit."""

    dataset, workspace, _service, session = _setup(tmp_path, monkeypatch)
    store = PendingProposalStore(workspace / "proposals")
    proposal = _proposal()
    store.put(proposal)
    original = store.path.read_bytes()
    restored_live_session: list[tuple[Path, list[str]]] = []

    monkeypatch.setattr(control, "get_workflow_state", lambda: {
        "state": "REVIEW_IN_PROGRESS",
        "pending_handoff": None,
        "candidate_model_id": None,
        "review_session": {"review_session_id": "review-1"},
        "campaign_id": "campaign-1",
    })
    monkeypatch.setattr(
        control,
        "_cancel_review_state",
        lambda **_kwargs: (_ for _ in ()).throw(HTTPException(status_code=500, detail="audit failed")),
    )
    monkeypatch.setattr(
        control,
        "_restore_live_dataset_session",
        lambda path, labels: restored_live_session.append((Path(path), list(labels))),
    )

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 500
    assert str(caught.value.detail) == "audit failed"
    assert session.reset_called is True
    assert store.path.read_bytes() == original
    restored = store.get(proposal.image_id)
    assert restored is not None
    assert restored.proposal_id == proposal.proposal_id
    assert restored_live_session == [(dataset, ["crack"])]

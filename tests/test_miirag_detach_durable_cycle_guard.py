from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

from gui.web.backend.api import miirag_session_control as control


class _Session:
    def __init__(self, dataset: Path):
        self.dataset_path = dataset
        self.labels = ["crack"]
        self.reset_called = False

    def reset(self) -> None:
        self.reset_called = True
        self.dataset_path = None


@pytest.mark.parametrize(
    "durable_facts",
    [
        {"pending_handoff": {"handoff_id": "handoff-live"}, "candidate_model_id": None},
        {"pending_handoff": None, "candidate_model_id": "V1"},
    ],
)
def test_detach_refuses_durable_cycle_even_when_projected_state_is_not_configured(
    tmp_path,
    monkeypatch,
    durable_facts,
):
    """Durable handoff/candidate facts must outrank a NOT_CONFIGURED projection."""

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    session = _Session(dataset)

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(control, "get_session", lambda: session)
    monkeypatch.setattr(
        control,
        "get_workflow_state",
        lambda: {
            "state": "NOT_CONFIGURED",
            "review_session": None,
            "campaign_id": None,
            **durable_facts,
        },
    )

    with pytest.raises(HTTPException) as caught:
        control.detach_dataset(control.DetachDatasetPayload(cancel_human_loop_review=True))

    assert caught.value.status_code == 409
    assert "frozen Trainer/candidate cycle" in str(caught.value.detail)
    assert session.reset_called is False

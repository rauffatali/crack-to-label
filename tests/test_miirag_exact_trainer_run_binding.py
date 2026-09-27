from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from gui.web.backend.api import miirag_trainer_bridge, miirag_workflow


def test_workflow_never_guesses_trainer_run_without_durable_run_id(monkeypatch) -> None:
    called = False

    def should_not_initialize() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(
        miirag_workflow.trainer_task_dispatch,
        "initialize_task_aware_services",
        should_not_initialize,
    )

    handoff = {
        "handoff_id": "handoff-1",
        "status": "prepared",
        "parent_checkpoint_registry_id": "same-parent-as-other-runs",
    }
    assert miirag_workflow._matching_trainer_run(handoff) is None
    assert called is False


def test_workflow_resolves_only_explicit_bound_run(monkeypatch) -> None:
    expected = {"run_id": "run-exact", "status": "RUNNING"}
    registry = SimpleNamespace(get_run=lambda run_id: expected if run_id == "run-exact" else None)
    service = SimpleNamespace(registry=registry)
    monkeypatch.setattr(
        miirag_workflow.trainer_task_dispatch,
        "initialize_task_aware_services",
        lambda: None,
    )
    monkeypatch.setattr(
        miirag_workflow.trainer_task_dispatch,
        "_task_run_service",
        lambda: service,
    )

    handoff = {
        "handoff_id": "handoff-1",
        "status": "trainer_run_created",
        "trainer_run_id": "run-exact",
        "parent_checkpoint_registry_id": "parent",
    }
    assert miirag_workflow._matching_trainer_run(handoff) == expected


def _frozen_snapshot(
    *,
    train=None,
    validation=None,
    manifest_digest="sha256:frozen",
    confirmed_empty=None,
):
    train = list(train or ["train-a", "train-b"])
    validation = list(validation or ["val-a"])
    confirmed_empty = ["train-b"] if confirmed_empty is None else list(confirmed_empty)
    specification = {
        "annotation_source": "source_dataset",
        "included_candidate_ids": [*train, *validation],
        "train_candidate_ids": train,
        "validation_candidate_ids": validation,
        "confirmed_empty_candidate_ids": confirmed_empty,
        "split_policy": {
            "policy": "respect_frozen_manifest",
            "authoritative_manifest": {
                "manifest_digest": manifest_digest,
                "source_digest": "source",
                "source_count": 3,
            },
        },
        "representation_summary": {"confirmed_empty_count": len(confirmed_empty)},
        "integrity": {"specification_digest": "sha256:spec"},
    }
    return {
        "state": "READY",
        "specification_digest": "sha256:spec",
        "finalized_specification": specification,
    }


def _handoff_contract():
    return {
        "trainer_feedback_contract": {
            "manifest_digest": "sha256:frozen",
            "source_digest": "source",
            "source_count": 3,
            "train_candidate_ids": ["train-a", "train-b"],
            "validation_candidate_ids": ["val-a"],
            "confirmed_empty_candidate_ids": ["train-b"],
        }
    }


def test_candidate_attach_accepts_only_exact_frozen_feedback_snapshot(monkeypatch) -> None:
    snapshot = _frozen_snapshot()
    service = SimpleNamespace(
        snapshot_registry=SimpleNamespace(get_internal=lambda _snapshot_id: snapshot)
    )
    monkeypatch.setattr(miirag_trainer_bridge, "_run_service", lambda: service)

    miirag_trainer_bridge._verify_candidate_training_contract(
        {
            "snapshot_id": "snapshot-1",
            "snapshot_specification_digest": "sha256:spec",
        },
        _handoff_contract(),
    )


def test_candidate_attach_rejects_trainer_resplit_of_frozen_feedback(monkeypatch) -> None:
    snapshot = _frozen_snapshot(
        train=["train-a", "val-a"],
        validation=["train-b"],
    )
    service = SimpleNamespace(
        snapshot_registry=SimpleNamespace(get_internal=lambda _snapshot_id: snapshot)
    )
    monkeypatch.setattr(miirag_trainer_bridge, "_run_service", lambda: service)

    with pytest.raises(HTTPException, match="train/validation membership"):
        miirag_trainer_bridge._verify_candidate_training_contract(
            {
                "snapshot_id": "snapshot-1",
                "snapshot_specification_digest": "sha256:spec",
            },
            _handoff_contract(),
        )


def test_candidate_attach_rejects_different_frozen_manifest(monkeypatch) -> None:
    snapshot = _frozen_snapshot(manifest_digest="sha256:other")
    service = SimpleNamespace(
        snapshot_registry=SimpleNamespace(get_internal=lambda _snapshot_id: snapshot)
    )
    monkeypatch.setattr(miirag_trainer_bridge, "_run_service", lambda: service)

    with pytest.raises(HTTPException, match="different frozen Human Loop split"):
        miirag_trainer_bridge._verify_candidate_training_contract(
            {
                "snapshot_id": "snapshot-1",
                "snapshot_specification_digest": "sha256:spec",
            },
            _handoff_contract(),
        )


def test_candidate_attach_rejects_different_confirmed_empty_membership(monkeypatch) -> None:
    snapshot = _frozen_snapshot(confirmed_empty=["train-a"])
    service = SimpleNamespace(
        snapshot_registry=SimpleNamespace(get_internal=lambda _snapshot_id: snapshot)
    )
    monkeypatch.setattr(miirag_trainer_bridge, "_run_service", lambda: service)

    with pytest.raises(HTTPException, match="confirmed-empty membership"):
        miirag_trainer_bridge._verify_candidate_training_contract(
            {
                "snapshot_id": "snapshot-1",
                "snapshot_specification_digest": "sha256:spec",
            },
            _handoff_contract(),
        )

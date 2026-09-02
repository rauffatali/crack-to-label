from __future__ import annotations

from types import SimpleNamespace

from gui.web.backend.api import miirag_workflow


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

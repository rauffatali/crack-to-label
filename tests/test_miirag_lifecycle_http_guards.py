from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from gui.web.backend.api import miirag_lifecycle_guard_dispatch as guard
from gui.web.backend.main import app


client = TestClient(app)


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/miirag/jobs/prepare", {}),
        ("/api/miirag/jobs/train-v0", {}),
        ("/api/miirag/jobs/create-candidate", {}),
        ("/api/miirag/models/v1/evaluate", {}),
        ("/api/miirag/feedback/v0/freeze", {}),
        ("/api/miirag/campaign/complete", {}),
    ],
)
def test_legacy_human_loop_mutation_routes_are_gone(path: str, payload: dict) -> None:
    response = client.post(path, json=payload)
    assert response.status_code == 410, response.text


def test_guard_router_precedes_legacy_routes() -> None:
    routes = [(route.path, tuple(sorted(route.methods or []))) for route in app.routes]

    def first_index(path: str, method: str) -> int:
        for index, (candidate, methods) in enumerate(routes):
            if candidate == path and method in methods:
                return index
        raise AssertionError(f"route not found: {method} {path}")

    # The guarded duplicate must be registered before the legacy implementation.
    assert first_index("/api/miirag/jobs/train-v0", "POST") < max(
        index
        for index, (path, methods) in enumerate(routes)
        if path == "/api/miirag/jobs/train-v0" and "POST" in methods
    )
    assert first_index("/api/trainer/dataset-context", "POST") < max(
        index
        for index, (path, methods) in enumerate(routes)
        if path == "/api/trainer/dataset-context" and "POST" in methods
    )
    assert first_index("/api/trainer/runs", "POST") < max(
        index
        for index, (path, methods) in enumerate(routes)
        if path == "/api/trainer/runs" and "POST" in methods
    )


def test_trainer_dataset_binding_rejects_client_path_that_differs_from_handoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    source = tmp_path / "source"
    wrong = tmp_path / "wrong"
    frozen.mkdir()
    source.mkdir()
    wrong.mkdir()

    monkeypatch.setattr(
        guard,
        "_load_handoff",
        lambda _handoff_id: (
            {
                "handoff_id": "handoff-1",
                "purpose": "human-loop-adaptation",
                "status": "prepared",
                "training_dataset_path": str(frozen),
                "source_dataset_path": str(source),
            },
            tmp_path / "handoff-1.json",
        ),
    )

    body = guard.GuardedTrainerDatasetBindRequest(
        handoff_id="handoff-1",
        path=str(wrong),
        source_dataset_path=str(source),
    )
    with pytest.raises(HTTPException) as exc:
        guard.guarded_bind_trainer_dataset(body)
    assert exc.value.status_code == 409
    assert "does not match" in str(exc.value.detail)


def test_trainer_dataset_binding_uses_durable_handoff_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    source = tmp_path / "source"
    frozen.mkdir()
    source.mkdir()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        guard,
        "_load_handoff",
        lambda _handoff_id: (
            {
                "handoff_id": "handoff-1",
                "purpose": "human-loop-adaptation",
                "status": "prepared",
                "training_dataset_path": str(frozen),
                "source_dataset_path": str(source),
            },
            tmp_path / "handoff-1.json",
        ),
    )

    def fake_bind(path, *, handoff_id, source_dataset_path, role):
        captured.update(
            path=Path(path),
            handoff_id=handoff_id,
            source=Path(source_dataset_path),
            role=role,
        )
        return SimpleNamespace(to_dict=lambda: {"handoff_id": handoff_id})

    monkeypatch.setattr(guard, "bind_trainer_dataset", fake_bind)
    response = guard.guarded_bind_trainer_dataset(
        guard.GuardedTrainerDatasetBindRequest(handoff_id="handoff-1")
    )

    assert response["active"] is True
    assert captured["path"] == frozen.resolve()
    assert captured["source"] == source.resolve()
    assert captured["role"] == "human-loop-feedback"


def test_candidate_adoption_rejects_wrong_trainer_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        guard,
        "_load_handoff",
        lambda _handoff_id: (
            {
                "handoff_id": "handoff-1",
                "purpose": "human-loop-adaptation",
                "status": "trainer_run_created",
                "trainer_run_id": "run-correct",
            },
            Path("handoff-1.json"),
        ),
    )
    body = guard.miirag_trainer_bridge.AdoptCandidatePayload(
        run_id="run-wrong",
        handoff_id="handoff-1",
    )
    with pytest.raises(HTTPException) as exc:
        guard.guarded_candidate_adoption(body)
    assert exc.value.status_code == 409
    assert "does not belong" in str(exc.value.detail)


def test_candidate_adoption_requires_durable_run_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        guard,
        "_load_handoff",
        lambda _handoff_id: (
            {
                "handoff_id": "handoff-1",
                "purpose": "human-loop-adaptation",
                "status": "prepared",
            },
            Path("handoff-1.json"),
        ),
    )
    body = guard.miirag_trainer_bridge.AdoptCandidatePayload(
        run_id="run-any",
        handoff_id="handoff-1",
    )
    with pytest.raises(HTTPException) as exc:
        guard.guarded_candidate_adoption(body)
    assert exc.value.status_code == 409
    assert "not durably bound" in str(exc.value.detail)


def test_policy_and_rollback_guards_reject_active_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, "_active_cycle_reason", lambda: "review campaign C1 is active")

    with pytest.raises(HTTPException) as policy_exc:
        guard.guarded_project_config_update(guard.miirag_project.ProjectConfigPatch(threshold=25))
    assert policy_exc.value.status_code == 409

    with pytest.raises(HTTPException) as rollback_exc:
        guard.guarded_rollback(
            "yolo-segmentation",
            guard.miirag.RollbackPayload(target_version="v0"),
        )
    assert rollback_exc.value.status_code == 409

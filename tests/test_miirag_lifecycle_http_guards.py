from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from gui.web.backend.api import miirag_lifecycle_guard_dispatch as guard
from gui.web.backend.main import app


client = TestClient(app)


def _http_routes() -> list[tuple[str, tuple[str, ...]]]:
    """Return concrete HTTP routes while ignoring FastAPI router wrappers."""
    routes: list[tuple[str, tuple[str, ...]]] = []
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if not isinstance(path, str) or methods is None:
            continue
        routes.append((path, tuple(sorted(methods))))
    return routes


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("post", "/api/miirag/jobs/prepare", {}),
        ("post", "/api/miirag/jobs/train-v0", {}),
        ("post", "/api/miirag/jobs/create-candidate", {}),
        ("post", "/api/miirag/models/baseline", {}),
        ("post", "/api/miirag/feedback", {}),
        ("put", "/api/miirag/config", {}),
        ("post", "/api/miirag/models/v1/evaluate", {}),
        ("post", "/api/miirag/feedback/v0/freeze", {}),
        ("post", "/api/miirag/campaign/complete", {}),
    ],
)
def test_legacy_human_loop_mutation_routes_are_gone(method: str, path: str, payload: dict) -> None:
    response = getattr(client, method)(path, json=payload)
    assert response.status_code == 410, response.text


def test_authoritative_evaluation_job_route_remains_mounted() -> None:
    matching = [
        (path, methods)
        for path, methods in _http_routes()
        if path == "/api/miirag/jobs/evaluate-candidate" and "POST" in methods
    ]
    assert len(matching) == 1


def test_guard_router_precedes_legacy_routes() -> None:
    routes = _http_routes()

    def first_index(path: str, method: str) -> int:
        for index, (candidate, methods) in enumerate(routes):
            if candidate == path and method in methods:
                return index
        raise AssertionError(f"route not found: {method} {path}")

    for path, method in (
        ("/api/miirag/jobs/train-v0", "POST"),
        ("/api/miirag/models/baseline", "POST"),
        ("/api/miirag/feedback", "POST"),
        ("/api/miirag/config", "PUT"),
        ("/api/trainer/dataset-context", "POST"),
        ("/api/trainer/runs", "POST"),
        ("/api/miirag/models/candidate/from-trainer", "POST"),
    ):
        indices = [
            index
            for index, (candidate, methods) in enumerate(routes)
            if candidate == path and method in methods
        ]
        assert len(indices) >= 2, f"expected guarded + legacy routes for {method} {path}"
        assert first_index(path, method) == min(indices)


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


def test_run_creation_refuses_second_run_before_creating_orphan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    context = SimpleNamespace(handoff_id="handoff-1", dataset_path=frozen)
    monkeypatch.setattr(guard, "current_trainer_dataset", lambda: context)
    monkeypatch.setattr(
        guard,
        "_load_handoff",
        lambda _handoff_id: (
            {
                "handoff_id": "handoff-1",
                "purpose": "human-loop-adaptation",
                "status": "trainer_run_created",
                "training_dataset_path": str(frozen),
                "trainer_run_id": "run-existing",
            },
            tmp_path / "handoff-1.json",
        ),
    )
    called = False

    def should_not_create(_body):
        nonlocal called
        called = True
        return SimpleNamespace(run_id="run-new")

    monkeypatch.setattr(guard.trainer, "trainer_create_run", should_not_create)
    with pytest.raises(HTTPException) as exc:
        guard.guarded_create_training_run(SimpleNamespace())
    assert exc.value.status_code == 409
    assert called is False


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

"""Regression tests for the guided Trainer split/progress lifecycle.

These tests protect the authoritative async split coordinator, route ordering,
single-flight behavior, and honest progress lifecycle state.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_MODULE = REPO_ROOT / "gui" / "web" / "backend" / "main.py"


def _body(*, pretrained: bool = False):
    return SimpleNamespace(
        family_id="yolo11-segmentation",
        adapter_id="ultralytics-yolo-segmentation",
        annotation_source="source_dataset",
        selected_candidate_ids=["a", "b"],
        parameters={
            "pretrained": pretrained,
            "model_size": "nano",
            "seed": 42,
            "validation_percent": 20,
        },
        draft_digest="sha256:draft",
        split_policy="generated_deterministic",
        base_checkpoint_registry_id=("builtin:yolo11-segmentation:nano" if pretrained else None),
        expected_specification_digest=None,
    )


def test_first_mounted_split_route_is_async() -> None:
    """The compatibility endpoint must be async and mounted before competitors."""
    from gui.web.backend.api import trainer_split_singleflight as compatibility

    assert inspect.iscoroutinefunction(compatibility.trainer_split_plan_singleflight), (
        "The compatibility split endpoint must stay async; returning an un-awaited "
        "coroutine prevents preparation/progress from starting."
    )

    source = MAIN_MODULE.read_text(encoding="utf-8")
    compatibility_mount = source.index(
        "app.include_router(trainer_split_singleflight.router)"
    )
    checkpoint_guard_mount = source.index(
        "app.include_router(trainer_split_checkpoint_guard.router)"
    )
    authoritative_mount = source.index(
        "app.include_router(trainer_fast_finalize_dispatch.router)"
    )
    legacy_mount = source.index("app.include_router(trainer.router)")

    assert compatibility_mount < checkpoint_guard_mount
    assert compatibility_mount < authoritative_mount
    assert compatibility_mount < legacy_mount


def test_compatibility_route_awaits_authoritative_handler(monkeypatch):
    from gui.web.backend.api import trainer_split_singleflight as compatibility

    expected = object()
    calls = []

    async def fake_authoritative(body):
        calls.append(body)
        return expected

    monkeypatch.setattr(
        compatibility.authoritative,
        "trainer_prepare_split_once",
        fake_authoritative,
    )

    body = _body()
    result = asyncio.run(compatibility.trainer_split_plan_singleflight(body))

    assert result is expected
    assert calls == [body]


def test_identical_concurrent_split_requests_share_one_background_planner(monkeypatch):
    from gui.web.backend.api import trainer_fast_finalize_dispatch as coordinator

    coordinator._INFLIGHT.clear()
    coordinator._PREPARED.clear()
    monkeypatch.setattr(coordinator, "_cached_prepared_plan", lambda _body: None)
    monkeypatch.setattr(coordinator, "_log", lambda *args, **kwargs: None)

    expected = object()
    calls = 0

    def fake_prepare(body, key):
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return expected

    monkeypatch.setattr(coordinator, "_prepare_and_remember", fake_prepare)
    body = _body()

    async def scenario():
        first, second = await asyncio.gather(
            coordinator.trainer_prepare_split_once(body),
            coordinator.trainer_prepare_split_once(body),
        )
        return first, second

    first, second = asyncio.run(scenario())

    assert first is expected
    assert second is expected
    assert calls == 1, "Identical requests must never launch two expensive dataset scans"
    assert coordinator._INFLIGHT == {}


def test_progress_lifecycle_clears_active_state_on_success():
    from gui.web.backend.api import trainer_preparation_progress as progress

    progress._begin("Preparing training split", 2)
    started = progress.trainer_preparation_progress()
    assert started["active"] is True
    assert started["operation"] == "Preparing training split"

    progress._stage(
        "Checking images and annotations",
        processed=2,
        total=2,
        current=2,
    )
    at_end = progress.trainer_preparation_progress()
    assert at_end["processed"] == 2
    assert at_end["total"] == 2

    progress._stage("Finalizing split membership")
    finalizing = progress.trainer_preparation_progress()
    assert finalizing["stage"] == "Finalizing split membership"
    assert finalizing["processed"] is None
    assert finalizing["total"] is None

    progress._finish(True)
    completed = progress.trainer_preparation_progress()
    assert completed["active"] is False
    assert completed["success"] is True
    assert completed["completed_at"] is not None

"""Regression tests for the guided Trainer split/progress lifecycle.

These tests intentionally exercise the mounted compatibility route as well as the
single authoritative async coordinator. They protect against regressions where an
async split handler is returned without awaiting it, duplicate requests launch the
expensive planner more than once, or progress lifecycle state cannot complete.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from types import SimpleNamespace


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


def test_first_mounted_split_route_is_async():
    """Inspect production route composition in a clean Python process."""
    probe = r'''
import inspect
from gui.web.backend.api import trainer_split_singleflight
from gui.web.backend.main import app

def describe(route):
    return {
        "path": getattr(route, "path", None),
        "methods": sorted(getattr(route, "methods", set()) or []),
        "endpoint": getattr(getattr(route, "endpoint", None), "__name__", None),
        "type": type(route).__name__,
    }

router_routes = [describe(route) for route in trainer_split_singleflight.router.routes]
app_routes = [describe(route) for route in app.routes]
routes = [
    route
    for route in app.routes
    if getattr(route, "path", None) == "/api/trainer/split/plan"
    and "POST" in getattr(route, "methods", set())
]
trainer_routes = [item for item in app_routes if "trainer" in str(item["path"]) or "split" in str(item["path"])]
assert routes, f"Trainer split route is not mounted; compatibility_router={router_routes!r}; mounted_trainer_routes={trainer_routes!r}"
assert inspect.iscoroutinefunction(routes[0].endpoint), (
    "The first mounted Trainer split route must be async; otherwise returning "
    "the authoritative coroutine prevents preparation/progress from starting."
)
'''
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, (
        completed.stderr or completed.stdout or "Fresh-process split route probe failed."
    )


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

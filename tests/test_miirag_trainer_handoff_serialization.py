from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import threading
import time

from fastapi import HTTPException

from gui.web.backend.api import miirag_session_control as control
from gui.web.backend.api import miirag_trainer_bridge as bridge


def test_detach_waits_until_trainer_handoff_is_durable(tmp_path, monkeypatch) -> None:
    """Detach must not enter between campaign freeze and durable handoff persistence."""

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    workspace = dataset / "output" / "miirag"
    workspace.mkdir(parents=True)
    checkpoint = tmp_path / "parent.pt"
    checkpoint.write_bytes(b"checkpoint")
    feedback_dataset = workspace / "feedback_datasets" / "batch-1"
    feedback_dataset.mkdir(parents=True)

    active = SimpleNamespace(metadata={"model_size": "nano"})
    service = SimpleNamespace(
        root=workspace,
        model_registry=SimpleNamespace(get=lambda _version: active),
    )
    prepared = SimpleNamespace(
        parent_version="V0",
        parent_checkpoint=checkpoint,
        feedback_dataset=feedback_dataset,
        candidate_version="V0-adapt-001",
        batch_id="batch-1",
        train_count=4,
        validation_count=1,
        feedback_outcomes={"corrected": 5},
        feedback_signal_contract={
            "adapter_id": "ultralytics-yolo-segmentation",
            "observed": ["correction_delta", "supervised_segmentation_target"],
            "supported": ["supervised_segmentation_target", "whole_image_hard_negative"],
            "usable": ["supervised_segmentation_target"],
            "unsupported": ["correction_delta"],
        },
        experiment_snapshot=workspace / "experiments" / "batch-1.json",
        feedback_split=workspace / "feedback" / "splits" / "batch-1-split.json",
    )

    checkpoint_install_entered = threading.Event()
    allow_checkpoint_install = threading.Event()
    preparation_done = threading.Event()
    detach_done = threading.Event()
    preparation_errors: list[BaseException] = []
    detach_errors: list[BaseException] = []

    def blocking_install(**_kwargs):
        checkpoint_install_entered.set()
        assert allow_checkpoint_install.wait(timeout=5)
        return SimpleNamespace(registry_id="miirag:parent", sha256="abc123")

    def workflow_state():
        handoffs = list((workspace / "trainer_handoffs").glob("*.json"))
        return {
            "state": "NOT_CONFIGURED",
            "pending_handoff": ({"handoff_id": handoffs[0].stem} if handoffs else None),
            "candidate_model_id": None,
            "review_session": None,
            "campaign_id": None,
        }

    monkeypatch.delenv("MIIRAG_DATASET", raising=False)
    monkeypatch.setattr(bridge, "_configured_dataset", lambda: dataset)
    monkeypatch.setattr(bridge, "_service", lambda _dataset=None: service)
    monkeypatch.setattr(bridge, "prepare_configured_adaptation", lambda **_kwargs: prepared)
    monkeypatch.setattr(bridge, "install_miirag_parent_checkpoint", blocking_install)
    monkeypatch.setattr(bridge, "get_weights_dir", lambda: tmp_path / "weights")
    monkeypatch.setattr(
        bridge,
        "_feedback_training_contract",
        lambda _path: {
            "manifest_digest": "sha256:frozen",
            "source_digest": "source",
            "source_count": 5,
            "train_candidate_ids": ["train-1", "train-2", "train-3", "train-4"],
            "validation_candidate_ids": ["val-1"],
            "confirmed_empty_candidate_ids": [],
        },
    )
    monkeypatch.setattr(bridge, "complete_review_session", lambda *_args, **_kwargs: None)

    monkeypatch.setattr(control, "experiment_service", lambda: service)
    monkeypatch.setattr(control, "get_workflow_state", workflow_state)

    def prepare() -> None:
        try:
            bridge.prepare_trainer_adaptation(bridge.PrepareAdaptationPayload())
        except BaseException as exc:  # pragma: no cover - asserted below
            preparation_errors.append(exc)
        finally:
            preparation_done.set()

    def detach() -> None:
        try:
            control.detach_dataset(control.DetachDatasetPayload())
        except BaseException as exc:
            detach_errors.append(exc)
        finally:
            detach_done.set()

    prepare_thread = threading.Thread(target=prepare, daemon=True)
    prepare_thread.start()
    assert checkpoint_install_entered.wait(timeout=5)

    detach_thread = threading.Thread(target=detach, daemon=True)
    detach_thread.start()

    # The outer bridge transition lock must still be held while checkpoint
    # installation is paused, so detach cannot even perform its guarded read.
    time.sleep(0.15)
    assert not detach_done.is_set()

    allow_checkpoint_install.set()
    assert preparation_done.wait(timeout=5)
    assert detach_done.wait(timeout=5)
    prepare_thread.join(timeout=1)
    detach_thread.join(timeout=1)

    assert preparation_errors == []
    handoff_paths = list((workspace / "trainer_handoffs").glob("*.json"))
    assert len(handoff_paths) == 1
    handoff = __import__("json").loads(handoff_paths[0].read_text(encoding="utf-8"))
    assert handoff["feedback_signal_contract"]["unsupported"] == ["correction_delta"]
    assert len(detach_errors) == 1
    assert isinstance(detach_errors[0], HTTPException)
    assert detach_errors[0].status_code == 409
    assert "frozen Trainer/candidate cycle" in str(detach_errors[0].detail)

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.service import HumanLoopService
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID
from gui.web.backend.api import trainer_human_loop_parameter_defaults as target


def _build_parent(source: Path, *, image_size: int) -> None:
    service = HumanLoopService(source / "output" / "miirag")
    checkpoint = source / "parent.pt"
    checkpoint.write_bytes(b"verified-parent")
    service.model_registry.register(
        ModelVersionEntry(
            version_id="trainer-parent-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(checkpoint),
            parent_version=None,
            created_at=datetime.now(timezone.utc),
            status=ModelVersionStatus.ACTIVE,
            metrics={"map50": 0.5},
            metadata={
                "role": "baseline",
                "training_owner": "standalone-trainer",
                "training_parameters": {
                    "image_size": image_size,
                    "epochs": 50,
                    "batch_size": 4,
                    "device": "cpu",
                },
            },
        )
    )


def _bind_context(monkeypatch, source: Path, training: Path, *, status: str = "prepared") -> None:
    handoff_id = "handoff-abcdef123456"
    handoff_dir = source / "output" / "miirag" / "trainer_handoffs"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    (handoff_dir / f"{handoff_id}.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "handoff_id": handoff_id,
                "purpose": "human-loop-adaptation",
                "status": status,
                "source_dataset_path": str(source),
                "training_dataset_path": str(training),
                "parent_version": "trainer-parent-v0",
                "model_family_id": "yolo11-segmentation",
            }
        ),
        encoding="utf-8",
    )
    context = SimpleNamespace(
        dataset_path=training,
        source_dataset_path=source,
        handoff_id=handoff_id,
        role="human-loop-feedback",
    )
    monkeypatch.setattr(target, "current_trainer_dataset", lambda: context)


def test_human_loop_candidate_defaults_to_parent_resolution(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    training = tmp_path / "feedback"
    source.mkdir()
    training.mkdir()
    _build_parent(source, image_size=1024)
    _bind_context(monkeypatch, source, training)

    response = target.trainer_adapter_parameters_with_human_loop_defaults(
        SEGMENTATION_ADAPTER_ID
    )

    assert response.fields["image_size"]["default"] == 1024
    assert "trainer-parent-v0" in response.fields["image_size"]["recommendation"]
    assert "override" in response.fields["image_size"]["recommendation"].lower()


def test_normal_segmentation_training_keeps_standard_default(monkeypatch) -> None:
    monkeypatch.setattr(target, "current_trainer_dataset", lambda: None)

    response = target.trainer_adapter_parameters_with_human_loop_defaults(
        SEGMENTATION_ADAPTER_ID
    )

    assert response.fields["image_size"]["default"] == 640


def test_invalid_parent_resolution_fails_closed_to_standard_default(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    training = tmp_path / "feedback"
    source.mkdir()
    training.mkdir()
    _build_parent(source, image_size=1000)  # Not a multiple of the Trainer contract's 32px bound.
    _bind_context(monkeypatch, source, training)

    response = target.trainer_adapter_parameters_with_human_loop_defaults(
        SEGMENTATION_ADAPTER_ID
    )

    assert response.fields["image_size"]["default"] == 640


def test_cancelled_handoff_does_not_influence_new_training(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    training = tmp_path / "feedback"
    source.mkdir()
    training.mkdir()
    _build_parent(source, image_size=1024)
    _bind_context(monkeypatch, source, training, status="cancelled")

    response = target.trainer_adapter_parameters_with_human_loop_defaults(
        SEGMENTATION_ADAPTER_ID
    )

    assert response.fields["image_size"]["default"] == 640

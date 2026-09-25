from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.project_evaluation import evaluate_configured_candidate
from core.miirag.service import HumanLoopService
from core.miirag.splits import (
    DatasetSplitConfig,
    build_split_manifest,
    save_split_manifest,
)
from gui.web.backend.api import miirag as miirag_api


def test_trainer_adopted_v0_can_evaluate_and_explicitly_promote_v1(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = tmp_path / "dataset"
    images_dir = dataset / "images"
    images_dir.mkdir(parents=True)
    image_ids = []
    for index in range(3):
        rel_path = f"images/{index}.png"
        image_ids.append(rel_path)
        Image.new("RGB", (8, 8), "black").save(dataset / rel_path)

    split = build_split_manifest(
        image_ids,
        DatasetSplitConfig(
            train_fraction=1 / 3,
            validation_fraction=1 / 3,
            test_fraction=1 / 3,
            seed=42,
        ),
        created_at=datetime(2026, 9, 25, tzinfo=timezone.utc),
    )
    split_path = dataset / "split.json"
    save_split_manifest(split_path, split)

    workspace = dataset / "output" / "miirag"
    workspace.mkdir(parents=True)
    (workspace / "mask_semantics.json").write_text("{}\n", encoding="utf-8")

    service = HumanLoopService(workspace)
    v0_checkpoint = workspace / "models" / "trainer-v0" / "weights" / "best.pt"
    v0_checkpoint.parent.mkdir(parents=True)
    v0_checkpoint.write_bytes(b"trainer-v0")
    v1_checkpoint = workspace / "models" / "trainer-v1" / "weights" / "best.pt"
    v1_checkpoint.parent.mkdir(parents=True)
    v1_checkpoint.write_bytes(b"trainer-v1")

    now = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)
    service.model_registry.register(
        ModelVersionEntry(
            version_id="trainer-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(v0_checkpoint),
            parent_version=None,
            created_at=now,
            status=ModelVersionStatus.ACTIVE,
            metadata={
                "baseline": True,
                "role": "baseline",
                "training_owner": "standalone-trainer",
                "trainer_run_id": "run-v0",
                "trainer_snapshot_id": "snapshot-v0",
                "training_parameters": {"image_size": 640, "device": "cpu"},
            },
        )
    )
    service.model_registry.register(
        ModelVersionEntry(
            version_id="trainer-v1",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(v1_checkpoint),
            parent_version="trainer-v0",
            created_at=now,
            status=ModelVersionStatus.CANDIDATE,
            metadata={
                "baseline": False,
                "role": "candidate",
                "training_owner": "standalone-trainer",
                "feedback_batch_id": "batch-1",
            },
        )
    )

    config = {
        "dataset": {"path": str(dataset)},
        "dataset_profile": {"baseline_split_manifest": str(split_path)},
        "adaptation": {"device": "cpu"},
        "promotion": {
            "manual": True,
            "rules": [
                {
                    "metric": "mean_iou",
                    "direction": "maximize",
                    "minimum_improvement": 0.0,
                    "required": True,
                }
            ],
        },
    }
    experiments = workspace / "experiments"
    experiments.mkdir(parents=True)
    (experiments / "batch-1.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "batch": {"batch_id": "batch-1"},
                "project_config": config,
            }
        ),
        encoding="utf-8",
    )

    def fake_baseline_evaluation(spec, **_kwargs):
        payload = {
            "version_id": "trainer-v0",
            "source_split_digest": split.source_digest,
            "roles_evaluated": ["validation"],
            "prediction_policy": {
                "confidence_threshold": 0.25,
                "mask_threshold": 0.5,
                "image_size": 640,
                "device": "cpu",
                "retina_masks": True,
            },
            "roles": {
                "validation": {
                    "image_count": 1,
                    "mean_iou": 0.40,
                    "global_iou": 0.40,
                    "mean_dice": 0.50,
                    "global_dice": 0.50,
                    "mean_pixel_precision": 0.50,
                    "mean_pixel_recall": 0.50,
                    "zero_prediction_count": 0,
                }
            },
        }
        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        spec.output_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fake_candidate_validation(spec, _registry, **_kwargs):
        return {
            "candidate_version": "trainer-v1",
            "baseline_version": "trainer-v0",
            "baseline_validation": {
                "mean_iou": 0.40,
                "global_iou": 0.40,
                "mean_dice": 0.50,
                "global_dice": 0.50,
                "mean_pixel_precision": 0.50,
                "mean_pixel_recall": 0.50,
                "zero_prediction_count": 0,
            },
            "candidate_validation": {
                "mean_iou": 0.60,
                "global_iou": 0.60,
                "mean_dice": 0.65,
                "global_dice": 0.65,
                "mean_pixel_precision": 0.65,
                "mean_pixel_recall": 0.65,
                "zero_prediction_count": 0,
            },
            "candidate_minus_baseline": {"mean_iou": 0.20},
        }

    import core.miirag.project_evaluation as project_evaluation
    import core.miirag.trainer_baseline_evidence as trainer_baseline_evidence

    monkeypatch.setattr(
        trainer_baseline_evidence,
        "evaluate_baseline_masks",
        fake_baseline_evaluation,
    )
    monkeypatch.setattr(
        project_evaluation,
        "evaluate_candidate_validation",
        fake_candidate_validation,
    )

    result = evaluate_configured_candidate(config, candidate_version="trainer-v1")

    assert result.passed is True
    assert (
        workspace
        / "training"
        / "trainer-v0"
        / "miirag_baseline_report.json"
    ).is_file()
    assert (
        workspace
        / "training"
        / "trainer-v0"
        / "miirag_mask_metrics.json"
    ).is_file()
    assert (workspace / "evaluations" / "trainer-v1.json").is_file()

    monkeypatch.setattr(miirag_api, "_service_for_current_dataset", lambda: service)
    promoted = miirag_api.promote_candidate_model(
        "trainer-v1",
        miirag_api.LifecycleActionPayload(reason="regression: explicit promotion"),
    )
    assert promoted["status"] == "active"
    assert service.model_registry.active("yolo-segmentation").version_id == "trainer-v1"

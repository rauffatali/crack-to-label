from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.project_evaluation import evaluate_configured_candidate
from core.miirag.service import HumanLoopService
from core.miirag.splits import (
    DatasetSplitConfig,
    build_split_manifest,
    load_split_manifest,
    save_split_manifest,
    split_manifest_digest,
)
from gui.web.backend.api import miirag as miirag_api
from gui.web.backend.api import miirag_trainer_bridge
from core.trainer.readiness import stable_image_id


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




def test_missing_mask_semantics_are_recovered_for_trainer_v0(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    (dataset / "masks").mkdir(parents=True)
    image_ids = []
    for index in range(3):
        rel_path = f"images/{index}.png"
        image_ids.append(rel_path)
        Image.new("RGB", (8, 8), "black").save(dataset / rel_path)
        mask = Image.new("RGB", (8, 8), "black")
        mask.putpixel((index + 1, index + 1), (255, 255, 255))
        mask.save(dataset / "masks" / f"{index}.png")

    split = build_split_manifest(
        image_ids,
        DatasetSplitConfig(
            train_fraction=1 / 3,
            validation_fraction=1 / 3,
            test_fraction=1 / 3,
            seed=42,
        ),
        created_at=datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
    )
    split_path = dataset / "output" / "miirag" / "baseline_split.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    save_split_manifest(split_path, split)

    checkpoint = dataset / "output" / "miirag" / "models" / "trainer-v0" / "weights" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"trainer-v0")
    entry = ModelVersionEntry(
        version_id="trainer-v0",
        model_family="yolo-segmentation",
        adapter_id="ultralytics-yolo-segmentation",
        checkpoint_path=str(checkpoint),
        parent_version=None,
        created_at=datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
        status=ModelVersionStatus.ACTIVE,
        metadata={
            "baseline": True,
            "training_owner": "standalone-trainer",
            "source_split_manifest": str(split_path),
            "training_parameters": {"image_size": 640, "device": "cpu"},
        },
    )

    import core.miirag.trainer_baseline_evidence as trainer_baseline_evidence

    def fake_baseline_evaluation(spec, **_kwargs):
        assert spec.mask_semantics_report.is_file()
        semantics = json.loads(spec.mask_semantics_report.read_text(encoding="utf-8"))
        assert semantics["summary"]["ready_for_conversion"] is True
        assert semantics["summary"]["mask_count"] == 3
        payload = {
            "version_id": "trainer-v0",
            "source_split_digest": split.source_digest,
            "source_split_manifest_digest": split_manifest_digest(split),
            "roles_evaluated": ["validation"],
            "roles": {"validation": {"image_count": 1}},
        }
        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        spec.output_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(
        trainer_baseline_evidence,
        "evaluate_baseline_masks",
        fake_baseline_evaluation,
    )

    result = trainer_baseline_evidence.ensure_trainer_baseline_evidence(
        dataset,
        entry,
        config={"dataset": {"path": str(dataset)}},
        evaluate_masks=True,
    )

    semantics_path = dataset / "output" / "miirag" / "mask_semantics.json"
    assert semantics_path.is_file()
    assert (dataset / "output" / "miirag" / "dataset_audit.json").is_file()
    assert result["mask_metrics_ready"] is True


def test_missing_legacy_baseline_split_is_recovered_from_trainer_snapshot(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    image_ids = []
    for index in range(4):
        rel_path = f"images/{index}.png"
        image_ids.append(rel_path)
        Image.new("RGB", (8, 8), "black").save(dataset / rel_path)

    workspace = dataset / "output" / "miirag"
    service = HumanLoopService(workspace)
    checkpoint = workspace / "models" / "trainer-v0" / "weights" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"trainer-v0")

    missing_split = workspace / "baseline_split.json"
    now = datetime(2026, 9, 27, 11, 30, tzinfo=timezone.utc)
    service.model_registry.register(
        ModelVersionEntry(
            version_id="trainer-v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(checkpoint),
            parent_version=None,
            created_at=now,
            status=ModelVersionStatus.ACTIVE,
            metadata={
                "baseline": True,
                "training_owner": "standalone-trainer",
                "trainer_run_id": "run-v0",
                "trainer_snapshot_id": "snapshot-v0",
                "source_split_manifest": str(missing_split),
                "training_parameters": {"seed": 42},
            },
        )
    )
    candidate_checkpoint = workspace / "models" / "trainer-v1" / "weights" / "best.pt"
    candidate_checkpoint.parent.mkdir(parents=True)
    candidate_checkpoint.write_bytes(b"trainer-v1")
    service.model_registry.register(
        ModelVersionEntry(
            version_id="trainer-v1",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(candidate_checkpoint),
            parent_version="trainer-v0",
            created_at=now,
            status=ModelVersionStatus.CANDIDATE,
            metadata={"feedback_batch_id": "batch-1"},
        )
    )

    train_ids = [stable_image_id(image_ids[0]), stable_image_id(image_ids[1])]
    validation_ids = [stable_image_id(image_ids[2])]
    snapshot_record = {
        "state": "READY",
        "finalized_specification": {
            "train_candidate_ids": train_ids,
            "validation_candidate_ids": validation_ids,
        },
    }

    monkeypatch.setattr(miirag_trainer_bridge, "_configured_dataset", lambda: dataset)
    monkeypatch.setattr(
        miirag_trainer_bridge,
        "_run_service",
        lambda: SimpleNamespace(
            snapshot_registry=SimpleNamespace(
                get_internal=lambda snapshot_id: (
                    snapshot_record if snapshot_id == "snapshot-v0" else None
                )
            )
        ),
    )
    monkeypatch.setattr(
        miirag_trainer_bridge,
        "resolve_project_config",
        lambda: {
            "dataset": {"path": str(dataset)},
            "dataset_profile": {},
        },
    )

    stale_training_dir = workspace / "training" / "trainer-v0"
    stale_training_dir.mkdir(parents=True, exist_ok=True)
    (stale_training_dir / "miirag_baseline_report.json").write_text(
        json.dumps({
            "version_id": "trainer-v0",
            "source_split_digest": "legacy-source",
            "source_split_manifest_digest": "sha256:legacy",
        }),
        encoding="utf-8",
    )

    recovered = miirag_trainer_bridge.repair_trainer_baseline_split_for_evaluation(
        "trainer-v1"
    )

    assert recovered == missing_split.resolve()
    manifest = load_split_manifest(recovered)
    assert manifest.train == tuple(image_ids[:2])
    assert manifest.validation == (image_ids[2],)
    assert manifest.test == (image_ids[3],)
    assert manifest.evaluation_only is False
    manifest.verify_source(image_ids)

    recovery_audit = workspace / "training" / "trainer-v0" / "split_recovery.json"
    payload = json.loads(recovery_audit.read_text(encoding="utf-8"))
    assert payload["source"] == "trainer-snapshot-recovery"
    assert payload["trainer_snapshot_id"] == "snapshot-v0"
    assert payload["validation_count"] == 1

    repaired_parent = HumanLoopService(workspace).model_registry.get("trainer-v0")
    assert repaired_parent.metadata["source_split_manifest"] == str(missing_split.resolve())
    assert repaired_parent.metadata["split_recovered_from_trainer_snapshot"] is True
    assert repaired_parent.metadata["validation_count"] == 1
    assert not (stale_training_dir / "miirag_baseline_report.json").exists()
    assert (
        stale_training_dir
        / "miirag_baseline_report.pre_snapshot_split_recovery.json"
    ).is_file()


def test_trainer_bridge_v0_to_v1_evaluation_and_promotion_contract(
    tmp_path,
    monkeypatch,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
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
    split_path = dataset / "configured-scientific-split.json"
    save_split_manifest(split_path, split)

    workspace = dataset / "output" / "miirag"
    workspace.mkdir(parents=True)
    (workspace / "mask_semantics.json").write_text("{}\n", encoding="utf-8")

    config = {
        "dataset": {"path": str(dataset)},
        "dataset_profile": {"baseline_split_manifest": str(split_path)},
        "adaptation": {"device": "cpu"},
        "promotion": {
            "manual": True,
            "rules": [{
                "metric": "mean_iou",
                "direction": "maximize",
                "minimum_improvement": 0.0,
                "required": True,
            }],
        },
    }

    baseline_artifact = tmp_path / "trainer-v0.pt"
    baseline_artifact.write_bytes(b"trainer-v0")
    candidate_artifact = tmp_path / "trainer-v1.pt"
    candidate_artifact.write_bytes(b"trainer-v1")
    runs = {
        "run-v0": ({
            "run_id": "run-v0",
            "snapshot_id": "snapshot-v0",
            "model_family_id": "yolo11-segmentation",
            "parameters": {"model_size": "nano", "image_size": 640, "device": "cpu"},
            "best_metric": 0.4,
        }, {}, baseline_artifact),
        "run-v1": ({
            "run_id": "run-v1",
            "snapshot_id": "snapshot-v1",
            "snapshot_specification_digest": "sha256:spec",
            "checkpoint_reference_id": "miirag:parent",
            "model_family_id": "yolo11-segmentation",
            "parameters": {"model_size": "nano", "image_size": 640, "device": "cpu"},
            "best_metric": 0.6,
        }, {}, candidate_artifact),
    }
    monkeypatch.setattr(miirag_trainer_bridge, "_configured_dataset", lambda: dataset)
    monkeypatch.setattr(miirag_trainer_bridge, "resolve_project_config", lambda: config)
    monkeypatch.setattr(miirag_trainer_bridge, "_verified_training_run", lambda run_id: runs[run_id])

    adopted_v0 = miirag_trainer_bridge.adopt_baseline_from_trainer(
        miirag_trainer_bridge.AdoptTrainerRunPayload(run_id="run-v0", version_id="trainer-v0")
    )
    assert adopted_v0["status"] == "active"
    assert adopted_v0["metadata"]["source_split_manifest"] == str(split_path.resolve())
    assert adopted_v0["metadata"]["source_split_manifest_digest"].startswith("sha256:")

    guarded = HumanLoopService(workspace)
    assert guarded.feedback_guard is not None
    assert guarded.feedback_image_eligible(split.train[0]) is True
    assert guarded.feedback_image_eligible(split.validation[0]) is False
    assert guarded.feedback_image_eligible(split.test[0]) is False

    # Same image inventory with changed role assignment must not reactivate the
    # guard for a newly adopted baseline.
    tampered = json.loads(split_path.read_text(encoding="utf-8"))
    tampered["train"][0], tampered["validation"][0] = (
        tampered["validation"][0],
        tampered["train"][0],
    )
    split_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert HumanLoopService(workspace).feedback_guard is None
    import core.miirag.trainer_baseline_evidence as trainer_baseline_evidence
    with pytest.raises(ValueError, match="does not match the active V0 lineage"):
        trainer_baseline_evidence.ensure_trainer_baseline_evidence(
            dataset,
            HumanLoopService(workspace).model_registry.get("trainer-v0"),
            config=config,
            evaluate_masks=False,
        )
    save_split_manifest(split_path, split, overwrite=True)
    assert HumanLoopService(workspace).feedback_guard is not None

    contract = {
        "manifest_digest": "sha256:frozen",
        "source_digest": "source",
        "source_count": 3,
        "train_candidate_ids": ["train-a", "train-b"],
        "validation_candidate_ids": ["val-a"],
        "confirmed_empty_candidate_ids": ["train-b"],
    }
    handoff = {
        "handoff_id": "handoff-1",
        "parent_version": "trainer-v0",
        "parent_checkpoint_registry_id": "miirag:parent",
        "candidate_version": "trainer-v1",
        "batch_id": "batch-1",
        "experiment_snapshot": str(workspace / "experiments" / "batch-1.json"),
        "feedback_split": str(workspace / "feedback" / "splits" / "batch-1.json"),
        "feedback_outcomes": {"corrected": 1, "rejected": 1},
        "trainer_feedback_contract": contract,
        "status": "trainer_run_created",
    }
    handoff_dir = workspace / "trainer_handoffs"
    handoff_dir.mkdir(parents=True)
    (handoff_dir / "handoff-1.json").write_text(json.dumps(handoff), encoding="utf-8")

    frozen_snapshot = {
        "state": "READY",
        "specification_digest": "sha256:spec",
        "finalized_specification": {
            "annotation_source": "source_dataset",
            "included_candidate_ids": ["train-a", "train-b", "val-a"],
            "train_candidate_ids": ["train-a", "train-b"],
            "validation_candidate_ids": ["val-a"],
            "confirmed_empty_candidate_ids": ["train-b"],
            "split_policy": {
                "policy": "respect_frozen_manifest",
                "authoritative_manifest": {
                    "manifest_digest": "sha256:frozen",
                    "source_digest": "source",
                    "source_count": 3,
                },
            },
            "representation_summary": {"confirmed_empty_count": 1},
            "integrity": {"specification_digest": "sha256:spec"},
        },
    }
    monkeypatch.setattr(
        miirag_trainer_bridge,
        "_run_service",
        lambda: SimpleNamespace(
            snapshot_registry=SimpleNamespace(
                get_internal=lambda snapshot_id: frozen_snapshot if snapshot_id == "snapshot-v1" else None
            )
        ),
    )

    adopted_v1 = miirag_trainer_bridge.adopt_candidate_from_trainer(
        miirag_trainer_bridge.AdoptCandidatePayload(run_id="run-v1", handoff_id="handoff-1")
    )
    assert adopted_v1["status"] == "candidate"
    assert adopted_v1["parent_version"] == "trainer-v0"
    assert adopted_v1["metadata"]["trainer_feedback_contract"]["manifest_digest"] == "sha256:frozen"

    experiments = workspace / "experiments"
    experiments.mkdir(parents=True, exist_ok=True)
    # Simulate the real GUI lifecycle: the V0 adoption already froze the exact
    # Trainer scientific split on the model metadata, while the later experiment
    # snapshot no longer carries a legacy dataset-profile split pin.
    evaluation_config = {
        **config,
        "dataset_profile": {},
    }
    (experiments / "batch-1.json").write_text(
        json.dumps({
            "schema_version": 3,
            "batch": {"batch_id": "batch-1"},
            "project_config": evaluation_config,
        }),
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
            "roles": {"validation": {
                "image_count": 1,
                "mean_iou": 0.40,
                "global_iou": 0.40,
                "mean_dice": 0.50,
                "global_dice": 0.50,
                "mean_pixel_precision": 0.50,
                "mean_pixel_recall": 0.50,
                "zero_prediction_count": 0,
            }},
        }
        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        spec.output_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fake_candidate_validation(spec, _registry, **_kwargs):
        return {
            "candidate_version": "trainer-v1",
            "baseline_version": "trainer-v0",
            "baseline_validation": {
                "mean_iou": 0.40, "global_iou": 0.40, "mean_dice": 0.50,
                "global_dice": 0.50, "mean_pixel_precision": 0.50,
                "mean_pixel_recall": 0.50, "zero_prediction_count": 0,
            },
            "candidate_validation": {
                "mean_iou": 0.60, "global_iou": 0.60, "mean_dice": 0.65,
                "global_dice": 0.65, "mean_pixel_precision": 0.65,
                "mean_pixel_recall": 0.65, "zero_prediction_count": 0,
            },
            "candidate_minus_baseline": {"mean_iou": 0.20},
        }

    import core.miirag.project_evaluation as project_evaluation
    import core.miirag.trainer_baseline_evidence as trainer_baseline_evidence

    monkeypatch.setattr(trainer_baseline_evidence, "evaluate_baseline_masks", fake_baseline_evaluation)
    monkeypatch.setattr(project_evaluation, "evaluate_candidate_validation", fake_candidate_validation)

    evaluation = evaluate_configured_candidate(
        evaluation_config,
        candidate_version="trainer-v1",
    )
    assert evaluation.passed is True
    assert (workspace / "training" / "trainer-v0" / "miirag_mask_metrics.json").is_file()
    assert (workspace / "evaluations" / "trainer-v1.json").is_file()

    promotion_service = HumanLoopService(workspace)
    monkeypatch.setattr(miirag_api, "_service_for_current_dataset", lambda: promotion_service)
    promoted = miirag_api.promote_candidate_model(
        "trainer-v1",
        miirag_api.LifecycleActionPayload(reason="regression: bridge end-to-end promotion"),
    )
    assert promoted["status"] == "active"
    assert promotion_service.model_registry.active("yolo-segmentation").version_id == "trainer-v1"


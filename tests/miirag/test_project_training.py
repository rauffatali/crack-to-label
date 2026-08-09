from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.miirag.baseline_training import BaselineTrainingOutcome
from core.miirag.lifecycle import (
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)
from core.miirag.project_training import train_configured_baseline


class ProjectBaselineRetrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        self.workspace = self.dataset / "output" / "miirag"
        self.prepared = self.workspace / "v0_yolo_seg"
        self.prepared.mkdir(parents=True)

        (self.prepared / "data.yaml").write_text("path: .\n", encoding="utf-8")
        (self.prepared / "preparation_report.json").write_text(
            json.dumps({"source_split_digest": "digest"}),
            encoding="utf-8",
        )
        (self.workspace / "mask_semantics.json").write_text("{}\n", encoding="utf-8")
        (self.workspace / "baseline_split.json").write_text("{}\n", encoding="utf-8")

        self.registry = ModelVersionRegistry(self.workspace / "models")
        self.old_version = "generic-binary-masks-yolo11n-seg-v0"
        self.old_checkpoint = self.workspace / "training" / self.old_version / "weights" / "best.pt"
        self.old_checkpoint.parent.mkdir(parents=True)
        self.old_checkpoint.write_bytes(b"old")
        self.registry.register(
            ModelVersionEntry(
                version_id=self.old_version,
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(self.old_checkpoint),
                parent_version=None,
                created_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
                status=ModelVersionStatus.ACTIVE,
                metadata={"baseline": True, "source_split_digest": "digest"},
            )
        )

        self.config = {
            "dataset": {
                "profile": "generic-binary-masks",
                "path": str(self.dataset),
            },
            "dataset_profile": {
                "id": "generic-binary-masks",
                "task": "binary-mask-segmentation",
            },
            "model": {
                "family": "yolo-segmentation",
                "pretrained": "yolo11n-seg.pt",
            },
            "baseline_training": {
                "epochs": 3,
                "image_size": 640,
                "batch_size": 2,
                "device": "cpu",
                "workers": 0,
                "seed": 42,
            },
        }

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    @staticmethod
    def _fake_train(spec, registry: ModelVersionRegistry) -> BaselineTrainingOutcome:
        run_dir = Path(spec.output_dir) / spec.version_id
        checkpoint = run_dir / "weights" / "best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"new")
        report = run_dir / "miirag_baseline_report.json"
        report.write_text(
            json.dumps(
                {
                    "source_split_digest": "digest",
                    "validation_metrics": {"m": 0.5},
                    "untouched_test_metrics": {"m": 0.4},
                }
            ),
            encoding="utf-8",
        )
        entry = ModelVersionEntry(
            version_id=spec.version_id,
            model_family=spec.model_family,
            adapter_id=spec.adapter_id,
            checkpoint_path=str(checkpoint),
            parent_version=None,
            created_at=datetime(2026, 8, 2, tzinfo=timezone.utc),
            status=ModelVersionStatus.ACTIVE,
            metrics={"validation/m": 0.5, "test/m": 0.4},
            metadata={
                "baseline": True,
                "pretrained_checkpoint": spec.pretrained_checkpoint,
                "baseline_report": str(report),
                "source_split_digest": "digest",
            },
        )
        registry.register(entry)
        return BaselineTrainingOutcome(
            checkpoint_path=checkpoint,
            report_path=report,
            validation_metrics={"m": 0.5},
            test_metrics={"m": 0.4},
            registry_entry=entry,
        )

    @staticmethod
    def _fake_mask_evaluation(spec):
        payload = {
            "roles": {
                "validation": {"mean_iou": 0.5},
                "test": {"mean_iou": 0.4},
            }
        }
        Path(spec.output_path).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def test_retrain_creates_new_baseline_and_preserves_old_for_rollback(self) -> None:
        with patch(
            "core.miirag.project_training.train_and_register_baseline",
            side_effect=self._fake_train,
        ), patch(
            "core.miirag.project_training.evaluate_baseline_masks",
            side_effect=self._fake_mask_evaluation,
        ):
            result = train_configured_baseline(self.config, retrain=True)

        self.assertTrue(result.retrained)
        self.assertEqual(result.previous_active_version, self.old_version)
        self.assertEqual(result.version_id, f"{self.old_version}-r2")

        active = self.registry.active("yolo-segmentation")
        self.assertIsNotNone(active)
        assert active is not None
        self.assertEqual(active.version_id, result.version_id)
        self.assertEqual(active.status, ModelVersionStatus.ACTIVE)
        self.assertTrue(active.metadata["baseline"])
        self.assertTrue(active.metadata["baseline_retrain"])
        self.assertEqual(active.metadata["retrained_from"], self.old_version)

        old = self.registry.get(self.old_version)
        self.assertEqual(old.status, ModelVersionStatus.SUPERSEDED)
        self.assertTrue(Path(old.checkpoint_path).is_file())
        self.assertTrue(result.checkpoint_path.is_file())

        restored = self.registry.rollback("yolo-segmentation", target_version=self.old_version)
        self.assertEqual(restored.version_id, self.old_version)
        self.assertEqual(restored.status, ModelVersionStatus.ACTIVE)

    def test_failed_retrain_leaves_existing_active_model_untouched(self) -> None:
        with patch(
            "core.miirag.project_training.train_and_register_baseline",
            side_effect=RuntimeError("training failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                train_configured_baseline(self.config, retrain=True)

        active = self.registry.active("yolo-segmentation")
        self.assertIsNotNone(active)
        assert active is not None
        self.assertEqual(active.version_id, self.old_version)
        self.assertEqual(active.status, ModelVersionStatus.ACTIVE)
        self.assertEqual(len(self.registry.versions()), 1)


if __name__ == "__main__":
    unittest.main()

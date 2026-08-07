"""Tests for reproducible MIIRAG V0 baseline training and registration."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from core.miirag.baseline_training import BaselineTrainingSpec, train_and_register_baseline
from core.miirag.lifecycle import (
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)


class _Result:
    def __init__(self, save_dir: Path | None = None, metrics: dict | None = None):
        self.save_dir = save_dir
        self.results_dict = metrics or {}


class _FakeModel:
    def __init__(self, checkpoint: str, calls: list[tuple[str, str, dict]], fail_test: bool = False):
        self.checkpoint = checkpoint
        self.calls = calls
        self.fail_test = fail_test

    def train(self, **kwargs):
        self.calls.append(("train", self.checkpoint, dict(kwargs)))
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        weights = save_dir / "weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"fake checkpoint")
        return _Result(save_dir=save_dir, metrics={"train/placeholder": 1.0})

    def val(self, **kwargs):
        split = kwargs["split"]
        self.calls.append((f"val:{split}", self.checkpoint, dict(kwargs)))
        if split == "test" and self.fail_test:
            raise RuntimeError("synthetic test failure")
        metrics = {
            "metrics/precision(M)": 0.8 if split == "val" else 0.75,
            "metrics/recall(M)": 0.7 if split == "val" else 0.65,
            "metrics/mAP50(M)": 0.9 if split == "val" else 0.85,
        }
        return _Result(metrics=metrics)


class _Factory:
    def __init__(self, *, fail_test: bool = False):
        self.calls: list[tuple[str, str, dict]] = []
        self.fail_test = fail_test

    def __call__(self, checkpoint: str):
        return _FakeModel(checkpoint, self.calls, fail_test=self.fail_test)


def _prepared(root: Path) -> tuple[Path, Path]:
    prepared = root / "v0_yolo_seg"
    prepared.mkdir()
    data_yaml = prepared / "data.yaml"
    data_yaml.write_text(
        "path: '.'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: crack\n",
        encoding="utf-8",
    )
    report = prepared / "preparation_report.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_count": 10,
                "source_split_digest": "digest-123",
                "class_names": ["crack"],
                "roles": {
                    "train": {"image_count": 6},
                    "validation": {"image_count": 2},
                    "test": {"image_count": 2},
                },
            }
        ),
        encoding="utf-8",
    )
    return data_yaml, report


class BaselineTrainingTests(unittest.TestCase):
    def test_success_uses_best_checkpoint_for_val_and_protected_test_then_registers_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml, prep_report = _prepared(root)
            registry = ModelVersionRegistry(root / "models")
            factory = _Factory()
            when = datetime(2026, 8, 7, 10, 0, tzinfo=timezone.utc)

            outcome = train_and_register_baseline(
                BaselineTrainingSpec(
                    version_id="v0",
                    pretrained_checkpoint="yolo11n-seg.pt",
                    data_config=data_yaml,
                    preparation_report=prep_report,
                    output_dir=root / "training",
                    epochs=3,
                    image_size=320,
                    batch_size=2,
                    device="cpu",
                    seed=42,
                    workers=0,
                ),
                registry,
                model_factory=factory,
                created_at=when,
            )

            self.assertTrue(outcome.checkpoint_path.is_file())
            self.assertEqual(outcome.registry_entry.status, ModelVersionStatus.ACTIVE)
            self.assertEqual(registry.active("yolo-segmentation").version_id, "v0")
            self.assertEqual([item[0] for item in factory.calls], ["train", "val:val", "val:test"])
            self.assertEqual(factory.calls[1][1], str(outcome.checkpoint_path))
            self.assertEqual(factory.calls[2][1], str(outcome.checkpoint_path))

            train_kwargs = factory.calls[0][2]
            self.assertTrue(train_kwargs["val"])
            self.assertTrue(train_kwargs["deterministic"])
            self.assertEqual(train_kwargs["seed"], 42)
            self.assertEqual(train_kwargs["batch"], 2)

            report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["training"]["untouched_test_used_during_training"])
            self.assertEqual(report["training"]["checkpoint_selection_split"], "validation")
            self.assertEqual(report["roles"]["test"]["image_count"], 2)
            self.assertIn("metrics/mAP50(M)", report["untouched_test_metrics"])

    def test_failed_untouched_test_does_not_register_partial_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml, prep_report = _prepared(root)
            registry = ModelVersionRegistry(root / "models")

            with self.assertRaisesRegex(RuntimeError, "synthetic test failure"):
                train_and_register_baseline(
                    BaselineTrainingSpec(
                        version_id="v0",
                        pretrained_checkpoint="yolo11n-seg.pt",
                        data_config=data_yaml,
                        preparation_report=prep_report,
                        output_dir=root / "training",
                        epochs=1,
                    ),
                    registry,
                    model_factory=_Factory(fail_test=True),
                )

            self.assertEqual(registry.versions(), ())

    def test_existing_active_family_blocks_training_before_model_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml, prep_report = _prepared(root)
            registry = ModelVersionRegistry(root / "models")
            registry.register(
                ModelVersionEntry(
                    version_id="existing-v0",
                    model_family="yolo-segmentation",
                    adapter_id="ultralytics-yolo-segmentation",
                    checkpoint_path="existing.pt",
                    parent_version=None,
                    created_at=datetime.now(timezone.utc),
                    status=ModelVersionStatus.ACTIVE,
                )
            )
            factory = _Factory()

            with self.assertRaisesRegex(ValueError, "already has an active version"):
                train_and_register_baseline(
                    BaselineTrainingSpec(
                        version_id="another-v0",
                        pretrained_checkpoint="yolo11n-seg.pt",
                        data_config=data_yaml,
                        preparation_report=prep_report,
                        output_dir=root / "training",
                    ),
                    registry,
                    model_factory=factory,
                )

            self.assertEqual(factory.calls, [])

    def test_invalid_preparation_counts_fail_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml, prep_report = _prepared(root)
            payload = json.loads(prep_report.read_text(encoding="utf-8"))
            payload["roles"]["test"]["image_count"] = 3
            prep_report.write_text(json.dumps(payload), encoding="utf-8")
            factory = _Factory()

            with self.assertRaisesRegex(ValueError, "do not match source_count"):
                train_and_register_baseline(
                    BaselineTrainingSpec(
                        version_id="v0",
                        pretrained_checkpoint="yolo11n-seg.pt",
                        data_config=data_yaml,
                        preparation_report=prep_report,
                        output_dir=root / "training",
                    ),
                    ModelVersionRegistry(root / "models"),
                    model_factory=factory,
                )

            self.assertEqual(factory.calls, [])


if __name__ == "__main__":
    unittest.main()

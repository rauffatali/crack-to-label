"""Tests for MIIRAG candidate validation against the frozen V0 validation set."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core.miirag.candidate_validation import (
    CandidateValidationSpec,
    evaluate_candidate_validation,
)
from core.miirag.lifecycle import (
    ModelVersionEntry,
    ModelVersionRegistry,
    ModelVersionStatus,
)


class _Masks:
    def __init__(self, data):
        self.data = data


class _Result:
    def __init__(self, data=None):
        self.masks = None if data is None else _Masks(data)


class _FakeModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def predict(self, *, source, **kwargs):
        self.calls.append((list(source), dict(kwargs)))
        return [_Result(self.predictions.get(Path(path).stem)) for path in source]


class _Factory:
    def __init__(self, predictions):
        self.predictions = predictions
        self.checkpoints = []
        self.model = None

    def __call__(self, checkpoint):
        self.checkpoints.append(checkpoint)
        self.model = _FakeModel(self.predictions)
        return self.model


def _write_rgb_mask(path: Path) -> None:
    array = np.zeros((4, 4, 3), dtype=np.uint8)
    array[1, 1, :] = 255
    Image.fromarray(array, mode="RGB").save(path)


def _fixture(root: Path):
    (root / "images").mkdir()
    (root / "annotations").mkdir()
    for index in range(1, 7):
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(
            root / "images" / f"{index}.png"
        )
        _write_rgb_mask(root / "annotations" / f"{index}.png")

    split_path = root / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "created_at": "2026-08-07T10:00:00+00:00",
                "source_digest": "split-digest",
                "source_count": 6,
                "config": {
                    "train_fraction": 0.6666666666666666,
                    "validation_fraction": 0.16666666666666666,
                    "test_fraction": 0.16666666666666666,
                    "seed": 42,
                },
                "train": [f"images/{index}.png" for index in range(1, 5)],
                "validation": ["images/5.png"],
                "test": ["images/6.png"],
            }
        ),
        encoding="utf-8",
    )

    profiles = []
    for index in range(1, 7):
        profiles.append(
            {
                "mask": f"annotations/{index}.png",
                "mode": "RGB",
                "size": [4, 4],
                "unique_color_count": 2,
                "background_value": [0, 0, 0],
                "colors": [
                    {"value": [0, 0, 0], "pixel_count": 15},
                    {"value": [255, 255, 255], "pixel_count": 1},
                ],
            }
        )
    semantics_path = root / "mask_semantics.json"
    semantics_path.write_text(
        json.dumps(
            {
                "summary": {
                    "ready_for_conversion": True,
                    "mask_count": 6,
                    "profiled_count": 6,
                },
                "profiles": profiles,
            }
        ),
        encoding="utf-8",
    )

    baseline_checkpoint = root / "v0.pt"
    baseline_checkpoint.write_bytes(b"v0")
    candidate_checkpoint = root / "v1.pt"
    candidate_checkpoint.write_bytes(b"v1")

    baseline_mask_report = root / "miirag_mask_metrics.json"
    baseline_mask_report.write_text(
        json.dumps(
            {
                "version_id": "v0",
                "source_split_digest": "split-digest",
                "roles_evaluated": ["validation", "test"],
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
                        "zero_prediction_count": 1,
                        "mean_iou": 0.0,
                        "global_iou": 0.0,
                        "mean_dice": 0.0,
                        "global_dice": 0.0,
                        "mean_pixel_precision": 0.0,
                        "mean_pixel_recall": 0.0,
                    },
                    "test": {
                        "image_count": 1,
                        "zero_prediction_count": 1,
                        "mean_iou": 0.0,
                        "global_iou": 0.0,
                        "mean_dice": 0.0,
                        "global_dice": 0.0,
                        "mean_pixel_precision": 0.0,
                        "mean_pixel_recall": 0.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    registry = ModelVersionRegistry(root / "models")
    now = datetime(2026, 8, 8, 18, 0, tzinfo=timezone.utc)
    registry.register(
        ModelVersionEntry(
            version_id="v0",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(baseline_checkpoint),
            parent_version=None,
            created_at=now,
            status=ModelVersionStatus.ACTIVE,
        )
    )
    registry.register(
        ModelVersionEntry(
            version_id="v1",
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(candidate_checkpoint),
            parent_version="v0",
            created_at=now,
            status=ModelVersionStatus.CANDIDATE,
        )
    )
    return registry, split_path, semantics_path, baseline_mask_report, candidate_checkpoint


class CandidateValidationTests(unittest.TestCase):
    def test_candidate_uses_only_frozen_validation_and_inherits_v0_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry, split, semantics, baseline_report, checkpoint = _fixture(root)
            exact = np.zeros((1, 4, 4), dtype=np.float32)
            exact[0, 1, 1] = 1.0
            factory = _Factory({"5": exact})
            output = root / "candidate-validation.json"

            report = evaluate_candidate_validation(
                CandidateValidationSpec(
                    dataset_root=root,
                    candidate_version="v1",
                    baseline_mask_report=baseline_report,
                    split_manifest=split,
                    mask_semantics_report=semantics,
                    output_path=output,
                    device="cpu",
                ),
                registry,
                model_factory=factory,
                evaluated_at=datetime(2026, 8, 8, 18, 5, tzinfo=timezone.utc),
            )

            self.assertTrue(output.is_file())
            self.assertEqual(report["validation_image_count"], 1)
            self.assertEqual(report["candidate_validation"]["mean_iou"], 1.0)
            self.assertEqual(report["candidate_minus_baseline"]["mean_iou"], 1.0)
            self.assertEqual(report["promotion_decision"], "not_evaluated")
            self.assertEqual(factory.checkpoints, [str(checkpoint.resolve())])
            self.assertEqual(len(factory.model.calls), 1)
            sources, kwargs = factory.model.calls[0]
            self.assertEqual(len(sources), 1)
            self.assertTrue(sources[0].endswith("5.png"))
            self.assertEqual(kwargs["conf"], 0.25)
            self.assertEqual(kwargs["imgsz"], 640)
            self.assertEqual(kwargs["device"], "cpu")
            self.assertTrue(kwargs["retina_masks"])

    def test_candidate_parent_must_match_active_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry, split, semantics, baseline_report, _ = _fixture(root)
            payload = json.loads(baseline_report.read_text(encoding="utf-8"))
            payload["version_id"] = "other-v0"
            baseline_report.write_text(json.dumps(payload), encoding="utf-8")
            factory = _Factory({})

            with self.assertRaisesRegex(ValueError, "Candidate parent"):
                evaluate_candidate_validation(
                    CandidateValidationSpec(
                        dataset_root=root,
                        candidate_version="v1",
                        baseline_mask_report=baseline_report,
                        split_manifest=split,
                        mask_semantics_report=semantics,
                        output_path=root / "never.json",
                    ),
                    registry,
                    model_factory=factory,
                )
            self.assertEqual(factory.checkpoints, [])


if __name__ == "__main__":
    unittest.main()

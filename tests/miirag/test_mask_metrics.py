"""Tests for project-native MIIRAG raster mask evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core.miirag.mask_metrics import (
    BaselineMaskEvaluationSpec,
    compute_binary_mask_metrics,
    evaluate_baseline_masks,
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
        results = []
        for path in source:
            stem = Path(path).stem
            prediction = self.predictions.get(stem)
            results.append(_Result(prediction))
        return results


class _Factory:
    def __init__(self, predictions):
        self.predictions = predictions
        self.model = None
        self.checkpoints = []

    def __call__(self, checkpoint):
        self.checkpoints.append(checkpoint)
        self.model = _FakeModel(self.predictions)
        return self.model


def _write_rgb_mask(path: Path, foreground: tuple[int, int] = (1, 1)) -> None:
    array = np.zeros((4, 4, 3), dtype=np.uint8)
    array[foreground[1], foreground[0], :] = 255
    Image.fromarray(array, mode="RGB").save(path)


def _fixture(root: Path):
    (root / "images").mkdir()
    (root / "annotations").mkdir()
    for index in range(1, 7):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(root / "images" / f"{index}.png")
        _write_rgb_mask(root / "annotations" / f"{index}.png")

    manifest_path = root / "split.json"
    manifest_path.write_text(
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

    checkpoint = root / "best.pt"
    checkpoint.write_bytes(b"fake checkpoint")
    baseline_path = root / "miirag_baseline_report.json"
    baseline_path.write_text(
        json.dumps(
            {
                "version_id": "v0",
                "model_family": "yolo-segmentation",
                "adapter_id": "ultralytics-yolo-segmentation",
                "checkpoint_path": str(checkpoint),
                "source_split_digest": "split-digest",
                "roles": {
                    "train": {"image_count": 4},
                    "validation": {"image_count": 1},
                    "test": {"image_count": 1},
                },
                "validation_metrics": {"metrics/mAP50(M)": 0.2},
                "untouched_test_metrics": {"metrics/mAP50(M)": 0.1},
            }
        ),
        encoding="utf-8",
    )
    return baseline_path, manifest_path, semantics_path


class MaskMetricsTests(unittest.TestCase):
    def test_binary_metrics_exact_overlap_and_empty_prediction(self):
        truth = np.zeros((3, 3), dtype=bool)
        truth[1, 1] = True
        exact = compute_binary_mask_metrics("exact", truth, truth)
        empty = compute_binary_mask_metrics("empty", truth, np.zeros_like(truth))
        self.assertEqual(exact.iou, 1.0)
        self.assertEqual(exact.dice, 1.0)
        self.assertEqual(empty.iou, 0.0)
        self.assertEqual(empty.dice, 0.0)

    def test_evaluation_uses_validation_and_test_with_fixed_native_mask_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest, semantics = _fixture(root)
            exact = np.zeros((1, 4, 4), dtype=np.float32)
            exact[0, 1, 1] = 1.0
            factory = _Factory({"5": exact, "6": None})
            output = root / "mask_metrics.json"

            report = evaluate_baseline_masks(
                BaselineMaskEvaluationSpec(
                    dataset_root=root,
                    baseline_report=baseline,
                    split_manifest=manifest,
                    mask_semantics_report=semantics,
                    output_path=output,
                    confidence_threshold=0.25,
                    mask_threshold=0.5,
                    image_size=640,
                    device="cpu",
                ),
                model_factory=factory,
                evaluated_at=datetime(2026, 8, 7, 18, 0, tzinfo=timezone.utc),
            )

            self.assertTrue(output.is_file())
            self.assertEqual(report["roles"]["validation"]["mean_iou"], 1.0)
            self.assertEqual(report["roles"]["validation"]["mean_dice"], 1.0)
            self.assertEqual(report["roles"]["test"]["mean_iou"], 0.0)
            self.assertEqual(report["roles"]["test"]["mean_dice"], 0.0)
            self.assertEqual(report["roles"]["test"]["zero_prediction_count"], 1)
            self.assertIn("baseline_report_sha256", report)
            self.assertIn("checkpoint_sha256", report)
            self.assertEqual(len(factory.model.calls), 2)
            for sources, kwargs in factory.model.calls:
                self.assertEqual(len(sources), 1)
                self.assertTrue(kwargs["stream"])
                self.assertTrue(kwargs["retina_masks"])
                self.assertEqual(kwargs["conf"], 0.25)
                self.assertEqual(kwargs["imgsz"], 640)
                self.assertEqual(kwargs["device"], "cpu")

    def test_validation_only_never_runs_test_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest, semantics = _fixture(root)
            exact = np.zeros((1, 4, 4), dtype=np.float32)
            exact[0, 1, 1] = 1.0
            factory = _Factory({"5": exact})

            report = evaluate_baseline_masks(
                BaselineMaskEvaluationSpec(
                    dataset_root=root,
                    baseline_report=baseline,
                    split_manifest=manifest,
                    mask_semantics_report=semantics,
                    output_path=root / "validation.json",
                    roles=("validation",),
                ),
                model_factory=factory,
            )

            self.assertEqual(report["roles_evaluated"], ["validation"])
            self.assertNotIn("test", report["roles"])
            self.assertEqual(len(factory.model.calls), 1)
            self.assertTrue(factory.model.calls[0][0][0].endswith("5.png"))

    def test_digest_mismatch_fails_before_model_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest, semantics = _fixture(root)
            payload = json.loads(baseline.read_text(encoding="utf-8"))
            payload["source_split_digest"] = "wrong"
            baseline.write_text(json.dumps(payload), encoding="utf-8")
            factory = _Factory({})

            with self.assertRaisesRegex(ValueError, "different source digests"):
                evaluate_baseline_masks(
                    BaselineMaskEvaluationSpec(
                        dataset_root=root,
                        baseline_report=baseline,
                        split_manifest=manifest,
                        mask_semantics_report=semantics,
                        output_path=root / "never.json",
                    ),
                    model_factory=factory,
                )
            self.assertEqual(factory.checkpoints, [])

    def test_native_mask_shape_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, manifest, semantics = _fixture(root)
            wrong_shape = np.ones((1, 2, 2), dtype=np.float32)
            factory = _Factory({"5": wrong_shape, "6": wrong_shape})

            with self.assertRaisesRegex(ValueError, "Predicted mask shape"):
                evaluate_baseline_masks(
                    BaselineMaskEvaluationSpec(
                        dataset_root=root,
                        baseline_report=baseline,
                        split_manifest=manifest,
                        mask_semantics_report=semantics,
                        output_path=root / "never.json",
                    ),
                    model_factory=factory,
                )


if __name__ == "__main__":
    unittest.main()

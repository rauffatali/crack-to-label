from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.miirag.splits import DatasetSplitConfig, build_split_manifest
from core.miirag.yolo_dataset import (
    convert_binary_mask_to_yolo,
    mask_semantics_digest,
    prepare_yolo_segmentation_dataset,
    verify_binary_black_white_semantics,
)


def _semantics(mask_ids: list[str], *, foreground=(255, 255, 255)) -> dict:
    profiles = []
    for mask_id in mask_ids:
        profiles.append({
            "mask": mask_id, "mode": "RGB", "size": [8, 8], "unique_color_count": 2,
            "background_value": [0, 0, 0], "foreground_pixel_count": 16, "foreground_ratio": 0.25,
            "colors": [{"value": [0, 0, 0], "pixel_count": 48}, {"value": list(foreground), "pixel_count": 16}],
        })
    return {"summary": {"mask_count": len(mask_ids), "profiled_count": len(mask_ids), "unreadable_count": 0, "high_color_mask_count": 0, "ready_for_conversion": True}, "profiles": profiles}


class YoloDatasetPreparationTests(unittest.TestCase):
    def test_verified_binary_semantics_require_black_and_white(self):
        report = _semantics(["annotations/1.png", "annotations/2.png", "annotations/3.png"])
        result = verify_binary_black_white_semantics(report, expected_count=3)
        self.assertEqual(result["background"], "[0,0,0]")
        self.assertEqual(result["foreground"], "[255,255,255]")
        self.assertEqual(len(result["semantics_digest"]), 64)

    def test_wrong_foreground_color_is_rejected(self):
        with self.assertRaises(ValueError):
            verify_binary_black_white_semantics(_semantics(["annotations/1.png"], foreground=(1, 1, 1)))

    def test_semantics_digest_ignores_report_generation_metadata(self):
        report = _semantics(["annotations/1.png"]); report["generated_at"] = "first"
        first = mask_semantics_digest(report); report["generated_at"] = "second"
        self.assertEqual(first, mask_semantics_digest(report))

    def test_vectorization_audit_measures_retention_and_fragmentation(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[4:14, 4:14] = 1
        mask[20:25, 20:25] = 1
        mask[30, 30] = 1  # tiny component that cannot form a polygon
        converted = convert_binary_mask_to_yolo(mask)
        self.assertEqual(converted.source_foreground_pixels, 126)
        self.assertGreaterEqual(converted.component_count, 3)
        self.assertGreaterEqual(converted.tiny_component_count, 1)
        self.assertGreaterEqual(converted.usable_contours, 2)
        self.assertGreaterEqual(converted.retained_foreground_ratio, 0.95)
        self.assertLessEqual(converted.polygon_iou, 1.0)

    def test_preparation_uses_frozen_roles_and_writes_yolo_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"; (root / "images").mkdir(parents=True); (root / "annotations").mkdir()
            image_ids = [f"images/{idx}.png" for idx in range(1, 7)]
            mask_ids = [f"annotations/{idx}.png" for idx in range(1, 7)]
            for idx in range(1, 7):
                Image.new("RGB", (8, 8), (30, 30, 30)).save(root / f"images/{idx}.png")
                mask = np.zeros((8, 8, 3), dtype=np.uint8); mask[2:6, 2:6] = 255
                Image.fromarray(mask, mode="RGB").save(root / f"annotations/{idx}.png")
            manifest = build_split_manifest(image_ids, DatasetSplitConfig(train_fraction=0.5, validation_fraction=1 / 3, test_fraction=1 / 6, seed=42))
            output = root / "output" / "miirag" / "v0_yolo_seg"
            fake_conversion = type("Converted", (), {
                "lines": ("0 0.25000000 0.25000000 0.75000000 0.25000000 0.75000000 0.75000000",),
                "usable_contours": 1, "dropped_contours": 0, "polygon_iou": 1.0,
                "source_foreground_pixels": 16, "reconstructed_foreground_pixels": 16,
                "foreground_retained_pixels": 16, "retained_foreground_ratio": 1.0,
                "reconstructed_area_ratio": 1.0, "component_pixel_areas": (16,), "component_count": 1,
                "tiny_component_count": 0, "high_fragmentation": False,
            })()
            with patch("core.miirag.yolo_dataset.convert_binary_mask_to_yolo", return_value=fake_conversion):
                report = prepare_yolo_segmentation_dataset(root, manifest, _semantics(mask_ids), output)
            self.assertEqual(report["source_count"], 6)
            self.assertEqual(report["roles"]["train"]["image_count"], len(manifest.train))
            self.assertEqual(report["roles"]["validation"]["image_count"], len(manifest.validation))
            self.assertEqual(report["roles"]["test"]["image_count"], len(manifest.test))
            self.assertEqual(report["vectorization_audit"]["generated_instance_count"], 6)
            self.assertEqual(report["vectorization_audit"]["foreground_retention_mean"], 1.0)
            self.assertEqual(len(report["vectorization_audit"]["images"]), 6)
            self.assertTrue((output / "vectorization_audit.json").is_file())
            self.assertEqual(len(list((output / "images/train").glob("*.png"))), len(manifest.train))
            self.assertEqual(len(list((output / "images/val").glob("*.png"))), len(manifest.validation))
            self.assertEqual(len(list((output / "images/test").glob("*.png"))), len(manifest.test))
            self.assertEqual(len(list((output / "labels/train").glob("*.txt"))), len(manifest.train))
            data_yaml = (output / "data.yaml").read_text(encoding="utf-8")
            for expected in ("train: images/train", "val: images/val", "test: images/test", "0: crack"):
                self.assertIn(expected, data_yaml)

    def test_existing_output_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"; root.mkdir(); output = root / "prepared"; output.mkdir()
            manifest = build_split_manifest(["images/1.png", "images/2.png", "images/3.png"])
            with self.assertRaises(FileExistsError):
                prepare_yolo_segmentation_dataset(root, manifest, _semantics(["annotations/1.png", "annotations/2.png", "annotations/3.png"]), output)


if __name__ == "__main__":
    unittest.main()

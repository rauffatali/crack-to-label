"""Regression tests for Trainer segmentation geometry preservation."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import core.trainer.segmentation_geometry as geometry
from core.trainer.planning import DERIVED_FROM_INSTANCE_MASK, DERIVED_FROM_POLYGON
from core.trainer.segmentation_geometry import (
    SegmentationGeometryError,
    load_segmentation_objects,
    polygon_area,
    vectorize_binary_mask,
)


class SegmentationGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        with geometry._VECTOR_CACHE_LOCK:
            geometry._VECTOR_CACHE.clear()

    def test_binary_mask_becomes_polygons_not_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask_path = root / "mask.png"
            mask = np.zeros((20, 30), dtype=np.uint8)
            mask[4:9, 3:12] = 255
            mask[12:17, 18:27] = 255
            Image.fromarray(mask).save(mask_path)
            polygons = vectorize_binary_mask(mask_path, width=30, height=20)
        self.assertEqual(len(polygons), 2)
        self.assertTrue(all(len(polygon) >= 4 for polygon in polygons))
        self.assertTrue(all(polygon_area(polygon) > 0 for polygon in polygons))
        self.assertTrue(all(len(point) == 2 for polygon in polygons for point in polygon))

    def test_vectorization_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 6:26] = 255
            Image.fromarray(mask).save(path)
            first = vectorize_binary_mask(path, width=32, height=32)
            second = vectorize_binary_mask(path, width=32, height=32)
        self.assertEqual(first, second)

    def test_vectorization_cache_reuses_unchanged_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:24, 6:26] = 255
            Image.fromarray(mask).save(path)
            original = geometry._binary_foreground
            calls = 0

            def counted(*args, **kwargs):
                nonlocal calls
                calls += 1
                return original(*args, **kwargs)

            with patch.object(geometry, "_binary_foreground", side_effect=counted):
                first = vectorize_binary_mask(path, width=32, height=32)
                second = vectorize_binary_mask(path, width=32, height=32)

        self.assertEqual(first, second)
        self.assertEqual(calls, 1)

    def test_vectorization_cache_invalidates_when_mask_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            first_mask = np.zeros((32, 32), dtype=np.uint8)
            first_mask[4:12, 4:12] = 255
            Image.fromarray(first_mask).save(path)
            original = geometry._binary_foreground
            calls = 0

            def counted(*args, **kwargs):
                nonlocal calls
                calls += 1
                return original(*args, **kwargs)

            with patch.object(geometry, "_binary_foreground", side_effect=counted):
                first = vectorize_binary_mask(path, width=32, height=32)
                before = path.stat().st_mtime_ns
                second_mask = np.zeros((32, 32), dtype=np.uint8)
                second_mask[16:28, 16:28] = 255
                Image.fromarray(second_mask).save(path)
                os.utime(path, ns=(before + 2_000_000_000, before + 2_000_000_000))
                second = vectorize_binary_mask(path, width=32, height=32)

        self.assertEqual(calls, 2)
        self.assertNotEqual(first, second)

    def test_multivalue_mask_is_rejected_instead_of_thresholded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.zeros((10, 10), dtype=np.uint8)
            mask[1:4, 1:4] = 64
            mask[5:8, 5:8] = 255
            Image.fromarray(mask).save(path)
            with self.assertRaisesRegex(SegmentationGeometryError, "not binary"):
                vectorize_binary_mask(path, width=10, height=10)

    def test_binary_mask_without_zero_background_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.full((10, 10), 64, dtype=np.uint8)
            mask[5:, :] = 255
            Image.fromarray(mask).save(path)
            with self.assertRaisesRegex(SegmentationGeometryError, "no zero-valued background"):
                vectorize_binary_mask(path, width=10, height=10)

    def test_rgb_binary_mask_with_black_background_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.zeros((12, 12, 3), dtype=np.uint8)
            mask[2:10, 3:9] = (255, 10, 10)
            Image.fromarray(mask).save(path)
            polygons = vectorize_binary_mask(path, width=12, height=12)
        self.assertEqual(len(polygons), 1)
        self.assertGreater(polygon_area(polygons[0]), 0)

    def test_yolo_segmentation_polygon_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            Image.new("RGB", (100, 80), "white").save(root / "images" / "a.png")
            (root / "labels" / "a.txt").write_text(
                "0 0.10 0.10 0.80 0.10 0.70 0.70 0.20 0.60\n",
                encoding="utf-8",
            )
            objects, source_kind, _path = load_segmentation_objects(
                dataset_root=root,
                rel_path="images/a.png",
                annotation_source="source_dataset",
                provenance=DERIVED_FROM_POLYGON,
                class_labels=["crack"],
                width=100,
                height=80,
            )
        self.assertEqual(source_kind, "YOLO_SEG")
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].class_name, "crack")
        self.assertEqual(len(objects[0].polygon_xy_pixels), 4)
        self.assertGreater(polygon_area(objects[0].polygon_xy_pixels), 0)

    def test_source_binary_mask_uses_mask_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.new("RGB", (20, 20), "white").save(root / "images" / "a.png")
            mask = np.zeros((20, 20), dtype=np.uint8)
            mask[5:15, 6:14] = 255
            Image.fromarray(mask).save(root / "masks" / "a.png")
            objects, source_kind, _path = load_segmentation_objects(
                dataset_root=root,
                rel_path="images/a.png",
                annotation_source="source_dataset",
                provenance=DERIVED_FROM_INSTANCE_MASK,
                class_labels=["crack"],
                width=20,
                height=20,
            )
        self.assertEqual(source_kind, "IMAGE_MASK")
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].provenance, DERIVED_FROM_INSTANCE_MASK)


if __name__ == "__main__":
    unittest.main()

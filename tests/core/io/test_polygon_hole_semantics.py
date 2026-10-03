"""Characterize where single-ring polygons preserve or fill mask holes.

These tests compare external-contour conversion with the original mask.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.io.data_loader import load_coco_annotations, load_yolo_annotations
from core.io.export import (
    export_annotations_to_coco,
    export_annotations_to_metadata_json,
    export_annotations_to_voc,
    export_annotations_to_yolo,
)
from core.io.utils import polygons_to_binary_mask
from core.services.mask import polygons_from_instance_mask, polygons_from_mask


SIZE = 64
LABEL = "damage"


def _blank(dtype=np.uint8) -> np.ndarray:
    return np.zeros((SIZE, SIZE), dtype=dtype)


def _solid_rectangle() -> np.ndarray:
    mask = _blank()
    mask[6:58, 6:58] = 1
    return mask


def _ring() -> np.ndarray:
    mask = _solid_rectangle()
    mask[20:44, 20:44] = 0
    return mask


def _multiple_holes() -> np.ndarray:
    mask = _solid_rectangle()
    mask[14:24, 14:24] = 0
    mask[34:48, 32:46] = 0
    return mask


def _nested() -> np.ndarray:
    mask = _ring()
    mask[28:36, 28:36] = 1
    return mask


def _reconstruct(mask: np.ndarray) -> tuple[list, np.ndarray]:
    polygons = polygons_from_mask(mask, min_area=0, simplify_factor=0.0)
    reconstructed = polygons_to_binary_mask(
        polygons, mask.shape[1], mask.shape[0], output_value=1
    )
    return polygons, reconstructed.astype(bool)


def _metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict[str, float | int]:
    source = original.astype(bool)
    result = reconstructed.astype(bool)
    intersection = int(np.count_nonzero(source & result))
    union = int(np.count_nonzero(source | result))
    return {
        "original_area": int(np.count_nonzero(source)),
        "reconstructed_area": int(np.count_nonzero(result)),
        "incorrectly_filled": int(np.count_nonzero(result & ~source)),
        "lost_foreground": int(np.count_nonzero(source & ~result)),
        "iou": intersection / union if union else 1.0,
    }


def _component_count(mask: np.ndarray) -> int:
    count, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return count - 1


class PolygonHoleSemanticsTests(unittest.TestCase):
    def test_solid_region_remains_equivalent(self):
        source = _solid_rectangle()
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(_metrics(source, reconstructed), {
            "original_area": 2704,
            "reconstructed_area": 2704,
            "incorrectly_filled": 0,
            "lost_foreground": 0,
            "iou": 1.0,
        })

    def test_concave_solid_region_remains_equivalent(self):
        source = _blank()
        source[8:52, 8:22] = 1
        source[36:52, 8:52] = 1
        _, reconstructed = _reconstruct(source)
        self.assertEqual(_metrics(source, reconstructed)["iou"], 1.0)

    def test_disconnected_components_remain_separate(self):
        source = _blank()
        source[5:18, 6:20] = 1
        source[38:57, 39:59] = 1
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(len(polygons), 2)
        self.assertEqual(_component_count(source), 2)
        self.assertEqual(_component_count(reconstructed), 2)
        self.assertEqual(_metrics(source, reconstructed)["iou"], 1.0)

    def test_ring_loses_enclosed_hole_with_quantified_iou(self):
        source = _ring()
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(_metrics(source, reconstructed), {
            "original_area": 2128,
            "reconstructed_area": 2704,
            "incorrectly_filled": 576,
            "lost_foreground": 0,
            "iou": 2128 / 2704,
        })

    def test_multiple_holes_are_filled(self):
        source = _multiple_holes()
        _, reconstructed = _reconstruct(source)
        self.assertEqual(_metrics(source, reconstructed), {
            "original_area": 2408,
            "reconstructed_area": 2704,
            "incorrectly_filled": 296,
            "lost_foreground": 0,
            "iou": 2408 / 2704,
        })

    def test_nested_foreground_background_foreground_topology_is_not_preserved(self):
        source = _nested()
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(_component_count(source), 2)
        self.assertEqual(_component_count(reconstructed), 1)
        self.assertEqual(_metrics(source, reconstructed), {
            "original_area": 2192,
            "reconstructed_area": 2704,
            "incorrectly_filled": 512,
            "lost_foreground": 0,
            "iou": 2192 / 2704,
        })

    def test_small_background_island_is_also_filled(self):
        source = _solid_rectangle()
        source[30:33, 30:33] = 0
        _, reconstructed = _reconstruct(source)
        metrics = _metrics(source, reconstructed)
        self.assertEqual(metrics["incorrectly_filled"], 9)
        self.assertAlmostEqual(metrics["iou"], 2695 / 2704)

    def test_class_valued_mask_uses_the_same_external_contour_semantics(self):
        source = (_ring() * 2).astype(np.uint8)
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(set(np.unique(source)), {0, 2})
        self.assertEqual(len(polygons), 1)
        self.assertEqual(_metrics(source, reconstructed)["incorrectly_filled"], 576)

    def test_instance_valued_mask_keeps_instance_id_but_not_hole(self):
        source = (_ring() * 1).astype(np.uint8)
        polygons, labels, instance_ids = polygons_from_instance_mask(
            source, [LABEL], "fallback", min_area=0, simplify_factor=0.0
        )
        reconstructed = polygons_to_binary_mask(polygons, SIZE, SIZE, output_value=1)
        self.assertEqual(labels, [LABEL])
        self.assertEqual(instance_ids, [1])
        self.assertEqual(_metrics(source, reconstructed)["incorrectly_filled"], 576)

    def test_raster_storage_preserves_hole_pixels(self):
        source = _ring().astype(np.uint8) * 255
        with tempfile.TemporaryDirectory(prefix="ctl-hole-raster-") as tmp:
            path = Path(tmp) / "ring.png"
            Image.fromarray(source, mode="L").save(path)
            loaded = np.asarray(Image.open(path))
        self.assertTrue(np.array_equal(source, loaded))
        self.assertEqual(int(loaded[30, 30]), 0)

    def test_polygon_rasterization_normally_fills_its_single_ring(self):
        polygon = [[(6, 6), (57, 6), (57, 57), (6, 57)]]
        reconstructed = polygons_to_binary_mask(polygon, SIZE, SIZE, output_value=1)
        self.assertEqual(int(reconstructed[30, 30]), 1)
        self.assertEqual(int(np.count_nonzero(reconstructed)), 2704)

    def test_coco_polygon_round_trip_does_not_encode_a_hole_role(self):
        source = _ring()
        polygons = polygons_from_mask(source, simplify_factor=0.0)
        with tempfile.TemporaryDirectory(prefix="ctl-hole-coco-") as tmp:
            root = Path(tmp)
            image = root / "images" / "fixture.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (SIZE, SIZE)).save(image)
            out = root / "output" / "instance" / "coco"
            annotations = {str(image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [LABEL]}}
            self.assertTrue(export_annotations_to_coco(annotations, str(out), [LABEL], ["images/fixture.png"], str(root), include_segmentation=True))
            payload = json.loads((out / "_annotations.coco.json").read_text())
            segmentation = payload["annotations"][0]["segmentation"]
            self.assertIsInstance(segmentation, list)
            self.assertEqual(len(segmentation), 1)
            _, _, loaded, _ = load_coco_annotations(str(out / "_annotations.coco.json"), "images/fixture.png")
        reconstructed = polygons_to_binary_mask(loaded, SIZE, SIZE, output_value=1)
        self.assertEqual(_metrics(source, reconstructed)["incorrectly_filled"], 576)

    def test_yolo_polygon_round_trip_does_not_encode_a_hole_role(self):
        source = _ring()
        polygons = polygons_from_mask(source, simplify_factor=0.0)
        with tempfile.TemporaryDirectory(prefix="ctl-hole-yolo-") as tmp:
            out = Path(tmp) / "output"
            annotations = {"fixture.png": {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [LABEL]}}
            self.assertTrue(export_annotations_to_yolo(annotations, str(out), SIZE, SIZE, [LABEL], include_segmentation=True))
            _, _, loaded, _ = load_yolo_annotations(str(out / "mask" / "yolo" / "fixture.txt"), SIZE, SIZE, [LABEL], labels_from_dataset=True)
        reconstructed = polygons_to_binary_mask(loaded, SIZE, SIZE, output_value=1)
        self.assertEqual(_metrics(source, reconstructed)["incorrectly_filled"], 576)

    def test_voc_polygon_masks_fill_holes_but_direct_raster_does_not(self):
        source = _ring()
        polygons = polygons_from_mask(source, simplify_factor=0.0)
        with tempfile.TemporaryDirectory(prefix="ctl-hole-voc-") as tmp:
            root = Path(tmp)
            image = root / "images" / "fixture.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (SIZE, SIZE)).save(image)
            annotations = {str(image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [LABEL]}}
            self.assertTrue(export_annotations_to_voc(annotations, str(root / "output" / "bbox" / "voc"), [LABEL], str(root), include_segmentation=True))
            class_mask = np.asarray(Image.open(root / "output" / "mask" / "voc" / "SegmentationClass" / "fixture.png"))
            direct_path = root / "direct.png"
            Image.fromarray(source.astype(np.uint8), mode="L").save(direct_path)
            direct = np.asarray(Image.open(direct_path))
        self.assertNotEqual(int(class_mask[30, 30]), 0)
        self.assertEqual(int(direct[30, 30]), 0)

    def test_native_metadata_records_only_the_single_polygon_ring(self):
        source = _ring()
        polygons = polygons_from_mask(source, simplify_factor=0.0)
        with tempfile.TemporaryDirectory(prefix="ctl-hole-metadata-") as tmp:
            root = Path(tmp)
            image = root / "images" / "fixture.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (SIZE, SIZE)).save(image)
            output = root / "output" / "METADATA.json"
            annotations = {"": {str(image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [LABEL]}}}
            self.assertTrue(export_annotations_to_metadata_json(str(root), {"": ["images/fixture.png"]}, annotations, str(output)))
            record = json.loads(output.read_text())["annotations"][0]
        self.assertEqual(record["annotation_format"], "instance_mask")
        self.assertEqual(record["geometry"]["polygon"], [[float(x), float(y)] for x, y in polygons[0]])
        self.assertNotIn("holes", record["geometry"])

    def test_non_hole_round_trip_guarantee_remains_valid(self):
        source = _solid_rectangle()
        polygons, reconstructed = _reconstruct(source)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(_metrics(source, reconstructed)["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()

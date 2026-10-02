"""Disposable semantic round-trip checks for active annotation formats.

The fixtures in this module are intentionally small and synthetic.  Assertions
compare canonical meaning (class, geometry, image identity and metadata), not
the byte representation of generated files.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.io.data_loader import (
    find_annotation_files,
    find_output_annotation_files,
    load_coco_annotations,
    load_voc_annotations,
    load_yolo_annotations,
)
from core.io.export import (
    export_annotations_to_coco,
    export_annotations_to_metadata_json,
    export_annotations_to_voc,
    export_annotations_to_yolo,
    export_mask_from_polygons,
    sync_dataset_exports,
)
from core.io.utils import polygons_to_instance_mask, polygons_to_multiclass_mask
from core.services.mask import polygons_from_mask


CLASSES = ["longitudinal_crack", "transverse_crack", "pothole"]
W, H = 37, 29


def _polygon_key(poly, quantum=1e-3):
    points = tuple((round(float(x) / quantum), round(float(y) / quantum)) for x, y in poly)
    variants = []
    for seq in (points, tuple(reversed(points))):
        variants.extend(seq[i:] + seq[:i] for i in range(len(seq)))
    return min(variants)


def _write_image(root: Path, rel: str, size=(W, H)) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (80, 90, 100)).save(path)
    return path


class FormatRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ctl-roundtrip-")
        self.root = Path(self.tmp.name)
        self.image = _write_image(self.root, "images/fixture.png")

    def tearDown(self):
        self.tmp.cleanup()

    def test_coco_bbox_multi_class_multi_instance_and_empty_image(self):
        empty = _write_image(self.root, "images/empty.png")
        annotations = {
            str(self.image): {
                "boxes": [[0, 0, 10, 8], [12, 4, 28, 21], [1, 11, 5, 27]],
                "labels": [CLASSES[0], CLASSES[1], CLASSES[0]],
                "polygons": [],
                "polygon_labels": [],
            }
        }
        out = self.root / "output" / "bbox" / "coco"
        self.assertTrue(export_annotations_to_coco(annotations, str(out), CLASSES, ["images/fixture.png", "images/empty.png"], str(self.root), include_segmentation=False))
        payload = json.loads((out / "_annotations.coco.json").read_text())
        self.assertEqual({i["file_name"] for i in payload["images"]}, {"images/fixture.png", "images/empty.png"})
        boxes, labels, _, _ = load_coco_annotations(str(out / "_annotations.coco.json"), "images/fixture.png")
        self.assertEqual(len(boxes), 3)
        self.assertEqual(sorted(labels), sorted([CLASSES[0], CLASSES[1], CLASSES[0]]))
        self.assertEqual(sorted(map(tuple, boxes)), sorted([(0, 0, 10, 8), (12, 4, 28, 21), (1, 11, 5, 27)]))

    def test_disposable_fixture_matrix_covers_required_image_shapes(self):
        fixtures = {
            "empty.png": (37, 29),
            "one-box.png": (37, 29),
            "multi-box.png": (37, 29),
            "same-class.png": (37, 29),
            "polygons.png": (37, 29),
            "mixed.png": (37, 29),
            "boundary.png": (37, 29),
            "fractional.png": (37, 29),
            "unusual-wide.png": (53, 17),
            "metadata.png": (37, 29),
        }
        for name, size in fixtures.items():
            path = _write_image(self.root, f"images/{name}", size)
            with Image.open(path) as image:
                self.assertEqual(image.size, size)
        self.assertEqual(len(fixtures), 10)

    def test_coco_polygon_rotation_winding_and_instance_separation(self):
        polygons = [
            [(3.2, 4.1), (15.4, 4.1), (15.4, 17.7), (3.2, 17.7)],
            [(20.0, 2.0), (28.0, 8.0), (24.0, 18.0)],
        ]
        annotations = {str(self.image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [CLASSES[0], CLASSES[1]], "polygon_instance_ids": [11, 12]}}
        out = self.root / "output" / "instance" / "coco"
        self.assertTrue(export_annotations_to_coco(annotations, str(out), CLASSES, ["images/fixture.png"], str(self.root), include_segmentation=True))
        _, _, loaded, loaded_labels = load_coco_annotations(str(out / "_annotations.coco.json"), "images/fixture.png")
        self.assertEqual(sorted(loaded_labels), sorted([CLASSES[0], CLASSES[1]]))
        self.assertEqual(sorted(_polygon_key(p) for p in loaded), sorted(_polygon_key(p) for p in polygons))

    def test_yolo_bbox_non_square_boundary_and_class_order(self):
        annotations = {str(self.image): {"boxes": [[0, 0, W, H], [2.3, 4.7, 11.8, 17.2]], "labels": [CLASSES[2], CLASSES[0]], "polygons": [], "polygon_labels": []}}
        out = self.root / "output"
        self.assertTrue(export_annotations_to_yolo(annotations, str(out), W, H, CLASSES, include_segmentation=False))
        path = out / "bbox" / "yolo" / "fixture.txt"
        boxes, labels, _, _ = load_yolo_annotations(str(path), W, H, CLASSES, labels_from_dataset=True)
        self.assertEqual(labels, [CLASSES[2], CLASSES[0]])
        self.assertEqual(boxes[0], [0, 0, W, H])
        self.assertEqual(len(boxes), 2)
        self.assertTrue(all(abs(a - b) <= 1.0 for a, b in zip(boxes[1], [2.3, 4.7, 11.8, 17.2])))

    def test_yolo_segmentation_round_trip_preserves_instances(self):
        polygons = [[(1.2, 2.4), (9.3, 2.4), (9.3, 11.1)], [(21.0, 20.0), (31.0, 20.0), (26.0, 27.0)]]
        annotations = {str(self.image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [CLASSES[0], CLASSES[2]]}}
        out = self.root / "output"
        self.assertTrue(export_annotations_to_yolo(annotations, str(out), W, H, CLASSES, include_segmentation=True))
        path = out / "mask" / "yolo" / "fixture.txt"
        _, _, loaded, labels = load_yolo_annotations(str(path), W, H, CLASSES, labels_from_dataset=True)
        self.assertEqual(sorted(labels), sorted([CLASSES[0], CLASSES[2]]))
        self.assertEqual(len(loaded), 2)
        for actual, expected in zip(sorted(loaded, key=lambda p: min(x for x, _ in p)), sorted(polygons, key=lambda p: min(x for x, _ in p))):
            self.assertEqual(_polygon_key(actual, 0.01), _polygon_key(expected, 0.01))

    def test_voc_bbox_boundary_convention_and_dimensions(self):
        box = [0, 0, W - 1, H - 1]
        annotations = {str(self.image): {"boxes": [box, [5, 6, 9, 12]], "labels": [CLASSES[1], CLASSES[2]], "polygons": [], "polygon_labels": []}}
        self.assertTrue(export_annotations_to_voc(annotations, str(self.root / "output" / "bbox" / "voc"), CLASSES, str(self.root), include_segmentation=False))
        xml = self.root / "output" / "bbox" / "voc" / "fixture.xml"
        boxes, labels, _, _ = load_voc_annotations(str(xml))
        self.assertEqual(labels, [CLASSES[1], CLASSES[2]])
        self.assertEqual(boxes, [box, [5, 6, 9, 12]])
        root = ET.parse(xml).getroot()
        self.assertEqual((W, H), (int(root.findtext("size/width")), int(root.findtext("size/height"))))

    def test_voc_segmentation_class_and_object_masks_preserve_disconnected_instances(self):
        polygons = [[(1, 1), (8, 1), (8, 7), (1, 7)], [(20, 20), (28, 20), (28, 26), (20, 26)]]
        annotations = {str(self.image): {"boxes": [], "labels": [], "polygons": polygons, "polygon_labels": [CLASSES[0], CLASSES[0]]}}
        self.assertTrue(export_annotations_to_voc(annotations, str(self.root / "output" / "bbox" / "voc"), CLASSES, str(self.root), include_segmentation=True))
        xml = self.root / "output" / "bbox" / "voc" / "fixture.xml"
        cls_mask = self.root / "output" / "mask" / "voc" / "SegmentationClass" / "fixture.png"
        obj_mask = self.root / "output" / "mask" / "voc" / "SegmentationObject" / "fixture.png"
        _, _, cls_polys, cls_labels = load_voc_annotations(str(xml), str(cls_mask))
        _, _, obj_polys, obj_labels = load_voc_annotations(str(xml), str(obj_mask))
        self.assertEqual(len(cls_polys), 2)
        self.assertEqual(cls_labels, [CLASSES[0], CLASSES[0]])
        self.assertEqual(len(obj_polys), 2)
        self.assertEqual(obj_labels, [CLASSES[0], CLASSES[0]])

    def test_raster_masks_preserve_dimensions_and_components_but_not_private_labels(self):
        polygons = [[(2, 2), (7, 2), (7, 8), (2, 8)], [(20, 15), (27, 15), (27, 23), (20, 23)]]
        path = self.root / "output" / "mask" / "multiclass_mask" / "fixture.png"
        self.assertTrue(export_mask_from_polygons(polygons, [CLASSES[0], CLASSES[1]], CLASSES, W, H, str(path), mask_type="multiclass"))
        arr = np.array(Image.open(path))
        self.assertEqual(arr.shape, (H, W))
        self.assertEqual(set(np.unique(arr)) - {0}, {1, 2})
        self.assertEqual(len(polygons_from_mask(arr, simplify_factor=0.0)), 2)
        inst = polygons_to_instance_mask(polygons, W, H)
        self.assertEqual(set(np.unique(inst)) - {0}, {1, 2})

    @unittest.expectedFailure
    def test_multiclass_mask_rejects_unknown_damage_with_value_error(self):
        polygon = [[(2, 2), (7, 2), (7, 8)]]
        with self.assertRaisesRegex(ValueError, "Unsupported polygon label.*unknown_damage"):
            polygons_to_multiclass_mask(
                polygon,
                ["unknown_damage"],
                CLASSES,
                W,
                H,
            )

    @unittest.expectedFailure
    def test_export_mask_rejects_unknown_damage_without_writing(self):
        polygon = [[(2, 2), (7, 2), (7, 8)]]
        path = self.root / "output" / "mask" / "multiclass_mask" / "unsupported.png"
        message = StringIO()
        with redirect_stdout(message):
            export_succeeded = export_mask_from_polygons(
                polygon,
                ["unknown_damage"],
                CLASSES,
                W,
                H,
                str(path),
                mask_type="multiclass",
            )

        self.assertFalse(export_succeeded)
        self.assertIn("unknown_damage", message.getvalue())
        self.assertFalse(path.exists())

    def test_multiclass_export_preserves_explicit_empty_background(self):
        path = self.root / "output" / "mask" / "multiclass_mask" / "background.png"
        self.assertTrue(
            export_mask_from_polygons(
                [],
                [],
                CLASSES,
                W,
                H,
                str(path),
                mask_type="multiclass",
            )
        )
        arr = np.array(Image.open(path))
        self.assertEqual(set(np.unique(arr)), {0})

    def test_multiclass_export_preserves_known_class(self):
        polygon = [[(3, 4), (10, 4), (10, 10)]]
        path = self.root / "output" / "mask" / "multiclass_mask" / "known.png"
        self.assertTrue(
            export_mask_from_polygons(
                polygon,
                [CLASSES[0]],
                CLASSES,
                W,
                H,
                str(path),
                mask_type="multiclass",
            )
        )
        arr = np.array(Image.open(path))
        self.assertEqual(int(arr[6, 6]), 1)
        self.assertEqual(set(np.unique(arr)), {0, 1})

    @unittest.expectedFailure
    def test_multiclass_mask_rejects_ignore_with_value_error(self):
        polygon = [[(2, 2), (7, 2), (7, 8)]]
        with self.assertRaisesRegex(ValueError, "Unsupported polygon label.*ignore"):
            polygons_to_multiclass_mask(
                polygon,
                ["ignore"],
                CLASSES,
                W,
                H,
            )

    def test_metadata_provenance_is_sidecar_only(self):
        data = {"boxes": [[2, 3, 9, 10]], "labels": [CLASSES[0]], "box_provenance": [{"origin": "ai", "ai_assisted": True, "model_id": "fixture-model"}]}
        output = self.root / "output" / "METADATA.json"
        self.assertTrue(export_annotations_to_metadata_json(str(self.root), {"": ["images/fixture.png"]}, {"": {str(self.image): data}}, str(output)))
        self.assertEqual(json.loads(output.read_text())["annotations"][0]["provenance"]["model_id"], "fixture-model")
        coco_out = self.root / "output" / "bbox" / "coco"
        self.assertTrue(export_annotations_to_coco({str(self.image): data}, str(coco_out), CLASSES, ["images/fixture.png"], str(self.root), include_segmentation=False))
        self.assertNotIn("provenance", json.loads((coco_out / "_annotations.coco.json").read_text())["annotations"][0])

    def test_output_finder_classifies_generated_outputs(self):
        annotations = {str(self.image): {"boxes": [[1, 1, 5, 5]], "labels": [CLASSES[0]], "polygons": [[(2, 2), (5, 2), (5, 5)]], "polygon_labels": [CLASSES[0]]}}
        out = self.root / "output"
        export_annotations_to_yolo(annotations, str(out), W, H, CLASSES)
        files = find_output_annotation_files("images/fixture.png", str(self.root))
        self.assertIn("YOLO_BBOX", files)
        self.assertIn("YOLO_SEG", files)
        self.assertEqual(find_annotation_files("images/fixture.png", str(self.root)), {})

    def test_sync_dataset_exports_uses_one_canonical_snapshot(self):
        annotations = {str(self.image): {"boxes": [[1, 1, 5, 5]], "labels": [CLASSES[0]], "polygons": [[(2, 2), (5, 2), (5, 5)]], "polygon_labels": [CLASSES[0]], "box_instance_ids": [1], "polygon_instance_ids": [1]}}
        results = sync_dataset_exports(str(self.root), ["images/fixture.png"], CLASSES, True, annotations, True, True, True, True, True, True, True, export_metadata_json=True)
        self.assertTrue(all(ok for _, ok, _ in results), results)
        self.assertTrue((self.root / "output" / "bbox" / "coco" / "_annotations.coco.json").exists())
        self.assertTrue((self.root / "output" / "bbox" / "voc" / "fixture.xml").exists())
        self.assertTrue((self.root / "output" / "METADATA.json").exists())

    def test_whole_dataset_export_preserves_saved_metadata_after_restart(self):
        rel_path = "images/train/restart.png"
        image = _write_image(self.root, rel_path)
        annotations = {
            str(image): {
                "boxes": [[2, 3, 15, 17]],
                "labels": [CLASSES[0]],
                "box_instance_ids": [7],
                "box_severity": ["high"],
                "polygons": [[(2, 3), (15, 3), (15, 17), (2, 17)]],
                "polygon_labels": [CLASSES[0]],
                "polygon_instance_ids": [7],
                "polygon_severity": ["medium"],
            }
        }
        metadata_path = self.root / "output" / "train" / "METADATA.json"
        export_options = {
            "dataset_path": str(self.root),
            "image_files": [rel_path],
            "class_labels": CLASSES,
            "labels_from_dataset": True,
            "export_yolo": True,
            "export_yolo_bbox": True,
            "export_yolo_seg": True,
            "export_coco": False,
            "export_voc": False,
            "export_mask_binary": False,
            "export_mask_multiclass": False,
            "export_mask_instance": False,
            "export_mask_instance_rgb": False,
            "export_metadata_json": True,
        }

        first_results = sync_dataset_exports(in_memory_annotations=annotations, **export_options)
        self.assertTrue(all(ok for _, ok, _ in first_results), first_results)
        self.assertTrue(metadata_path.exists())

        restarted_results = sync_dataset_exports(in_memory_annotations={}, **export_options)
        self.assertTrue(all(ok for _, ok, _ in restarted_results), restarted_results)
        restarted_records = json.loads(metadata_path.read_text())["annotations"]
        severities = {record["annotation_format"]: record["severity"] for record in restarted_records}
        self.assertEqual(severities, {"bbox": "high", "instance_mask": "medium"})

        explicit_unknown = {
            str(image): {
                **annotations[str(image)],
                "box_severity": ["unknown"],
                "polygon_severity": ["unknown"],
            }
        }
        with patch("core.io.export.json.load", wraps=json.load) as json_load:
            edited_results = sync_dataset_exports(
                in_memory_annotations=explicit_unknown,
                incremental_shared_exports=True,
                **export_options,
            )
        self.assertEqual(json_load.call_count, 1)
        self.assertTrue(all(ok for _, ok, _ in edited_results), edited_results)
        edited_records = json.loads(metadata_path.read_text())["annotations"]
        self.assertEqual({record["severity"] for record in edited_records}, {"unknown"})

    def test_sync_dataset_exports_repeated_save_is_semantically_idempotent(self):
        annotations = {str(self.image): {"boxes": [[1, 1, 5, 5]], "labels": [CLASSES[0]], "polygons": [], "polygon_labels": []}}
        kwargs = dict(dataset_path=str(self.root), image_files=["images/fixture.png"], class_labels=CLASSES, labels_from_dataset=True, in_memory_annotations=annotations, export_yolo=True, export_coco=True, export_voc=True, export_mask_binary=False, export_mask_multiclass=False, export_mask_instance=False, export_mask_instance_rgb=False, export_metadata_json=True)
        self.assertTrue(all(ok for _, ok, _ in sync_dataset_exports(**kwargs)))
        first = json.loads((self.root / "output" / "bbox" / "coco" / "_annotations.coco.json").read_text())
        self.assertTrue(all(ok for _, ok, _ in sync_dataset_exports(**kwargs)))
        second = json.loads((self.root / "output" / "bbox" / "coco" / "_annotations.coco.json").read_text())
        for payload in (first, second):
            payload["info"].pop("date_created", None)
        self.assertEqual(first["images"], second["images"])
        self.assertEqual(first["annotations"], second["annotations"])

    def test_coco_category_order_is_explicit_and_stable(self):
        annotations = {str(self.image): {"boxes": [[1, 1, 4, 4]], "labels": [CLASSES[2]], "polygons": [], "polygon_labels": []}}
        out = self.root / "output" / "bbox" / "coco"
        export_annotations_to_coco(annotations, str(out), CLASSES, ["images/fixture.png"], str(self.root), include_segmentation=False)
        categories = json.loads((out / "_annotations.coco.json").read_text())["categories"]
        self.assertEqual([(c["id"], c["name"]) for c in categories], list(enumerate(CLASSES, 1)))

    def test_yolo_empty_label_file_is_export_only_and_loader_returns_empty(self):
        path = self.root / "empty.txt"
        path.write_text("")
        self.assertEqual(load_yolo_annotations(str(path), W, H, CLASSES, labels_from_dataset=True), ([], [], [], []))
        # The app does not need to create empty YOLO files: find_annotation_files
        # intentionally classifies files from their content.
        self.assertNotIn("YOLO_BBOX", find_annotation_files("images/fixture.png", str(self.root)))

    def test_empty_raster_mask_has_no_foreground_polygons(self):
        path = self.root / "empty-mask.png"
        self.assertTrue(export_mask_from_polygons([], [], CLASSES, W, H, str(path), mask_type="binary"))
        arr = np.array(Image.open(path))
        self.assertEqual(arr.shape, (H, W))
        self.assertEqual(np.count_nonzero(arr), 0)
        self.assertEqual(polygons_from_mask(arr), [])

    def test_binary_mask_has_expected_orientation_and_area(self):
        polygon = [[(4, 5), (11, 5), (11, 13), (4, 13)]]
        path = self.root / "binary.png"
        export_mask_from_polygons(polygon, [CLASSES[0]], CLASSES, W, H, str(path), mask_type="binary")
        arr = np.array(Image.open(path))
        self.assertEqual(arr[5, 4], 255)
        self.assertEqual(arr[0, 0], 0)
        self.assertGreater(int(np.count_nonzero(arr)), 40)

    def test_instance_mask_keeps_same_class_instances_separate(self):
        polygons = [[(1, 1), (5, 1), (5, 5)], [(20, 20), (25, 20), (25, 25)]]
        path = self.root / "instance.png"
        export_mask_from_polygons(polygons, [CLASSES[0], CLASSES[0]], CLASSES, W, H, str(path), mask_type="instance")
        arr = np.array(Image.open(path))
        self.assertEqual(set(np.unique(arr)) - {0}, {1, 2})

    def test_polygon_normalization_accepts_rotated_and_reversed_equivalents(self):
        p = [(1, 1), (8, 1), (8, 8), (1, 8)]
        rotated_reversed = list(reversed(p[2:] + p[:2]))
        self.assertEqual(_polygon_key(p), _polygon_key(rotated_reversed))

    def test_voc_empty_annotation_payload_still_writes_image_xml_when_called_directly(self):
        empty = _write_image(self.root, "images/empty-voc.png")
        annotations = {str(empty): {"boxes": [], "labels": [], "polygons": [], "polygon_labels": []}}
        self.assertTrue(export_annotations_to_voc(annotations, str(self.root / "output" / "bbox" / "voc"), CLASSES, str(self.root), include_segmentation=False))
        self.assertTrue((self.root / "output" / "bbox" / "voc" / "empty-voc.xml").exists())
        self.assertEqual(load_voc_annotations(str(self.root / "output" / "bbox" / "voc" / "empty-voc.xml")), ([], [], [], []))

    def test_coco_rle_segmentation_is_not_claimed_as_polygon_round_trip(self):
        path = self.root / "rle.json"
        path.write_text(json.dumps({"images": [{"id": 1, "file_name": "images/fixture.png"}], "categories": [{"id": 1, "name": CLASSES[0]}], "annotations": [{"id": 2, "image_id": 1, "category_id": 1, "bbox": [1, 1, 4, 4], "segmentation": {"size": [H, W], "counts": "encoded"}}]}))
        boxes, labels, polygons, polygon_labels = load_coco_annotations(str(path), "images/fixture.png")
        self.assertEqual(boxes, [[1, 1, 5, 5]])
        self.assertEqual(labels, [CLASSES[0]])
        self.assertEqual(polygons, [])
        self.assertEqual(polygon_labels, [])

    def test_standard_yolo_export_omits_private_provenance(self):
        data = {"boxes": [[1, 1, 4, 4]], "labels": [CLASSES[0]], "box_provenance": [{"origin": "ai", "model_id": "secret-free-fixture"}]}
        out = self.root / "output"
        export_annotations_to_yolo({str(self.image): data}, str(out), W, H, CLASSES, include_segmentation=False)
        self.assertNotIn("secret-free-fixture", (out / "bbox" / "yolo" / "fixture.txt").read_text())

if __name__ == "__main__":
    unittest.main()

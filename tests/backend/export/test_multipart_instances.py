"""A crack saved as several polygons sharing one instance id stays one object."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gui.web.backend import api as _api_package  # noqa: F401
from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from core.io.export import sync_dataset_exports
from core.trainer.readiness import AppOutputLifecycle, content_record_path
from tests.helpers.export_fixtures import LABELS, _Session, _polygon

PART_A = _polygon(300, 560, 30)
PART_B = _polygon(380, 580, 25)
SINGLE = _polygon(200, 200, 60)


def _bounds(*polygons):
    xs = [p[0] for poly in polygons for p in poly]
    ys = [p[1] for poly in polygons for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


ALL_FORMATS = [
    "yolo_bbox", "yolo_seg", "coco", "voc_bbox", "voc_seg",
    "mask_binary", "mask_multiclass", "mask_instance", "mask_instance_rgb",
]


class MultipartInstanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, formats=ALL_FORMATS, payload=None):
        payload = payload or dict(
            boxes=[_bounds(SINGLE), _bounds(PART_A, PART_B)],
            box_labels=["crack", "crack"],
            box_instance_ids=[1, 2],
            box_severity=["medium", "high"],
            polygons=[SINGLE, PART_A, PART_B],
            polygon_labels=["crack", "crack", "crack"],
            polygon_instance_ids=[1, 2, 2],
            polygon_severity=["medium", "high", "high"],
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(
                0, SaveAnnotationRequest(**payload, export_formats=formats, save_severity_annotations=True)
            )

    def _reopen(self):
        self.session.app_state.annotations.clear()
        with patch.object(annotations, "get_session", return_value=self.session):
            return annotations.get_annotations(0)

    def _coco(self, kind):
        return json.loads((self.output / kind / "coco/_annotations.coco.json").read_text(encoding="utf-8"))["annotations"]

    def _assert_two_objects_everywhere(self):
        self.assertEqual(len(self._coco("bbox")), 2)
        self.assertEqual(sorted(len(a["segmentation"]) for a in self._coco("instance")), [1, 2])
        xml = (self.output / "bbox/voc/a.xml").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall("<object>", xml)), 2)
        for mask in ("mask/voc/SegmentationObject/a.png", "mask/instance_mask/a.png"):
            values = set(np.unique(np.array(Image.open(self.output / mask))).tolist()) - {0}
            self.assertEqual(values, {1, 2}, mask)
        yolo_boxes = (self.output / "bbox/yolo/a.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(yolo_boxes), 2)

    def test_in_app_save_exports_one_object_per_instance(self):
        self._save()
        self._assert_two_objects_everywhere()

    def test_multipart_sidecar_syncs_before_raster_refinement(self):
        self._save()

        self.assertTrue(content_record_path(self.root, "images/a.jpg").is_file())
        status = AppOutputLifecycle(self.root, LABELS).status("images/a.jpg")
        self.assertEqual(status.state, "awaiting_approval")
        self.assertFalse(status.eligible)

    def test_reopen_and_resave_keep_multipart_grouping(self):
        self._save()
        for _ in range(3):
            reopened = self._reopen()
            self.assertEqual(len(reopened.boxes), 2)
            self.assertEqual(len(reopened.polygons), 3)
            ids = {}
            for polygon, instance_id, severity in zip(
                reopened.polygons, reopened.polygon_instance_ids, reopened.polygon_severity
            ):
                cx = sum(p[0] for p in polygon) / len(polygon)
                ids.setdefault("single" if cx < 250 else "part", set()).add(instance_id)
                self.assertEqual(severity, "medium" if cx < 250 else "high")
            self.assertEqual(len(ids["part"]), 1, "both parts must share one instance id")
            self.assertNotEqual(ids["part"], ids["single"])
            self._save(payload={k: v for k, v in reopened.model_dump().items()})
            self._assert_two_objects_everywhere()

    def test_full_export_restores_multipart_grouping(self):
        self._save(["yolo_bbox", "yolo_seg"])
        sync_dataset_exports(
            dataset_path=str(self.root),
            image_files=self.session.images,
            class_labels=LABELS,
            labels_from_dataset=True,
            in_memory_annotations={},
            export_yolo=False,
            export_coco=True,
            export_voc=True,
            export_mask_binary=False,
            export_mask_multiclass=False,
            export_mask_instance=True,
            export_mask_instance_rgb=False,
            export_metadata_json=True,
        )
        self.assertEqual(len(self._coco("bbox")), 2)
        self.assertEqual(sorted(len(a["segmentation"]) for a in self._coco("instance")), [1, 2])
        values = set(np.unique(np.array(Image.open(self.output / "mask/instance_mask/a.png"))).tolist()) - {0}
        self.assertEqual(values, {1, 2})

    def test_single_polygon_instances_unchanged(self):
        # Without multi-part instances the per-polygon numbering is unchanged.
        payload = dict(
            boxes=[_bounds(SINGLE), _bounds(PART_A)],
            box_labels=["crack", "spall"],
            polygons=[SINGLE, PART_A],
            polygon_labels=["crack", "spall"],
            polygon_instance_ids=[1, 2],
        )
        self._save(payload=payload)
        values = np.array(Image.open(self.output / "mask/instance_mask/a.png"))
        self.assertEqual(int(values[200, 200]), 1)
        self.assertEqual(int(values[561, 300]), 2)


if __name__ == "__main__":
    unittest.main()

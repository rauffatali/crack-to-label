"""Unlabeled polygons are labeled (or skipped) the same way in every format."""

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
from tests.helpers.export_fixtures import _Session, _polygon

POLYGON = _polygon(300, 300, 50)
POLYGON_BOX = [
    min(p[0] for p in POLYGON), min(p[1] for p in POLYGON),
    max(p[0] for p in POLYGON), max(p[1] for p in POLYGON),
]
OTHER_BOX = [700.0, 100.0, 800.0, 200.0]
FORMATS = ["yolo_seg", "coco", "voc_bbox", "voc_seg", "mask_multiclass"]


class UnlabeledPolygonExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, boxes, box_labels, box_ids, polygon_ids):
        body = SaveAnnotationRequest(
            boxes=boxes,
            box_labels=box_labels,
            box_instance_ids=box_ids,
            polygons=[POLYGON],
            polygon_labels=[""],
            polygon_instance_ids=polygon_ids,
            export_formats=FORMATS,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            return annotations.put_annotations(0, body)

    def _polygon_labels_per_format(self):
        yolo = self.output / "mask/yolo/a.txt"
        coco = json.loads((self.output / "instance/coco/_annotations.coco.json").read_text(encoding="utf-8"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        voc = (self.output / "bbox/voc/a.xml").read_text(encoding="utf-8")
        multiclass = self.output / "mask/multiclass_mask/a.png"
        metadata = json.loads((self.output / "METADATA.json").read_text(encoding="utf-8"))
        return {
            "yolo_seg": [int(line.split()[0]) for line in yolo.read_text().splitlines()] if yolo.exists() else [],
            "coco_instance": sorted(names[a["category_id"]] for a in coco["annotations"]),
            "voc_segmented": "<segmented>1</segmented>" in voc,
            "multiclass": sorted(set(np.unique(np.array(Image.open(multiclass))).tolist()) - {0})
            if multiclass.exists() else [],
            "metadata": [r["canonical_label"] for r in metadata["annotations"] if r["annotation_format"] != "bbox"],
            "voc_objects": re.findall(r"<name>(.*?)</name>", voc),
        }

    def test_unrelated_box_label_is_not_borrowed(self):
        receipt = self._save([OTHER_BOX], ["spall"], [2], [1])
        self.assertIn("preserved in metadata", receipt.message)
        got = self._polygon_labels_per_format()
        self.assertEqual(got["yolo_seg"], [])
        self.assertEqual(got["coco_instance"], [])
        self.assertFalse(got["voc_segmented"])
        self.assertEqual(got["multiclass"], [])
        self.assertEqual(got["metadata"], [""])

    def test_polygon_takes_its_own_box_label_in_every_format(self):
        self._save([POLYGON_BOX, OTHER_BOX], ["spall", "crack"], [1, 2], [1])
        got = self._polygon_labels_per_format()
        self.assertEqual(got["yolo_seg"], [1])
        self.assertEqual(got["coco_instance"], ["spall"])
        self.assertTrue(got["voc_segmented"])
        self.assertEqual(got["voc_objects"], ["spall", "crack"])
        self.assertEqual(got["multiclass"], [2])
        self.assertEqual(got["metadata"], ["spall"])

    def test_conflicting_instance_box_labels_are_not_guessed(self):
        # Distinct geometry: identical duplicate boxes are merged on save.
        padded = [POLYGON_BOX[0] - 30, POLYGON_BOX[1] - 30, POLYGON_BOX[2] + 30, POLYGON_BOX[3] + 30]
        receipt = self._save([POLYGON_BOX, padded], ["spall", "crack"], [1, 1], [1])
        self.assertIn("preserved in metadata", receipt.message)
        got = self._polygon_labels_per_format()
        self.assertEqual(got["yolo_seg"], [])
        self.assertEqual(got["coco_instance"], [])


if __name__ == "__main__":
    unittest.main()

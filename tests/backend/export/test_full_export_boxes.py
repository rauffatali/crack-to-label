from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gui.web.backend import api as _api_package  # noqa: F401
from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from core.io.export import sync_dataset_exports
from tests.helpers.export_fixtures import LABELS, _Session, _polygon

POLYGON = _polygon(300, 300, 60)
POLYGON_BOX = [
    min(p[0] for p in POLYGON), min(p[1] for p in POLYGON),
    max(p[0] for p in POLYGON), max(p[1] for p in POLYGON),
]
STANDALONE_BOX = [700.0, 100.0, 790.0, 180.0]


def _full_export(root: Path, images, **formats) -> None:
    flags = {
        "export_yolo": False,
        "export_coco": False,
        "export_voc": False,
        "export_mask_binary": False,
        "export_mask_multiclass": False,
        "export_mask_instance": False,
        "export_mask_instance_rgb": False,
    }
    flags.update(formats)
    sync_dataset_exports(
        dataset_path=str(root),
        image_files=images,
        class_labels=LABELS,
        labels_from_dataset=True,
        in_memory_annotations={},
        **flags,
    )


class FullExportBoxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, formats, *, boxes, box_labels, polygons=(), polygon_labels=(), box_ids=(), polygon_ids=()):
        body = SaveAnnotationRequest(
            boxes=[list(b) for b in boxes],
            box_labels=list(box_labels),
            box_instance_ids=list(box_ids),
            polygons=[list(p) for p in polygons],
            polygon_labels=list(polygon_labels),
            polygon_instance_ids=list(polygon_ids),
            export_formats=formats,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(0, body)

    def _coco_bbox_count(self) -> int:
        payload = json.loads((self.root / "output/bbox/coco/_annotations.coco.json").read_text(encoding="utf-8"))
        return len(payload["annotations"])

    def test_box_only_coco_recovers_yolo_boxes(self):
        self._save(["coco"], boxes=[STANDALONE_BOX, [100, 100, 200, 180]], box_labels=["crack", "spall"])
        _full_export(self.root, self.session.images, export_yolo=True, export_yolo_bbox=True, export_yolo_seg=False)
        lines = (self.root / "output/bbox/yolo/a.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)

    def test_box_only_yolo_recovers_coco_boxes(self):
        self._save(["yolo_bbox"], boxes=[STANDALONE_BOX], box_labels=["crack"])
        _full_export(self.root, self.session.images, export_coco=True)
        self.assertEqual(self._coco_bbox_count(), 1)

    def test_standalone_box_survives_next_to_polygon(self):
        self._save(
            ["yolo_bbox", "yolo_seg"],
            boxes=[POLYGON_BOX, STANDALONE_BOX],
            box_labels=["crack", "spall"],
            polygons=[POLYGON],
            polygon_labels=["crack"],
            box_ids=[1, 2],
            polygon_ids=[1],
        )
        _full_export(self.root, self.session.images, export_coco=True)
        self.assertEqual(self._coco_bbox_count(), 2)

    def test_prompt_box_around_polygon_is_not_duplicated(self):
        padded = [POLYGON_BOX[0] - 10, POLYGON_BOX[1] - 10, POLYGON_BOX[2] + 10, POLYGON_BOX[3] + 10]
        self._save(
            ["yolo_bbox", "yolo_seg"],
            boxes=[padded],
            box_labels=["crack"],
            polygons=[POLYGON],
            polygon_labels=["crack"],
            box_ids=[1],
            polygon_ids=[1],
        )
        _full_export(self.root, self.session.images, export_coco=True, export_voc=True)
        self.assertEqual(self._coco_bbox_count(), 1)
        xml = (self.root / "output/bbox/voc/a.xml").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall("<object>", xml)), 1)

    def test_full_export_keeps_drawn_box_geometry(self):
        # A prompt box drawn around the crack must not shrink to the polygon.
        padded = [POLYGON_BOX[0] - 40, POLYGON_BOX[1] - 40, POLYGON_BOX[2] + 40, POLYGON_BOX[3] + 40]
        self._save(
            ["yolo_bbox", "yolo_seg"],
            boxes=[padded],
            box_labels=["crack"],
            polygons=[POLYGON],
            polygon_labels=["crack"],
            box_ids=[1],
            polygon_ids=[1],
        )
        yolo = self.root / "output/bbox/yolo/a.txt"
        width_before = float(yolo.read_text(encoding="utf-8").split()[3])
        _full_export(
            self.root, self.session.images,
            export_yolo=True, export_yolo_bbox=True, export_yolo_seg=True, export_metadata_json=True,
        )
        lines = yolo.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(float(lines[0].split()[3]), width_before, places=2)

    def test_voc_keeps_standalone_box_after_segmented_objects(self):
        self._save(
            ["voc_bbox", "voc_seg"],
            boxes=[POLYGON_BOX, STANDALONE_BOX],
            box_labels=["crack", "spall"],
            polygons=[POLYGON],
            polygon_labels=["crack"],
            box_ids=[1, 2],
            polygon_ids=[1],
        )
        xml = (self.root / "output/bbox/voc/a.xml").read_text(encoding="utf-8")
        # Segmented objects come first so object i keeps SegmentationObject id i.
        self.assertEqual(re.findall(r"<name>(.*?)</name>", xml), ["crack", "spall"])
        import numpy as np

        object_ids = set(np.unique(np.array(Image.open(self.root / "output/mask/voc/SegmentationObject/a.png"))))
        self.assertEqual(object_ids - {0}, {1})


if __name__ == "__main__":
    unittest.main()

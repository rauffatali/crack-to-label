"""Polygons traced from mask outputs get their class back."""

from __future__ import annotations

import json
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

CRACK = _polygon(250, 250, 60)
SPALL = _polygon(650, 450, 70)


class MaskClassLabelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, formats):
        body = SaveAnnotationRequest(
            polygons=[CRACK, SPALL],
            polygon_labels=["crack", "spall"],
            polygon_instance_ids=[1, 2],
            export_formats=formats,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(0, body)

    def _reopen_labels(self):
        self.session.app_state.annotations.clear()
        with patch.object(annotations, "get_session", return_value=self.session):
            reopened = annotations.get_annotations(0)
        by_side = {}
        for polygon, label in zip(reopened.polygons, reopened.polygon_labels):
            cx = sum(p[0] for p in polygon) / len(polygon)
            by_side["left" if cx < 500 else "right"] = label
        return by_side

    def test_multiclass_mask_restores_classes_without_metadata(self):
        self._save(["mask_binary", "mask_multiclass"])
        (self.root / "output/METADATA.json").unlink()
        self.assertEqual(self._reopen_labels(), {"left": "crack", "right": "spall"})

    def test_binary_mask_takes_classes_from_metadata(self):
        self._save(["mask_binary"])
        self.assertEqual(self._reopen_labels(), {"left": "crack", "right": "spall"})

    def test_full_export_from_masks_writes_labeled_formats(self):
        self._save(["mask_multiclass", "mask_instance"])
        sync_dataset_exports(
            dataset_path=str(self.root),
            image_files=self.session.images,
            class_labels=LABELS,
            labels_from_dataset=True,
            in_memory_annotations={},
            export_yolo=True,
            export_coco=True,
            export_voc=False,
            export_mask_binary=False,
            export_mask_multiclass=False,
            export_mask_instance=False,
            export_mask_instance_rgb=False,
        )
        lines = (self.root / "output/mask/yolo/a.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(sorted(line.split()[0] for line in lines), ["0", "1"])
        coco = json.loads((self.root / "output/instance/coco/_annotations.coco.json").read_text(encoding="utf-8"))
        self.assertEqual(len(coco["annotations"]), 2)


if __name__ == "__main__":
    unittest.main()

"""VOC SegmentationClass uses dataset class indices, and old masks still load."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gui.web.backend import api as _api_package  # noqa: F401
from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from core.io.data_loader import load_voc_annotations
from tests.helpers.export_fixtures import LABELS, _Session, _polygon

SPALL = _polygon(400, 400, 60)


class VocSegmentationClassValueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)
        self.output = self.root / "output"
        body = SaveAnnotationRequest(
            polygons=[SPALL],
            polygon_labels=["spall"],
            polygon_severity=["high"],
            export_formats=["voc_bbox", "voc_seg"],
            save_severity_annotations=True,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(0, body)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _values(path: Path):
        return set(np.unique(np.array(Image.open(path))).tolist()) - {0}

    def test_class_values_follow_the_dataset_class_list(self):
        # "spall" is class 2 even though it is the only class in the image.
        self.assertEqual(self._values(self.output / "mask/voc/SegmentationClass/a.png"), {2})
        # Severity levels are low=1, medium=2, high=3 like the severity mask.
        self.assertEqual(
            self._values(self.output / "severity/voc/mask/voc/SegmentationClass/a.png"), {3}
        )

    def test_segmentation_class_loads_with_the_class_list(self):
        xml = str(self.output / "bbox/voc/a.xml")
        mask = str(self.output / "mask/voc/SegmentationClass/a.png")
        _, _, polygons, labels = load_voc_annotations(xml, mask, LABELS)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(labels, ["spall"])

    def test_older_per_image_order_masks_still_load(self):
        mask_path = self.output / "mask/voc/SegmentationClass/a.png"
        legacy = np.array(Image.open(mask_path))
        legacy[legacy == 2] = 1  # previous exporter numbered classes per image
        Image.fromarray(legacy, mode="L").save(mask_path)
        _, _, polygons, labels = load_voc_annotations(
            str(self.output / "bbox/voc/a.xml"), str(mask_path), LABELS
        )
        self.assertEqual(labels, ["spall"])


if __name__ == "__main__":
    unittest.main()

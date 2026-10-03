"""YOLO labels stay inside [0, 1] for shapes that extend past the image."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gui.web.backend import api as _api_package  # noqa: F401
from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from tests.helpers.export_fixtures import _Session

WIDTH, HEIGHT = 1000, 800


class YoloImageBoundsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (WIDTH, HEIGHT), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, **payload):
        body = SaveAnnotationRequest(
            **payload,
            export_formats=["yolo_bbox", "yolo_seg"],
            save_severity_annotations=True,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(0, body)

    def _values(self, relative):
        path = self.output / relative
        if not path.exists():
            return []
        return [[float(v) for v in line.split()[1:]] for line in path.read_text().splitlines()]

    def test_box_past_the_edge_is_clipped(self):
        self._save(boxes=[[950.0, 750.0, 1040.0, 830.0]], box_labels=["crack"], box_severity=["high"])
        for relative in ("bbox/yolo/a.txt", "severity/yolo/bbox/a.txt"):
            (line,) = self._values(relative)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in line), (relative, line))
            xc, yc, w, h = line
            # Clipped box is [950, 750, 1000, 800].
            self.assertAlmostEqual(xc, 975 / WIDTH, places=6)
            self.assertAlmostEqual(yc, 775 / HEIGHT, places=6)
            self.assertAlmostEqual(w, 50 / WIDTH, places=6)
            self.assertAlmostEqual(h, 50 / HEIGHT, places=6)

    def test_polygon_past_the_edge_is_clamped(self):
        polygon = [[980, 780], [1030, 790], [1020, 840], [970, 820]]
        self._save(polygons=[polygon], polygon_labels=["crack"], polygon_severity=["low"])
        for relative in ("mask/yolo/a.txt", "severity/yolo/seg/a.txt"):
            (line,) = self._values(relative)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in line), (relative, line))

    def test_shape_entirely_outside_is_skipped(self):
        self._save(
            boxes=[[100.0, 100.0, 200.0, 200.0], [1100.0, 100.0, 1200.0, 200.0]],
            box_labels=["crack", "crack"],
        )
        self.assertEqual(len(self._values("bbox/yolo/a.txt")), 1)


if __name__ == "__main__":
    unittest.main()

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
from tests.helpers.export_fixtures import CENTERS, LABELS, _Session, _polygon


class SeverityReopenRoundTripTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (1000, 800), "gray").save(self.root / "images/a.jpg")
        self.session = _Session(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, formats):
        polygons = [_polygon(cx, cy, r) for (cx, cy), r in zip(CENTERS, (60, 80, 50))]
        boxes = [
            [min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly)]
            for poly in polygons
        ]
        body = SaveAnnotationRequest(
            boxes=boxes,
            box_labels=["crack", "spall", "crack"],
            box_instance_ids=[1, 2, 3],
            box_severity=list(CENTERS.values()),
            polygons=polygons,
            polygon_labels=["crack", "spall", "crack"],
            polygon_instance_ids=[1, 2, 3],
            polygon_severity=list(CENTERS.values()),
            export_formats=formats,
            save_severity_annotations=True,
        )
        annotations.put_annotations(0, body)

    def _reopen(self):
        self.session.app_state.annotations.clear()
        return annotations.get_annotations(0)

    def _assert_polygon_severity_paired(self, reopened):
        self.assertEqual(len(reopened.polygons), len(CENTERS))
        for polygon, severity in zip(reopened.polygons, reopened.polygon_severity):
            cx = sum(p[0] for p in polygon) / len(polygon)
            cy = sum(p[1] for p in polygon) / len(polygon)
            nearest = min(CENTERS, key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2)
            self.assertEqual(severity, CENTERS[nearest])
        self.assertEqual(len(reopened.boxes), len(CENTERS))
        for box, severity in zip(reopened.boxes, reopened.box_severity):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            nearest = min(CENTERS, key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2)
            self.assertEqual(severity, CENTERS[nearest])

    def _assert_reopen_and_resave_keep_severity(self, formats):
        with patch.object(annotations, "get_session", return_value=self.session):
            self._save(formats)
            reopened = self._reopen()
            self._assert_polygon_severity_paired(reopened)

            # Re-saving what was reopened must not overwrite METADATA with "unknown".
            annotations.put_annotations(
                0,
                SaveAnnotationRequest(
                    **{**reopened.model_dump(), "export_formats": formats, "save_severity_annotations": True}
                ),
            )
            metadata = json.loads((self.root / "output/METADATA.json").read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(r["severity"] for r in metadata["annotations"] if r["annotation_format"] != "bbox"),
                ["high", "low", "medium"],
            )
            self._assert_polygon_severity_paired(self._reopen())

    def test_mask_refined_polygons_keep_severity_across_reopen_and_resave(self):
        self._assert_reopen_and_resave_keep_severity(
            ["yolo_bbox", "yolo_seg", "coco", "mask_binary", "mask_multiclass", "mask_instance"]
        )

    def test_voc_segmentation_only_keeps_severity(self):
        self._assert_reopen_and_resave_keep_severity(["voc_bbox", "voc_seg"])

    def test_masks_only_keep_severity(self):
        self._assert_reopen_and_resave_keep_severity(["mask_binary", "mask_multiclass"])

    def test_full_export_from_voc_segmentation_keeps_metadata_severity(self):
        with patch.object(annotations, "get_session", return_value=self.session):
            self._save(["voc_seg"])
        sync_dataset_exports(
            dataset_path=str(self.root),
            image_files=self.session.images,
            class_labels=LABELS,
            labels_from_dataset=True,
            in_memory_annotations={},
            export_yolo=False,
            export_coco=True,
            export_voc=False,
            export_mask_binary=False,
            export_mask_multiclass=False,
            export_mask_instance=False,
            export_mask_instance_rgb=False,
            export_metadata_json=True,
        )
        metadata = json.loads((self.root / "output/METADATA.json").read_text(encoding="utf-8"))
        polygons = [r for r in metadata["annotations"] if r["annotation_format"] != "bbox"]
        self.assertEqual(len(polygons), len(CENTERS))
        for record in polygons:
            x1, y1, x2, y2 = record["geometry"]["bbox_xyxy"]
            nearest = min(CENTERS, key=lambda c: (c[0] - (x1 + x2) / 2) ** 2 + (c[1] - (y1 + y2) / 2) ** 2)
            self.assertEqual(record["severity"], CENTERS[nearest])

    def test_mask_merging_two_similar_shapes_is_not_guessed(self):
        # Two equal overlapping shapes become one traced blob; neither record
        # is a clearly better match, so the blob must stay "unknown".
        polygons = [_polygon(400, 400, 60), _polygon(430, 400, 60)]
        body = SaveAnnotationRequest(
            polygons=polygons,
            polygon_labels=["crack", "crack"],
            polygon_severity=["high", "low"],
            export_formats=["mask_binary"],
            save_severity_annotations=True,
        )
        with patch.object(annotations, "get_session", return_value=self.session):
            annotations.put_annotations(0, body)
            reopened = self._reopen()
        self.assertEqual(len(reopened.polygons), 1)
        self.assertEqual(reopened.polygon_severity, ["unknown"])


if __name__ == "__main__":
    unittest.main()

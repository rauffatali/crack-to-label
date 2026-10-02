"""One polygon instance must yield one tight derived bounding box."""

from __future__ import annotations

import unittest

from core.state.app import ImageAnnotation
from gui.web.backend.api.annotations import _synthesize_boxes_from_polygons


def _square(x1: int, y1: int, x2: int, y2: int):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class PolygonInstanceBoxTests(unittest.TestCase):
    def test_disconnected_same_class_instances_produce_tight_separate_boxes(self):
        ann = ImageAnnotation(
            polygons=[_square(1, 2, 5, 8), _square(50, 60, 70, 80)],
            polygon_labels=["crack.fatigue", "crack.fatigue"],
            polygon_instance_ids=[1, 2],
        )

        result = _synthesize_boxes_from_polygons(ann)

        self.assertEqual(result.boxes, [[1.0, 2.0, 5.0, 8.0], [50.0, 60.0, 70.0, 80.0]])
        self.assertEqual(result.labels, ["crack.fatigue", "crack.fatigue"])
        self.assertEqual(result.box_instance_ids, [1, 2])

    def test_explicit_multipart_instance_produces_one_union_box(self):
        ann = ImageAnnotation(
            polygons=[_square(1, 2, 5, 8), _square(50, 60, 70, 80)],
            polygon_labels=["crack.fatigue", "crack.fatigue"],
            polygon_instance_ids=[7, 7],
        )

        result = _synthesize_boxes_from_polygons(ann)

        self.assertEqual(result.boxes, [[1.0, 2.0, 70.0, 80.0]])
        self.assertEqual(result.box_instance_ids, [7])

    def test_metadata_stays_with_the_corresponding_instance(self):
        ann = ImageAnnotation(
            polygons=[_square(1, 1, 4, 4), _square(10, 10, 14, 14)],
            polygon_labels=["a", "b"],
            polygon_instance_ids=[1, 2],
            polygon_severity=["minor", "severe"],
        )

        result = _synthesize_boxes_from_polygons(ann)

        self.assertEqual(result.labels, ["a", "b"])
        self.assertEqual(result.box_severity, ["minor", "severe"])


if __name__ == "__main__":
    unittest.main()

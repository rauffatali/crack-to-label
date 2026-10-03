from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from gui.web.backend.services.annotation_persistence.annotation_save_transaction import (
    AnnotationValidationError,
    validate_annotation_geometry,
)


class _Session:
    def __init__(self, root: Path) -> None:
        self.dataset_path = root
        self.images = ["images/sample.png"]
        self.labels = ["crack"]

    def is_loaded(self) -> bool:
        return True


class AnnotationGeometryValidationTests(unittest.TestCase):
    def assert_invalid(self, annotation: object) -> None:
        with self.assertRaises(AnnotationValidationError):
            validate_annotation_geometry(annotation)

    def test_valid_box(self) -> None:
        annotation = SimpleNamespace(boxes=[[1, 2, 8, 9]], polygons=[])
        validate_annotation_geometry(annotation)

    def test_reversed_box_is_normalized(self) -> None:
        annotation = SimpleNamespace(boxes=[[8, 9, 1, 2]], polygons=[])
        validate_annotation_geometry(annotation)
        self.assertEqual(annotation.boxes, [[1.0, 2.0, 8.0, 9.0]])

    def test_zero_width_box(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[[1, 2, 1, 9]], polygons=[]))

    def test_zero_height_box(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[[1, 2, 8, 2]], polygons=[]))

    def test_non_finite_box_coordinates(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[[0, 0, float("nan"), 1]], polygons=[]))
        self.assert_invalid(SimpleNamespace(boxes=[[0, 0, float("inf"), 1]], polygons=[]))

    def test_non_numeric_box_coordinate(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[[0, 0, "bad", 1]], polygons=[]))

    def test_malformed_box_structure(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[[0, 0, 1]], polygons=[]))

    def test_valid_polygon(self) -> None:
        validate_annotation_geometry(
            SimpleNamespace(boxes=[], polygons=[[[0, 0], [4, 0], [0, 4]]])
        )

    def test_polygon_with_too_few_points(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[], polygons=[[[0, 0], [1, 1]]]))

    def test_polygon_with_too_few_distinct_points(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[], polygons=[[[0, 0], [1, 1], [0, 0]]]))

    def test_polygon_non_finite_coordinates(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[], polygons=[[[0, 0], [1, float("nan")], [0, 1]]]))
        self.assert_invalid(SimpleNamespace(boxes=[], polygons=[[[0, 0], [1, float("inf")], [0, 1]]]))

    def test_malformed_polygon_structure(self) -> None:
        self.assert_invalid(SimpleNamespace(boxes=[], polygons=[[[0, 0], [1], [0, 1]]]))

    def test_invalid_save_is_rejected_before_transaction(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output" / "bbox" / "yolo" / "sample.txt"
            output.parent.mkdir(parents=True)
            output.write_text("old", encoding="utf-8")
            session = _Session(root)
            body = SaveAnnotationRequest(
                polygons=[[[0, 0], [1], [0, 1]]],
                polygon_labels=["crack"],
                export_formats=["yolo_seg"],
            )
            with patch.object(annotations, "get_session", return_value=session), patch.object(
                annotations,
                "run_annotation_save_transaction",
                side_effect=AssertionError("transaction must not run"),
            ):
                with self.assertRaises(HTTPException) as raised:
                    annotations.put_annotations(0, body)
            self.assertEqual(raised.exception.status_code, 422)
            self.assertEqual(raised.exception.detail["code"], "ANNOTATION_INVALID")
            self.assertEqual(output.read_text(encoding="utf-8"), "old")


if __name__ == "__main__":
    unittest.main()

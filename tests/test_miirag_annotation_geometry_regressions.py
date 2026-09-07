from __future__ import annotations

from types import SimpleNamespace

import pytest

from gui.web.backend.services.annotation_persistence.annotation_save_transaction import (
    AnnotationValidationError,
    validate_annotation_geometry,
)


def _annotation(*, polygons):
    return SimpleNamespace(boxes=[], polygons=polygons)


def test_zero_area_polygon_is_rejected_before_export() -> None:
    annotation = _annotation(
        polygons=[
            [[10, 10], [20, 20], [30, 30], [40, 40]],
        ]
    )

    with pytest.raises(AnnotationValidationError, match=r"Polygon 1 has zero area\."):
        validate_annotation_geometry(annotation)


def test_polygon_with_fewer_than_three_distinct_points_is_rejected() -> None:
    annotation = _annotation(
        polygons=[
            [[10, 10], [20, 20], [10, 10], [20, 20]],
        ]
    )

    with pytest.raises(
        AnnotationValidationError,
        match=r"Polygon 1 has fewer than three distinct points\.",
    ):
        validate_annotation_geometry(annotation)


def test_valid_polygon_passes_save_boundary_geometry_validation() -> None:
    annotation = _annotation(
        polygons=[
            [[10, 10], [30, 10], [30, 25], [10, 25]],
        ]
    )

    validate_annotation_geometry(annotation)

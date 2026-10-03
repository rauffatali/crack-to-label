from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.io import dataset_idx
from core.io.dataset_idx import CACHE_FILENAME, load_or_build_index
from core.io.utils import (
    DatasetImageLayout,
    dataset_path_context,
    resolve_dataset_export_dir,
)
from core.services.polygon import deserialize_polygons, serialize_polygons
from core.state.annotation_provenance import (
    AnnotationProvenance,
    provenance_from_value,
)
from gui.web.backend.services.annotation_persistence.annotation_save_transaction import (
    AnnotationValidationError,
    validate_annotation_geometry,
)


class DatasetPathTests(unittest.TestCase):
    def test_dataset_index_is_cached_and_uses_portable_relative_paths(self) -> None:
        with TemporaryDirectory(prefix="crack-to-label-ci-index-") as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            images.mkdir()
            (images / "frame.jpg").write_bytes(b"disposable image fixture")

            index = load_or_build_index(str(root))

            self.assertEqual(index.images, ["images/frame.jpg"])
            self.assertTrue((root / CACHE_FILENAME).is_file())
            with patch.object(
                dataset_idx,
                "build_index",
                side_effect=AssertionError("a valid cache should be reused"),
            ):
                cached = load_or_build_index(str(root))
            self.assertEqual(cached.images, index.images)

    def test_split_paths_normalize_windows_separators(self) -> None:
        context = dataset_path_context(r"images\train\region\frame.jpg")

        self.assertEqual(context.layout, DatasetImageLayout.IMAGE_FIRST_SPLIT)
        self.assertEqual(context.split, "train")
        self.assertEqual(context.relative_below_split, "region/frame.jpg")

    def test_export_directory_keeps_split_and_nested_image_path(self) -> None:
        with TemporaryDirectory(prefix="crack-to-label-ci-path-") as temp_dir:
            root = Path(temp_dir)
            export_dir = resolve_dataset_export_dir(
                str(root), "train/images/region/frame.jpg", "output"
            )

            self.assertEqual(Path(export_dir), root / "train" / "region" / "output")


class AnnotationContractTests(unittest.TestCase):
    def test_polygon_serialization_round_trip(self) -> None:
        polygons = [[(1, 2), (11, 2), (11, 9), (1, 9)]]

        serialized = serialize_polygons(polygons)

        self.assertEqual(serialized, [[[1, 2], [11, 2], [11, 9], [1, 9]]])
        self.assertEqual(deserialize_polygons(serialized), polygons)

    def test_geometry_normalizes_boxes_and_rejects_zero_area_polygons(self) -> None:
        annotation = SimpleNamespace(boxes=[[8, 6, 2, 1]], polygons=[])
        validate_annotation_geometry(annotation)
        self.assertEqual(annotation.boxes, [[2.0, 1.0, 8.0, 6.0]])

        invalid = SimpleNamespace(
            boxes=[], polygons=[[(0, 0), (1, 1), (2, 2)]]
        )
        with self.assertRaises(AnnotationValidationError):
            validate_annotation_geometry(invalid)

    def test_annotation_provenance_round_trip_drops_machine_paths(self) -> None:
        provenance = AnnotationProvenance(
            origin="ai",
            ai_assisted=True,
            model_id=r"C:\models\detector",
            model_version=r"refs\revision-1",
            initial_score=0.82,
            human_modified=True,
            human_confirmed=True,
        )

        decoded = provenance_from_value(provenance.to_dict())

        self.assertEqual(decoded.model_id, "detector")
        self.assertEqual(decoded.model_version, "revision-1")
        self.assertEqual(decoded.origin, "ai")
        self.assertEqual(decoded.initial_score, 0.82)
        self.assertTrue(decoded.human_confirmed)


if __name__ == "__main__":
    unittest.main()

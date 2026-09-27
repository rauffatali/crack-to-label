"""Regression tests for EdmCrack600-style pixel-mask dataset layouts.

The published EdmCrack600 archive is used in this project with sibling
``images`` and ``annotations`` directories. Crack-to-Label historically treated
``annotations`` only as a VOC/COCO metadata location, while image masks were
searched under ``masks``/``mask``. These tests ensure image files in
``annotations`` are indexed as masks without breaking XML annotation support.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from core.io.dataset_layout import SOURCE_MASK_DIR_NAMES
from core.io.dataset_idx import INDEX_VERSION, build_index


class EdmCrack600LayoutTests(unittest.TestCase):
    """Verify compatibility with EdmCrack600's image/annotation folder layout."""

    def _touch(self, root: Path, relative: str, content: str | bytes = b"") -> Path:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        return path

    def test_mask_source_priority_preserves_existing_layouts(self) -> None:
        self.assertEqual(
            SOURCE_MASK_DIR_NAMES,
            ("masks", "mask", "annotations"),
        )

    def test_dataset_index_cache_version_was_bumped(self) -> None:
        self.assertGreaterEqual(INDEX_VERSION, 10)

    def test_unsplit_annotations_png_is_indexed_as_image_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._touch(root, "images/road_001.jpg")
            self._touch(root, "annotations/road_001.png")

            index = build_index(str(root))

            self.assertEqual(index.images, ["images/road_001.jpg"])
            self.assertIn("annotations", index.mask_files)
            self.assertIn("road_001.png", index.mask_files["annotations"])
            self.assertEqual(index.annotation_stats.mask_files, 1)
            self.assertEqual(index.annotation_stats.formats["IMAGE_MASK"]["count"], 1)
            self.assertIn("Image Mask", index.annotation_stats.annotation_types)

    def test_split_annotations_png_is_indexed_as_image_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._touch(root, "train/images/road_002.jpg")
            self._touch(root, "train/annotations/road_002.png")

            index = build_index(str(root))

            self.assertEqual(index.images, ["train/images/road_002.jpg"])
            self.assertIn("train/annotations", index.mask_files)
            self.assertEqual(index.annotation_stats.mask_files, 1)

    def test_annotations_folder_can_hold_mask_and_voc_xml_together(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._touch(root, "images/road_003.jpg")
            self._touch(root, "annotations/road_003.png")
            self._touch(
                root,
                "annotations/road_003.xml",
                """<annotation>
<object><name>crack</name><bndbox>
<xmin>1</xmin><ymin>2</ymin><xmax>10</xmax><ymax>12</ymax>
</bndbox></object>
</annotation>""",
            )

            index = build_index(str(root))

            self.assertEqual(index.annotation_stats.mask_files, 1)
            self.assertEqual(index.annotation_stats.formats["VOC"]["count"], 1)
            self.assertEqual(index.annotation_stats.total_boxes, 1)
            self.assertIn("Image Mask", index.annotation_stats.annotation_types)
            self.assertIn("Pascal VOC", index.annotation_stats.annotation_types)

    def test_data_loader_uses_shared_mask_source_list(self) -> None:
        """Guard the lightweight path resolver without importing OpenCV in CI."""

        source = Path("core/io/data_loader.py").read_text(encoding="utf-8")
        self.assertIn(
            "from core.io.dataset_layout import SOURCE_MASK_DIR_NAMES",
            source,
        )
        self.assertIn("for source_dir in SOURCE_MASK_DIR_NAMES:", source)
        self.assertIn("for source_name in SOURCE_MASK_DIR_NAMES", source)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

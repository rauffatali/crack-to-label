from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image

from core.io.data_loader import (
    find_output_annotation_files,
    find_source_annotation_files,
    load_image_payload,
)
from core.io.dataset_idx import load_or_build_index
from core.state.app import AppState
from gui.ctk.annotation_window import SegmentationAnnotator
from gui.web.backend.api import annotations
from gui.web.backend.api.dataset import (
    _apply_precise_annotated_count,
    _count_annotation_domains,
)
from gui.web.backend.schemas import DatasetStats
from gui.web.backend.session import SessionState


class SourceOutputAnnotationDomainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-ann-domains-")
        self.root = Path(self.temp.name)
        self.rels = [f"images/image_{idx:03d}.png" for idx in range(1, 4)]
        for idx, rel in enumerate(self.rels, 1):
            image_path = self.root / rel
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 20), "white").save(image_path)

            mask = np.zeros((20, 32), dtype=np.uint8)
            mask[2:8, idx : idx + 6] = 255
            mask_path = self.root / "mask" / f"image_{idx:03d}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask, mode="L").save(mask_path)

        output_dir = self.root / "output" / "bbox" / "yolo"
        output_dir.mkdir(parents=True, exist_ok=True)
        for idx in (1, 2):
            (output_dir / f"image_{idx:03d}.txt").write_text(
                "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
            )

    def tearDown(self):
        self.temp.cleanup()

    def _session(self, rel: str = "images/image_001.png") -> SessionState:
        state = AppState(
            dataset_path=self.root,
            images=[rel],
            class_labels=["crack"],
        )
        return SessionState(
            dataset_path=self.root,
            images=[rel],
            labels=["crack"],
            source_labels=["crack"],
            app_state=state,
        )

    def test_reported_fixture_has_separate_source_coverage_and_app_progress(self):
        source_count, app_count = _count_annotation_domains(
            str(self.root), self.rels
        )
        self.assertEqual(source_count, 3)
        self.assertEqual(app_count, 2)

    def test_dataset_stats_separate_source_cards_from_app_progress_cards(self):
        stats = DatasetStats(
            total_images=3,
            annotated_images=0,
            formats=["IMAGE_MASK"],
            mask_files=3,
            formats_breakdown={"IMAGE_MASK": {"count": 3}},
        )
        result = _apply_precise_annotated_count(stats, self.root, self.rels)
        self.assertIs(result, stats)
        self.assertEqual(stats.annotated_images, 3)
        self.assertEqual(stats.mask_files, 3)
        self.assertEqual(stats.bbox_files, 0)
        self.assertEqual(stats.polygon_files, 0)
        self.assertTrue(stats.has_app_output)
        self.assertEqual(stats.app_progress.processed_images, 2)
        self.assertEqual(stats.app_progress.remaining_images, 1)
        self.assertEqual(stats.app_progress.progress_percent, 66.7)
        self.assertEqual(stats.app_progress.bbox_files, 2)
        self.assertEqual(stats.app_progress.total_boxes, 2)
        self.assertEqual(stats.app_progress.polygon_files, 0)
        self.assertNotIn("IMAGE_MASK", stats.app_progress.formats)

    def test_empty_recognized_output_root_exposes_zero_progress(self):
        with tempfile.TemporaryDirectory(prefix="ctl-empty-output-") as temp:
            root = Path(temp)
            image = root / "images" / "one.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "white").save(image)
            (root / "output").mkdir()
            stats = DatasetStats(
                total_images=1,
                annotated_images=0,
                formats=[],
            )
            result = _apply_precise_annotated_count(
                stats, root, ["images/one.png"]
            )
        self.assertIs(result, stats)
        self.assertTrue(stats.has_app_output)
        self.assertEqual(stats.app_progress.processed_images, 0)
        self.assertEqual(stats.app_progress.remaining_images, 1)
        self.assertEqual(stats.app_progress.progress_percent, 0.0)

    def test_dataset_without_output_keeps_single_source_view_contract(self):
        with tempfile.TemporaryDirectory(prefix="ctl-no-output-") as temp:
            root = Path(temp)
            image = root / "images" / "one.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "white").save(image)
            stats = DatasetStats(
                total_images=1,
                annotated_images=0,
                formats=[],
            )
            _apply_precise_annotated_count(stats, root, ["images/one.png"])
        self.assertFalse(stats.has_app_output)
        self.assertEqual(stats.app_progress.processed_images, 0)

    def test_singular_source_mask_root_is_indexed(self):
        index = load_or_build_index(str(self.root))
        self.assertEqual(len(index.images), 3)
        self.assertEqual(index.annotation_stats.mask_files, 3)
        self.assertEqual(index.annotation_stats.bbox_files, 0)
        self.assertEqual(index.annotation_stats.polygon_files, 0)

    def test_source_finder_excludes_app_output(self):
        found = find_source_annotation_files(self.rels[0], str(self.root))
        self.assertEqual(set(found), {"IMAGE_MASK"})
        self.assertEqual(Path(found["IMAGE_MASK"][0]).parent, self.root / "mask")

    def test_output_finder_excludes_source_mask(self):
        found = find_output_annotation_files(self.rels[0], str(self.root))
        self.assertIn("YOLO_BBOX", found)
        self.assertNotIn("IMAGE_MASK", found)

    def test_output_only_box_is_not_available_to_source_load_boxes(self):
        session = self._session()
        with patch.object(annotations, "get_session", return_value=session):
            with self.assertRaises(HTTPException) as raised:
                annotations.load_boxes_from_file(0)
        self.assertEqual(raised.exception.status_code, 404)

    def test_editable_restore_can_still_load_app_output(self):
        loaded = annotations._load_from_disk(
            str(self.root),
            self.rels[0],
            ["crack"],
            source_labels=["crack"],
            assignment_labels=["crack"],
            image_width=32,
            image_height=20,
            ann_finder=find_output_annotation_files,
        )
        self.assertEqual(len(loaded.boxes), 1)

    def test_mask_payload_uses_source_not_output(self):
        output_mask = self.root / "output" / "mask" / "binary_mask" / "image_001.png"
        output_mask.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (32, 20), 0).save(output_mask)
        payload = load_image_payload(str(self.root), self.rels[0])
        try:
            self.assertEqual(
                Path(payload["mask_path"]), self.root / "mask" / "image_001.png"
            )
            self.assertGreater(np.asarray(payload["mask"]).sum(), 0)
        finally:
            payload["image"].close()
            payload["mask"].close()

    def test_load_polygons_uses_source_mask_even_when_output_exists(self):
        session = self._session()
        with patch.object(annotations, "get_session", return_value=session):
            response = annotations.load_polygons_from_file(0)
        self.assertEqual(len(response.polygons), 1)

    def test_empty_output_file_does_not_count_as_progress(self):
        empty = self.root / "output" / "bbox" / "yolo" / "image_003.txt"
        empty.write_text("", encoding="utf-8")
        self.assertEqual(
            _count_annotation_domains(str(self.root), self.rels),
            (3, 2),
        )

    def test_source_yolo_and_mask_union_counts_image_once(self):
        labels = self.root / "labels"
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "image_001.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
        )
        self.assertEqual(
            _count_annotation_domains(str(self.root), self.rels),
            (3, 2),
        )

    def test_source_yolo_statistics_exclude_app_yolo(self):
        labels = self.root / "labels"
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "image_001.txt").write_text(
            "0 0.25 0.25 0.20 0.20\n", encoding="utf-8"
        )
        index = load_or_build_index(str(self.root))
        self.assertEqual(index.annotation_stats.bbox_files, 1)
        self.assertEqual(index.annotation_stats.total_boxes, 1)
        self.assertEqual(index.annotation_stats.polygon_files, 0)

    def test_load_boxes_prefers_source_and_never_uses_output_copy(self):
        labels = self.root / "labels"
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "image_001.txt").write_text(
            "0 0.25 0.25 0.20 0.20\n", encoding="utf-8"
        )
        session = self._session()
        with patch.object(annotations, "get_session", return_value=session):
            response = annotations.load_boxes_from_file(0)
        self.assertEqual(len(response.boxes), 1)
        self.assertLess(response.boxes[0][2], 16)

    def test_output_change_is_visible_on_next_inventory(self):
        self.assertEqual(_count_annotation_domains(str(self.root), self.rels)[1], 2)
        output = self.root / "output" / "bbox" / "yolo" / "image_003.txt"
        output.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        self.assertEqual(_count_annotation_domains(str(self.root), self.rels)[1], 3)

    def test_cached_output_statistics_invalidate_when_file_changes(self):
        first = DatasetStats(total_images=3, annotated_images=0, formats=[])
        _apply_precise_annotated_count(first, self.root, self.rels)
        self.assertEqual(first.app_progress.total_boxes, 2)

        output = self.root / "output" / "bbox" / "yolo" / "image_001.txt"
        output.write_text(
            "0 0.5 0.5 0.25 0.25\n0 0.25 0.25 0.1 0.1\n",
            encoding="utf-8",
        )
        second = DatasetStats(total_images=3, annotated_images=0, formats=[])
        _apply_precise_annotated_count(second, self.root, self.rels)
        self.assertEqual(second.app_progress.total_boxes, 3)

    def test_ctk_source_cache_does_not_expose_app_output(self):
        window = SegmentationAnnotator.__new__(SegmentationAnnotator)
        window.app_state = AppState()
        window.dataset_path = str(self.root)
        window._ann_files_cache = {}
        found = SegmentationAnnotator._get_ann_files_cached(window, self.rels[0])
        self.assertEqual(set(found), {"IMAGE_MASK"})


if __name__ == "__main__":
    unittest.main()

"""Trainer Phase 1B source-separated annotated-candidate inventory tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.state.app import ImageAnnotation
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    build_readiness_report,
    set_approval,
    write_content_record,
)
from gui.web.backend.api import trainer as trainer_api


class TrainerCandidateInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-trainer-inventory-")
        self.root = Path(self.temp.name)
        self.labels = ["crack", "spall"]

    def tearDown(self):
        self.temp.cleanup()

    def image(self, rel_path: str, size: tuple[int, int] = (20, 12)) -> str:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, "white").save(path)
        return rel_path

    @staticmethod
    def reviewed(label: str = "crack") -> ImageAnnotation:
        return ImageAnnotation(
            boxes=[[2.0, 2.0, 10.0, 8.0]],
            labels=[label],
            box_needs_review=[False],
            box_review_status=["reviewed"],
        )

    def test_app_inventory_is_annotated_only_and_domain_isolated(self):
        app = self.image("images/app.png")
        empty = self.image("images/empty.png")
        untouched = self.image("images/untouched.png")
        source_only = self.image("images/source.png")
        (self.root / "labels").mkdir()
        (self.root / "labels/source.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
        )
        write_content_record(self.root, app, self.reviewed(), self.labels)
        set_approval(
            self.root,
            app,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="test",
        )
        write_content_record(self.root, empty, ImageAnnotation(), self.labels)
        set_approval(
            self.root,
            empty,
            state=CONFIRMED_EMPTY,
            class_labels=self.labels,
            reviewer="test",
        )

        report = build_readiness_report(
            self.root, [untouched, source_only, empty, app], self.labels
        )
        self.assertEqual([item.rel_path for item in report.items], [app, empty])
        self.assertEqual(report.total_images, 4)
        self.assertEqual(report.candidate_images, 2)
        self.assertEqual(report.confirmed_empty_images, 1)
        self.assertTrue(all(item.source_domain == "app_output" for item in report.items))

    def test_source_masks_singular_plural_boxes_and_polygons_are_discovered(self):
        mask_one = self.image("images/mask-one.png")
        mask_two = self.image("images/mask-two.png")
        box = self.image("images/box.png")
        polygon = self.image("images/polygon.png")
        self.image("images/untouched.png")
        for folder, name in (("mask", "mask-one.png"), ("masks", "mask-two.png")):
            path = self.root / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (20, 12), 255).save(path)
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "box.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        (labels / "polygon.txt").write_text(
            "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
        )

        report = build_readiness_report(
            self.root,
            ["images/untouched.png", polygon, mask_two, box, mask_one],
            self.labels,
            annotation_source="source_dataset",
        )
        self.assertEqual(report.candidate_images, 4)
        by_path = {item.rel_path: item for item in report.items}
        self.assertEqual(by_path[mask_one].representations, ("masks",))
        self.assertEqual(by_path[mask_two].representations, ("masks",))
        self.assertEqual(by_path[box].representations, ("boxes",))
        self.assertEqual(by_path[polygon].representations, ("polygons",))
        self.assertTrue(all(item.selectable for item in report.items))

    def test_coco_and_voc_are_validated_without_duplicate_rows(self):
        coco = self.image("images/coco.png")
        voc = self.image("images/voc.png")
        annotations = self.root / "annotations"
        annotations.mkdir()
        (annotations / "annotations.json").write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": coco, "width": 20, "height": 12}],
                    "categories": [{"id": 1, "name": "crack"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [2, 2, 5, 4],
                            "segmentation": [[2, 2, 7, 2, 7, 6, 2, 6]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (annotations / "voc.xml").write_text(
            "<annotation><object><name>spall</name><bndbox>"
            "<xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>8</ymax>"
            "</bndbox></object></annotation>",
            encoding="utf-8",
        )
        report = build_readiness_report(
            self.root,
            [voc, coco],
            self.labels,
            annotation_source="source_dataset",
        )
        self.assertEqual(report.candidate_images, 2)
        self.assertEqual(len({item.stable_id for item in report.items}), 2)
        by_path = {item.rel_path: item for item in report.items}
        self.assertEqual(by_path[coco].representations, ("boxes", "polygons"))
        self.assertEqual(by_path[voc].representations, ("boxes",))

    def test_multiple_formats_are_one_selectable_warning_candidate(self):
        rel = self.image("images/both.png")
        (self.root / "labels").mkdir()
        (self.root / "labels/both.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
        )
        (self.root / "masks").mkdir()
        Image.new("L", (20, 12), 255).save(self.root / "masks/both.png")
        report = build_readiness_report(
            self.root, [rel], self.labels, annotation_source="source_dataset"
        )
        self.assertEqual(report.candidate_images, 1)
        self.assertEqual(report.items[0].state, "selectable_with_warning")
        self.assertTrue(report.items[0].selectable)
        self.assertEqual(report.items[0].representations, ("boxes", "masks"))

    def test_invalid_geometry_and_unresolved_labels_are_ineligible(self):
        invalid = self.image("images/invalid.png")
        unresolved = self.image("images/unresolved.png")
        labels = self.root / "labels"
        labels.mkdir()
        (labels / "invalid.txt").write_text("0 0.5 0.5 -0.2 0.4\n", encoding="utf-8")
        (labels / "unresolved.txt").write_text("7 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        report = build_readiness_report(
            self.root,
            [unresolved, invalid],
            self.labels,
            annotation_source="source_dataset",
        )
        self.assertEqual(report.ineligible_images, 2)
        codes = {item.rel_path: item.reason_codes for item in report.items}
        self.assertIn("invalid_geometry", codes[invalid])
        self.assertIn("unresolved_source_label", codes[unresolved])
        self.assertTrue(all(not item.selectable for item in report.items))

    def test_split_aware_duplicate_basenames_keep_distinct_ids(self):
        train = self.image("train/images/shared.png")
        val = self.image("val/images/shared.png")
        for split in ("train", "val"):
            path = self.root / split / "labels/shared.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        report = build_readiness_report(
            self.root,
            [val, train],
            self.labels,
            annotation_source="source_dataset",
        )
        self.assertEqual([item.rel_path for item in report.items], [train, val])
        self.assertEqual(len({item.stable_id for item in report.items}), 2)
        self.assertTrue(all(item.selectable for item in report.items))

    def test_pagination_and_selection_use_complete_deterministic_order(self):
        rels = [self.image(f"images/item-{index:03d}.png") for index in range(30)]
        for rel in rels:
            write_content_record(self.root, rel, self.reviewed(), self.labels)
            set_approval(
                self.root,
                rel,
                state=APPROVED_FOR_TRAINING,
                class_labels=self.labels,
                reviewer="test",
            )
        reversed_rels = list(reversed(rels))
        second_page = build_readiness_report(
            self.root, reversed_rels, self.labels, page=2, page_size=10
        )
        self.assertEqual(
            [item.rel_path for item in second_page.items],
            sorted(rels)[10:20],
        )
        session = SimpleNamespace(
            is_loaded=lambda: True,
            dataset_path=self.root,
            images=reversed_rels,
            labels=self.labels,
        )
        with patch.object(trainer_api, "get_session", return_value=session):
            selection = trainer_api.trainer_readiness_selection(
                annotation_source="app_output", mode="first_n", count=26
            )
            excessive = trainer_api.trainer_readiness_selection(
                annotation_source="app_output", mode="first_n", count=100
            )
        self.assertEqual(len(selection.stable_ids), 26)
        self.assertEqual(len(set(selection.stable_ids)), 26)
        full = build_readiness_report(
            self.root, reversed_rels, self.labels, page=1, page_size=30
        )
        self.assertEqual(selection.stable_ids, [item.stable_id for item in full.items[:26]])
        self.assertEqual(len(excessive.stable_ids), 30)
        self.assertEqual(
            excessive.message,
            "Only 30 selectable annotated images are available.",
        )

    def test_stale_app_approval_remains_visible_but_unselectable(self):
        rel = self.image("images/stale.png")
        write_content_record(self.root, rel, self.reviewed(), self.labels)
        set_approval(
            self.root,
            rel,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="test",
        )
        changed = self.reviewed()
        changed.boxes = [[3.0, 2.0, 11.0, 8.0]]
        write_content_record(self.root, rel, changed, self.labels)
        report = build_readiness_report(self.root, [rel], self.labels)
        self.assertEqual(report.stale_approval_images, 1)
        self.assertFalse(report.items[0].selectable)
        self.assertIn("annotations_changed", report.items[0].reason_codes)


if __name__ == "__main__":
    unittest.main()

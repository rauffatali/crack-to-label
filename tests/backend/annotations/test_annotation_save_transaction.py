from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gui.web.backend.services.annotation_persistence.annotation_save_transaction import (
    AnnotationPersistenceError,
    AnnotationValidationError,
    run_annotation_save_transaction,
    validate_annotation_geometry,
)


REL_PATH = "train/images/sample.png"


class AnnotationSaveTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / REL_PATH
        image.parent.mkdir(parents=True)
        image.write_bytes(b"source-image-is-never-replaced")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def live(self, relative: str) -> Path:
        return self.root / "train" / "output" / Path(relative)

    @staticmethod
    def write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_success_promotes_multiple_outputs_and_removes_obsolete(self) -> None:
        old_yolo = self.live("bbox/yolo/sample.txt")
        obsolete_mask = self.live("mask/binary_mask/sample.png")
        shared = self.live("METADATA.json")
        shared_coco = self.live("bbox/coco/_annotations.coco.json")
        self.write(old_yolo, "old")
        obsolete_mask.parent.mkdir(parents=True)
        obsolete_mask.write_bytes(b"old-mask")
        self.write(shared, json.dumps({"images": [{"image_id": "other.png"}]}))
        self.write(shared_coco, json.dumps({"images": [{"file_name": "other.png"}], "annotations": []}))
        source_before = (self.root / REL_PATH).read_bytes()

        def prepare(stage: Path) -> None:
            (stage / "train/output/bbox/yolo/sample.txt").unlink()
            (stage / "train/output/mask/binary_mask/sample.png").unlink()

        def export(stage: Path):
            self.write(stage / "train/output/bbox/yolo/sample.txt", "new")
            self.write(stage / "train/output/bbox/voc/sample.xml", "<annotation />")
            self.write(stage / "train/output/METADATA.json", json.dumps({"images": [{"image_id": REL_PATH}]}))
            self.write(stage / "train/output/bbox/coco/_annotations.coco.json", json.dumps({"images": [{"file_name": REL_PATH}], "annotations": []}))
            return [("YOLO", True, None), ("VOC", True, None), ("Metadata", True, None)]

        run_annotation_save_transaction(
            dataset_root=self.root,
            rel_path=REL_PATH,
            prepare_stage=prepare,
            stage_export=export,
        )

        self.assertEqual(old_yolo.read_text(encoding="utf-8"), "new")
        self.assertTrue(self.live("bbox/voc/sample.xml").exists())
        self.assertFalse(obsolete_mask.exists())
        self.assertEqual(json.loads(shared.read_text(encoding="utf-8"))["images"][0]["image_id"], REL_PATH)
        self.assertEqual(json.loads(shared_coco.read_text(encoding="utf-8"))["images"][0]["file_name"], REL_PATH)
        self.assertEqual((self.root / REL_PATH).read_bytes(), source_before)
        self.assertFalse(list(self.root.glob(".ctl-save-*")))

    def _assert_staging_failure_preserves_live(self, after_first_output: bool) -> None:
        first = self.live("bbox/yolo/sample.txt")
        second = self.live("bbox/voc/sample.xml")
        self.write(first, "old-yolo")
        self.write(second, "<old-voc />")

        def export(stage: Path):
            if after_first_output:
                self.write(stage / "train/output/bbox/yolo/sample.txt", "partial-new")
            raise AnnotationPersistenceError("staged exporter failed")

        with self.assertRaises(AnnotationPersistenceError):
            run_annotation_save_transaction(
                dataset_root=self.root,
                rel_path=REL_PATH,
                prepare_stage=lambda _stage: None,
                stage_export=export,
            )
        self.assertEqual(first.read_text(encoding="utf-8"), "old-yolo")
        self.assertEqual(second.read_text(encoding="utf-8"), "<old-voc />")
        self.assertFalse(list(self.root.glob(".ctl-save-*")))

    def test_exporter_failure_before_replacement_preserves_live(self) -> None:
        self._assert_staging_failure_preserves_live(False)

    def test_second_exporter_failure_after_first_succeeds_preserves_live(self) -> None:
        self._assert_staging_failure_preserves_live(True)

    def test_replace_failure_rolls_back_every_target(self) -> None:
        first = self.live("bbox/yolo/sample.txt")
        second = self.live("bbox/voc/sample.xml")
        self.write(first, "old-yolo")
        self.write(second, "<old-voc />")
        real_replace = os.replace
        staged_promotions = 0

        def failing_replace(source, destination):
            nonlocal staged_promotions
            source_path = Path(source)
            if "dataset" in source_path.parts and ".ctl-save-" in str(source_path):
                staged_promotions += 1
                if staged_promotions == 2:
                    raise PermissionError("simulated final commit denial")
            return real_replace(source, destination)

        def export(stage: Path):
            self.write(stage / "train/output/bbox/yolo/sample.txt", "new-yolo")
            self.write(stage / "train/output/bbox/voc/sample.xml", "<new-voc />")
            return [("YOLO", True, None), ("VOC", True, None)]

        with patch(
            "gui.web.backend.services.annotation_persistence.annotation_save_transaction.os.replace",
            side_effect=failing_replace,
        ):
            with self.assertRaises(AnnotationPersistenceError):
                run_annotation_save_transaction(
                    dataset_root=self.root,
                    rel_path=REL_PATH,
                    prepare_stage=lambda _stage: None,
                    stage_export=export,
                )

        self.assertEqual(first.read_text(encoding="utf-8"), "old-yolo")
        self.assertEqual(second.read_text(encoding="utf-8"), "<old-voc />")
        self.assertFalse(list(self.root.glob(".ctl-save-*")))

    def test_unsafe_geometry_is_rejected(self) -> None:
        invalid = [
            SimpleNamespace(boxes=[[0, 0, float("nan"), 1]], polygons=[]),
            SimpleNamespace(boxes=[[1, 0, 1, 1]], polygons=[]),
            SimpleNamespace(boxes=[], polygons=[[[0, 0], [1, 1], [2, 2]]]),
        ]
        for annotation in invalid:
            with self.subTest(annotation=annotation), self.assertRaises(AnnotationValidationError):
                validate_annotation_geometry(annotation)

    def test_transaction_rolls_back_on_exporter_failure(self) -> None:
        live = self.live("bbox/yolo/sample.txt")
        self.write(live, "old\n")

        def prepare(stage: Path):
            return None

        def stage_export(stage: Path):
            target = stage / "train/output/bbox/yolo/sample.txt"
            self.write(target, "new\n")
            raise RuntimeError("synthetic exporter failure")

        with self.assertRaises(AnnotationPersistenceError):
            run_annotation_save_transaction(
                dataset_root=self.root,
                rel_path=REL_PATH,
                stage_export=stage_export,
                prepare_stage=prepare,
            )
        self.assertEqual(live.read_text(encoding="utf-8"), "old\n")

    def test_transaction_removes_obsolete_managed_output_after_promotion(self) -> None:
        obsolete = self.live("bbox/yolo/sample.txt")
        self.write(obsolete, "old\n")

        def prepare(stage: Path):
            return None

        def stage_export(stage: Path):
            staged = stage / "train/output/bbox/yolo/sample.txt"
            staged.unlink()
            return "ok"

        self.assertEqual(
            run_annotation_save_transaction(
                dataset_root=self.root,
                rel_path=REL_PATH,
                stage_export=stage_export,
                prepare_stage=prepare,
            ),
            "ok",
        )
        self.assertFalse(obsolete.exists())


if __name__ == "__main__":
    unittest.main()

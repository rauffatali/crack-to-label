from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.io.data_loader import (
    find_annotation_files,
    find_output_annotation_files,
    find_image_mask_path,
    load_image_payload,
    load_images,
)
from core.io.export import sync_dataset_exports
from core.io.utils import (
    image_annotation_dir,
    image_output_group,
    image_path_context,
    resolve_dataset_export_dir,
)
from core.services.mask import polygons_from_mask
from core.state.app import AppState, ImageAnnotation
from gui.web.backend.api import annotations, dataset, images
from gui.web.backend.schemas import DatasetLoadRequest
from gui.web.backend.session import SessionState
from gui.web.backend.services.annotation_persistence.annotation_save_transaction import (
    AnnotationPersistenceError,
    run_annotation_save_transaction,
)


SIZE = (32, 20)


def _write_image(root: Path, rel: str, *, orientation: int = 1, size=SIZE) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", size, "white").save(path, exif=exif)
    return path


def _write_mask(root: Path, rel: str, boxes: list[tuple[int, int, int, int]]) -> Path:
    array = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        array[y1:y2, x1:x2] = 255
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(path)
    return path


def _session(root: Path, rels: list[str]) -> SessionState:
    state = AppState(dataset_path=root, images=rels, class_labels=["crack"])
    return SessionState(
        dataset_path=root,
        images=rels,
        labels=["crack"],
        source_labels=["crack"],
        app_state=state,
    )


class SplitMaskLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-split-mask-")
        self.root = Path(self.temp.name)
        self.rels = [
            "images/train/train_a.jpg",
            "images/train/shared_name.jpg",
            "images/val/val_a.jpg",
            "images/val/shared_name.jpg",
            "images/test/test_a.jpg",
        ]
        for rel in self.rels:
            _write_image(self.root, rel)
        _write_mask(self.root, "masks/train/train_a.png", [(2, 2, 10, 10)])
        _write_mask(self.root, "masks/train/shared_name.png", [(2, 2, 9, 9)])
        _write_mask(self.root, "masks/val/val_a.png", [(12, 3, 24, 15)])
        _write_mask(
            self.root,
            "masks/val/shared_name.png",
            [(2, 2, 8, 8), (20, 11, 29, 18)],
        )

    def tearDown(self):
        self.temp.cleanup()

    def _close_payload(self, payload):
        for key in ("image", "mask"):
            value = payload.get(key)
            if value is not None and hasattr(value, "close"):
                value.close()

    # Discovery and pairing -------------------------------------------------

    def test_01_train_image_pairs_with_train_mask(self):
        self.assertEqual(
            Path(find_image_mask_path(self.rels[0], str(self.root))),
            self.root / "masks/train/train_a.png",
        )

    def test_02_val_image_pairs_with_val_mask(self):
        self.assertEqual(
            Path(find_image_mask_path(self.rels[2], str(self.root))),
            self.root / "masks/val/val_a.png",
        )

    def test_03_test_image_without_mask_is_valid(self):
        self.assertIsNone(find_image_mask_path(self.rels[4], str(self.root)))

    def test_04_duplicate_basenames_remain_split_specific(self):
        train = Path(find_image_mask_path(self.rels[1], str(self.root)))
        val = Path(find_image_mask_path(self.rels[3], str(self.root)))
        self.assertNotEqual(train, val)
        self.assertEqual(train.parent.name, "train")
        self.assertEqual(val.parent.name, "val")

    def test_05_missing_train_mask_never_falls_back_to_val(self):
        rel = "images/train/val_a.jpg"
        _write_image(self.root, rel)
        self.assertIsNone(find_image_mask_path(rel, str(self.root)))

    def test_06_nested_relative_path_is_preserved(self):
        rel = "images/train/region/a.jpg"
        _write_image(self.root, rel)
        expected = _write_mask(self.root, "masks/train/region/a.png", [(1, 1, 5, 5)])
        self.assertEqual(Path(find_image_mask_path(rel, str(self.root))), expected)

    def test_07_supported_extensions_have_deterministic_precedence(self):
        rel = "images/train/extensions.jpg"
        _write_image(self.root, rel)
        png = _write_mask(self.root, "masks/train/extensions.png", [(1, 1, 4, 4)])
        _write_mask(self.root, "masks/train/extensions.tif", [(8, 8, 12, 12)])
        self.assertEqual(Path(find_image_mask_path(rel, str(self.root))), png)

    def test_08_mask_naming_transform_is_deterministic(self):
        rel = "images/train/named.jpg"
        _write_image(self.root, rel)
        preferred = _write_mask(self.root, "masks/train/named_mask.png", [(1, 1, 4, 4)])
        _write_mask(self.root, "masks/train/named.png", [(8, 8, 12, 12)])
        self.assertEqual(Path(find_image_mask_path(rel, str(self.root))), preferred)

    def test_09_windows_separators_preserve_split(self):
        resolved = find_image_mask_path("images\\val\\val_a.jpg", str(self.root))
        self.assertEqual(Path(resolved), self.root / "masks/val/val_a.png")

    def test_10_equivalent_dataset_roots_resolve_consistently(self):
        alternate = os.path.join(str(self.root), ".")
        self.assertEqual(
            os.path.normcase(os.path.realpath(find_image_mask_path(self.rels[0], str(self.root)))),
            os.path.normcase(os.path.realpath(find_image_mask_path(self.rels[0], alternate))),
        )

    # Dataset loading -------------------------------------------------------

    def test_11_recursive_dataset_open_discovers_all_split_images(self):
        self.assertEqual(load_images(str(self.root)), sorted(self.rels))

    def test_12_payload_loading_restores_train_and_val_masks(self):
        for rel in (self.rels[0], self.rels[2]):
            payload = load_image_payload(str(self.root), rel)
            try:
                self.assertIsNotNone(payload["mask"])
            finally:
                self._close_payload(payload)

    def test_13_test_payload_remains_present_and_unannotated(self):
        payload = load_image_payload(str(self.root), self.rels[4])
        try:
            self.assertIsNotNone(payload["image"])
            self.assertIsNone(payload["mask"])
        finally:
            self._close_payload(payload)

    def test_14_image_indices_keep_split_records(self):
        session = _session(self.root, sorted(self.rels))
        self.assertEqual(session.images[1], "images/train/shared_name.jpg")
        self.assertEqual(session.images[3], "images/val/shared_name.jpg")

    def test_15_dataset_switch_does_not_reuse_old_mask_path(self):
        other = self.root / "other"
        rel = "images/train/shared_name.jpg"
        _write_image(other, rel)
        new_mask = _write_mask(other, "masks/train/shared_name.png", [(15, 2, 25, 12)])
        self.assertEqual(Path(find_image_mask_path(rel, str(other))), new_mask)
        self.assertNotEqual(find_image_mask_path(rel, str(other)), find_image_mask_path(rel, str(self.root)))

    def test_16_reopen_reproduces_pairings(self):
        first = {rel: find_image_mask_path(rel, str(self.root)) for rel in self.rels}
        second = {rel: find_image_mask_path(rel, str(self.root)) for rel in load_images(str(self.root))}
        self.assertEqual(first, second)

    def test_17_partially_annotated_dataset_loads_without_global_failure(self):
        session = SessionState()
        with patch.object(dataset, "get_session", return_value=session):
            response = dataset.load_dataset(DatasetLoadRequest(path=str(self.root)))
        self.assertTrue(response.success)
        self.assertEqual(len(response.images), 5)
        self.assertEqual(response.stats.annotated_images, 4)

    # Preview and polygon conversion ---------------------------------------

    def test_18_mask_preview_resolves_train_mask(self):
        session = _session(self.root, self.rels)
        with patch.object(images, "get_session", return_value=session):
            response = images.image_mask(0, labels=False, size=None)
        self.assertEqual(response.status_code, 200)

    def test_19_load_polygons_resolves_same_train_mask(self):
        session = _session(self.root, self.rels)
        with patch.object(annotations, "get_session", return_value=session):
            response = annotations.load_polygons_from_file(0)
        self.assertEqual(len(response.polygons), 1)

    def test_20_preview_and_load_polygons_use_same_val_mask(self):
        session = _session(self.root, self.rels)
        payload = load_image_payload(str(self.root), self.rels[3])
        try:
            discovered = find_annotation_files(self.rels[3], str(self.root))["IMAGE_MASK"][0]
            self.assertEqual(Path(payload["mask_path"]), Path(discovered))
            with patch.object(annotations, "get_session", return_value=session):
                response = annotations.load_polygons_from_file(3)
            self.assertEqual(len(response.polygons), 2)
        finally:
            self._close_payload(payload)

    def test_21_preview_and_polygon_loader_share_orientation_context(self):
        session = _session(self.root, self.rels)
        calls = []
        real = annotations.load_and_binarize_mask
        base_payload = load_image_payload(str(self.root), self.rels[2])
        payload = {
            "image": base_payload["image"],
            "mask": None,
            "mask_path": base_payload["mask_path"],
            "orientation": base_payload["orientation"],
            "raw_size": base_payload["raw_size"],
        }
        if base_payload.get("mask") is not None:
            base_payload["mask"].close()

        def capture(path, *args, **kwargs):
            calls.append((kwargs.get("orientation"), kwargs.get("dataset_root"), kwargs.get("image_path")))
            return real(path, *args, **kwargs)

        with patch.object(annotations, "get_session", return_value=session), patch.object(
            images, "get_session", return_value=session
        ), patch.object(annotations, "load_image_payload", return_value=payload), patch.object(
            images, "_load_payload", return_value=payload
        ), patch.object(annotations, "load_and_binarize_mask", side_effect=capture), patch.object(
            images, "load_and_binarize_mask", side_effect=capture
        ):
            annotations.load_polygons_from_file(2)
            images.image_mask(2, labels=False, size=None)
        self.assertEqual(calls[0], calls[1])
        payload["image"].close()

    def test_22_missing_test_mask_keeps_404_endpoint_contract(self):
        session = _session(self.root, self.rels)
        with patch.object(images, "get_session", return_value=session):
            with self.assertRaises(Exception) as raised:
                images.image_mask(4, labels=False, size=None)
        self.assertEqual(raised.exception.status_code, 404)

    def test_23_multiple_components_become_multiple_polygons(self):
        session = _session(self.root, self.rels)
        with patch.object(annotations, "get_session", return_value=session):
            response = annotations.load_polygons_from_file(3)
        self.assertEqual(len(response.polygons), 2)

    def test_24_empty_mask_keeps_existing_empty_behavior(self):
        rel = "images/train/empty.jpg"
        _write_image(self.root, rel)
        _write_mask(self.root, "masks/train/empty.png", [])
        session = _session(self.root, [rel])
        with patch.object(annotations, "get_session", return_value=session):
            with self.assertRaises(Exception) as raised:
                annotations.load_polygons_from_file(0)
        self.assertEqual(raised.exception.status_code, 404)

    def test_25_class_mask_values_keep_component_semantics(self):
        array = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
        array[2:8, 2:8] = 1
        array[10:18, 20:30] = 2
        self.assertEqual(len(polygons_from_mask(array)), 2)

    def test_26_external_contour_hole_semantics_are_unchanged(self):
        array = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
        array[1:19, 1:31] = 255
        array[6:14, 8:24] = 0
        self.assertEqual(len(polygons_from_mask(array)), 1)

    # Split-aware output organization --------------------------------------

    def test_27_path_context_supports_both_split_layouts(self):
        self.assertEqual(image_path_context("images/train/a.jpg"), ("", "train/a.jpg"))
        self.assertEqual(image_path_context("train/images/a.jpg"), ("train", "a.jpg"))

    def test_28_output_groups_preserve_train_and_val(self):
        self.assertEqual(image_output_group("images/train/a.jpg"), "train")
        self.assertEqual(image_output_group("images/val/a.jpg"), "val")

    def test_29_nested_output_group_preserves_relative_parent(self):
        self.assertEqual(image_output_group("images/train/region/a.jpg"), "train/region")

    def test_30_train_and_val_outputs_do_not_overwrite(self):
        train = resolve_dataset_export_dir(str(self.root), self.rels[1], "output")
        val = resolve_dataset_export_dir(str(self.root), self.rels[3], "output")
        self.assertNotEqual(os.path.normpath(train), os.path.normpath(val))

    def test_31_standard_annotation_dirs_preserve_split(self):
        self.assertEqual(
            Path(image_annotation_dir(str(self.root), self.rels[0], "labels")),
            self.root / "labels/train",
        )

    def test_32_multi_format_sync_writes_duplicate_names_to_separate_splits(self):
        entries = {}
        for rel, x in ((self.rels[1], 2), (self.rels[3], 18)):
            entries[str(self.root / rel)] = ImageAnnotation(
                boxes=[[x, 2, x + 8, 10]], labels=["crack"]
            )
        results = sync_dataset_exports(
            str(self.root), self.rels, ["crack"], True, entries,
            True, False, False, False, False, False, False,
            export_yolo_bbox=True, export_yolo_seg=False,
        )
        self.assertTrue(all(ok for _, ok, _ in results))
        train = self.root / "output/train/bbox/yolo/shared_name.txt"
        val = self.root / "output/val/bbox/yolo/shared_name.txt"
        self.assertTrue(train.is_file())
        self.assertTrue(val.is_file())
        self.assertNotEqual(train.read_text(), val.read_text())

    def test_33_repeated_sync_is_semantically_idempotent(self):
        rel = self.rels[0]
        entries = {str(self.root / rel): ImageAnnotation(boxes=[[2, 2, 10, 10]], labels=["crack"])}
        args = (str(self.root), [rel], ["crack"], True, entries, True, False, False, False, False, False, False)
        sync_dataset_exports(*args, export_yolo_bbox=True, export_yolo_seg=False)
        path = self.root / "output/train/bbox/yolo/train_a.txt"
        first = path.read_text()
        sync_dataset_exports(*args, export_yolo_bbox=True, export_yolo_seg=False)
        self.assertEqual(path.read_text(), first)

    def test_34_legacy_split_layout_remains_supported(self):
        rel = "train/images/legacy.jpg"
        _write_image(self.root, rel)
        expected = _write_mask(self.root, "train/masks/legacy.png", [(2, 2, 8, 8)])
        self.assertEqual(Path(find_image_mask_path(rel, str(self.root))), expected)
        self.assertEqual(image_output_group(rel), "train")

    def test_35_transaction_failure_preserves_previous_split_output(self):
        live = self.root / "output/train/bbox/yolo/train_a.txt"
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text("old", encoding="utf-8")

        def fail(stage: Path):
            staged = stage / "output/train/bbox/yolo/train_a.txt"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text("partial", encoding="utf-8")
            raise AnnotationPersistenceError("synthetic failure")

        with self.assertRaises(AnnotationPersistenceError):
            run_annotation_save_transaction(
                dataset_root=self.root,
                rel_path=self.rels[0],
                prepare_stage=lambda _stage: None,
                stage_export=fail,
            )
        self.assertEqual(live.read_text(encoding="utf-8"), "old")

    def test_36_obsolete_cleanup_only_affects_matching_split(self):
        train = self.root / "output/train/bbox/yolo/shared_name.txt"
        val = self.root / "output/val/bbox/yolo/shared_name.txt"
        for path in (train, val):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(path.parent.parts[-4], encoding="utf-8")
        removed = annotations._remove_output_annotations_for_image(str(self.root), self.rels[1])
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(train.exists())
        self.assertTrue(val.exists())

    def test_37_generated_output_is_rediscovered_in_same_split(self):
        rel = self.rels[0]
        entries = {str(self.root / rel): ImageAnnotation(boxes=[[2, 2, 10, 10]], labels=["crack"])}
        sync_dataset_exports(
            str(self.root), [rel], ["crack"], True, entries,
            True, False, False, False, False, False, False,
            export_yolo_bbox=True, export_yolo_seg=False,
        )
        found = find_output_annotation_files(rel, str(self.root))["YOLO_BBOX"][0]
        self.assertEqual(Path(found), self.root / "output/train/bbox/yolo/train_a.txt")

    def test_38_manual_and_transactional_output_resolution_agree(self):
        direct = Path(resolve_dataset_export_dir(str(self.root), self.rels[2], "output"))
        from gui.web.backend.services.annotation_persistence.annotation_save_transaction import _output_base

        self.assertEqual(direct, _output_base(self.root, self.rels[2]))

    def test_39_validation_alias_layout_is_discovered_without_renaming(self):
        rel = "validation/images/a.jpg"
        _write_image(self.root, rel)
        expected = _write_mask(self.root, "validation/masks/a.png", [(2, 2, 8, 8)])
        self.assertIn(rel, load_images(str(self.root)))
        self.assertEqual(Path(find_image_mask_path(rel, str(self.root))), expected)
        self.assertEqual(dataset._infer_split(rel), "val")

    def test_40_non_square_exif_pair_is_aligned_in_split_layout(self):
        rel = "images/train/oriented.jpg"
        _write_image(self.root, rel, orientation=6, size=(40, 18))
        raw = np.zeros((18, 40), dtype=np.uint8)
        raw[3:12, 4:22] = 255
        path = self.root / "masks/train/oriented.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(raw, mode="L").save(path)
        payload = load_image_payload(str(self.root), rel)
        try:
            self.assertEqual(payload["image"].size, (18, 40))
            self.assertEqual(payload["mask"].size, (18, 40))
        finally:
            self._close_payload(payload)


if __name__ == "__main__":
    unittest.main()

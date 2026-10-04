from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.io.data_loader import (
    _load_mask_array,
    annotation_read_context,
    find_mask_file,
    load_voc_annotations,
)
from core.io.utils import image_mask_patterns
from core.trainer.output_identity import (
    RawOutputValidationError,
    _validate_output_files,
    compute_raw_app_output_identity,
)
from core.trainer.output_inventory import InventoryError, InventoryReadContext, build_inventory
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    AppOutputLifecycle,
    approval_manifest_path,
    content_record_path,
)
import core.trainer.output_identity as output_identity


class IdentityReadContextTests(unittest.TestCase):
    def _image(self, root: Path, rel_path: str, color=(20, 30, 40)) -> None:
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color).save(path)

    def _session(self, root: Path, images: list[str], labels=None):
        return SimpleNamespace(
            dataset_path=root,
            images=list(images),
            labels=list(labels or ["crack"]),
            app_state=object(),
            _lock=threading.RLock(),
        )

    def test_operation_counts_at_100_500_and_2000_candidates(self) -> None:
        for count in (100, 500, 2000):
            with self.subTest(candidate_count=count), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                output = root / "output"
                yolo = output / "bbox" / "yolo"
                yolo.mkdir(parents=True)
                images = [f"images/{index:05d}.png" for index in range(count)]
                approvals = {}
                metadata_records = []
                zero = "0" * 64
                one = "1" * 64
                two = "2" * 64
                for index, rel_path in enumerate(images):
                    self._image(root, rel_path, (index % 255, 1, 2))
                    if index == 0:
                        voc = output / "bbox" / "voc" / f"{index:05d}.xml"
                        voc.parent.mkdir(parents=True, exist_ok=True)
                        voc.write_text(
                            "<annotation><object><name>crack</name><bndbox>"
                            "<xmin>3</xmin><ymin>3</ymin><xmax>5</xmax><ymax>5</ymax>"
                            "</bndbox></object><segmented>1</segmented></annotation>",
                            encoding="utf-8",
                        )
                        mask = np.zeros((8, 8), dtype=np.uint8)
                        mask[3:5, 3:5] = 1
                        mask_path = (
                            output
                            / "mask"
                            / "voc"
                            / "SegmentationClass"
                            / f"{index:05d}.png"
                        )
                        mask_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(mask).save(mask_path)
                    else:
                        (yolo / f"{index:05d}.txt").write_text(
                            "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
                        )
                    metadata_records.append(
                        {
                            "image_id": rel_path,
                            "annotation_format": "bbox",
                            "canonical_label": "crack",
                            "instance_id": 1,
                            "geometry": {"bbox_xyxy": [3, 3, 5, 5]},
                            "needs_review": False,
                            "review_status": "reviewed",
                        }
                    )
                    record_path = content_record_path(root, rel_path)
                    record_path.parent.mkdir(parents=True, exist_ok=True)
                    record_path.write_text(
                        json.dumps(
                            {
                                "schema_version": 2,
                                "normalized_rel_path": rel_path,
                                "raw_identity_digest": zero,
                                "annotation_digest": one,
                                "class_map_digest": two,
                                "annotation_count": 1,
                            }
                        ),
                        encoding="utf-8",
                    )
                    approvals[rel_path] = {
                        "schema_version": 2,
                        "state": APPROVED_FOR_TRAINING,
                        "approved_identity_digest": zero,
                        "approved_at": "2026-01-01T00:00:00Z",
                    }
                (output / "METADATA.json").write_text(
                    json.dumps({"annotations": metadata_records}), encoding="utf-8"
                )
                manifest = approval_manifest_path(root, images[0])
                manifest.parent.mkdir(parents=True, exist_ok=True)
                manifest.write_text(
                    json.dumps({"schema_version": 2, "approvals": approvals}),
                    encoding="utf-8",
                )
                inventory = build_inventory(self._session(root, images))
                counts = inventory.operation_counts
                self.assertEqual(inventory.summary["candidate_images"], count)
                self.assertEqual(counts["root_resolutions"], 1)
                self.assertLessEqual(counts["directory_scans"], 20)
                self.assertEqual(counts["metadata_parses"], 1)
                self.assertEqual(counts["approval_parses"], 1)
                self.assertEqual(counts["coco_parses"], 0)
                self.assertEqual(counts["mask_decodes"], 1)
                self.assertEqual(counts["image_hashes"], count)
                self.assertEqual(counts["annotation_parses"], count)
                self.assertEqual(counts["content_reads"], count)
                self.assertEqual(counts["verification_reads"], 3 * count + 3)

    def test_shared_coco_document_and_indexes_are_built_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = [f"images/{index}.png" for index in range(12)]
            coco_root = root / "output" / "bbox" / "coco"
            coco_root.mkdir(parents=True)
            coco_images = []
            annotations = []
            for index, rel_path in enumerate(images):
                self._image(root, rel_path)
                coco_images.append({"id": index, "file_name": rel_path})
                annotations.append(
                    {"id": index, "image_id": index, "category_id": 1, "bbox": [1, 1, 3, 3]}
                )
            (coco_root / "annotations.json").write_text(
                json.dumps(
                    {
                        "images": coco_images,
                        "categories": [{"id": 1, "name": "crack"}],
                        "annotations": annotations,
                    }
                ),
                encoding="utf-8",
            )
            inventory = build_inventory(self._session(root, images))
            self.assertEqual(inventory.summary["candidate_images"], len(images))
            self.assertEqual(inventory.operation_counts["coco_parses"], 1)
            self.assertEqual(inventory.operation_counts["annotation_parses"], 1)

    def test_cached_metadata_parse_errors_fail_closed_for_every_row(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = ["images/a.png", "images/b.png"]
            output = root / "output" / "bbox" / "yolo"
            output.mkdir(parents=True)
            for rel_path in images:
                self._image(root, rel_path)
                (output / f"{Path(rel_path).stem}.txt").write_text(
                    "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
                )
            (root / "output" / "METADATA.json").write_text("{", encoding="utf-8")
            inventory = build_inventory(self._session(root, images))
            self.assertEqual([row["state"] for row in inventory.items], ["invalid", "invalid"])
            self.assertEqual(
                [row["reason_code"] for row in inventory.items],
                ["invalid_review_metadata", "invalid_review_metadata"],
            )
            self.assertEqual(inventory.operation_counts["metadata_parses"], 1)

    def test_replaced_shared_document_is_detected_in_the_same_request(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "output" / "METADATA.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"annotations":[]}', encoding="utf-8")
            context = InventoryReadContext(root)
            self.assertEqual(context.json_document(path, root), {"annotations": []})
            stat_before = path.stat()
            with path.open("r+b") as handle:
                handle.seek(0)
                handle.write(b'{"annotations":{}}')
                handle.truncate()
            os.utime(path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
            stat_after = path.stat()
            self.assertEqual(stat_after.st_size, stat_before.st_size)
            self.assertEqual(stat_after.st_mtime_ns, stat_before.st_mtime_ns)
            with self.assertRaises(InventoryError) as raised:
                context.verify_cached_inputs()
            self.assertEqual(raised.exception.code, "input_changed")

    def test_cached_approval_and_metadata_mutations_fail_final_verification(self) -> None:
        rel_path = "images/a.png"
        for kind in ("approval", "metadata"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self._image(root, rel_path)
                output = root / "output"
                yolo = output / "bbox" / "yolo" / "a.txt"
                yolo.parent.mkdir(parents=True)
                yolo.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
                metadata = output / "METADATA.json"
                metadata.write_text(
                    json.dumps(
                        {
                            "annotations": [
                                {
                                    "image_id": rel_path,
                                    "annotation_format": "bbox",
                                    "canonical_label": "crack",
                                    "instance_id": 1,
                                    "geometry": {"bbox_xyxy": [3, 3, 5, 5]},
                                    "needs_review": False,
                                    "review_status": "reviewed",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                lifecycle = AppOutputLifecycle(root, ["crack"])
                lifecycle.adopt(
                    rel_path,
                    expected_raw_identity=lifecycle.current_identity(rel_path).raw_identity_digest,
                )
                lifecycle.approve(
                    rel_path,
                    expected_raw_identity=lifecycle.current_identity(rel_path).raw_identity_digest,
                    state=APPROVED_FOR_TRAINING,
                )
                manifest = approval_manifest_path(root, rel_path)
                changed = [False]
                original_status = AppOutputLifecycle.status

                def mutate_after_status(service, path, *, read_context=None):
                    status = original_status(service, path, read_context=read_context)
                    if not changed[0]:
                        target = manifest if kind == "approval" else metadata
                        stat_before = target.stat()
                        old_bytes = target.read_bytes()
                        old_text = old_bytes.decode("utf-8")
                        if kind == "approval":
                            new_text = old_text.replace(rel_path, "images/b.png", 1)
                        else:
                            new_text = old_text.replace("reviewed", "declined", 1)
                        new_bytes = new_text.encode("utf-8")
                        self.assertEqual(len(new_bytes), len(old_bytes))
                        with target.open("r+b") as handle:
                            handle.seek(0)
                            handle.write(new_bytes)
                            handle.truncate()
                        os.utime(
                            target,
                            ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns),
                        )
                        stat_after = target.stat()
                        self.assertEqual(stat_after.st_size, stat_before.st_size)
                        self.assertEqual(stat_after.st_mtime_ns, stat_before.st_mtime_ns)
                        if os.name == "nt":
                            self.assertEqual(stat_after.st_ino, stat_before.st_ino)
                            self.assertEqual(stat_after.st_ctime_ns, stat_before.st_ctime_ns)
                        changed[0] = True
                    return status

                session = self._session(root, [rel_path])
                with patch.object(
                    AppOutputLifecycle,
                    "status",
                    new=mutate_after_status,
                ):
                    with self.assertRaises(InventoryError) as raised:
                        build_inventory(session)
                self.assertTrue(changed[0])
                self.assertEqual(raised.exception.code, "input_changed")

    def test_cached_file_hit_rechecks_parent_reparse_components(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "output" / "annotations.txt"
            path.parent.mkdir(parents=True)
            path.write_text("safe", encoding="utf-8")
            context = InventoryReadContext(root)
            self.assertEqual(context.read_bytes(path, root), b"safe")
            parent_stat = path.parent.lstat()
            original = output_identity._is_reparse_info

            def mark_output_directory(info):
                if (info.st_dev, info.st_ino) == (parent_stat.st_dev, parent_stat.st_ino):
                    return True
                return original(info)

            with patch.object(output_identity, "_is_reparse_info", side_effect=mark_output_directory):
                with self.assertRaises(RawOutputValidationError) as raised:
                    context.read_bytes(path, root)
            self.assertEqual(raised.exception.code, "input_changed")

    def test_mask_validation_and_loading_decode_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            xml_path = output / "bbox" / "voc" / "mask.xml"
            mask_path = output / "mask" / "voc" / "SegmentationClass" / "mask.png"
            xml_path.parent.mkdir(parents=True)
            mask_path.parent.mkdir(parents=True)
            xml_path.write_text(
                "<annotation><object><name>crack</name><bndbox>"
                "<xmin>1</xmin><ymin>1</ymin><xmax>4</xmax><ymax>4</ymax>"
                "</bndbox></object><segmented>1</segmented></annotation>",
                encoding="utf-8",
            )
            mask = np.zeros((8, 8), dtype=np.uint8)
            mask[1:4, 1:4] = 1
            Image.fromarray(mask).save(mask_path)
            context = InventoryReadContext(root)
            with annotation_read_context(context):
                _validate_output_files({xml_path, mask_path}, ["crack"], context)
                boxes, _, polygons, _ = load_voc_annotations(
                    str(xml_path), str(mask_path), ["crack"]
                )
                self.assertEqual(_load_mask_array(str(mask_path), context).flags.writeable, False)
            self.assertEqual(boxes, [[1, 1, 4, 4]])
            self.assertTrue(polygons)
            self.assertEqual(context.operation_counts["mask_decodes"], 1)
            self.assertEqual(context.operation_counts["verification_reads"], 0)

    def test_default_mask_lookup_remains_case_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            actual = root / "A_mask.png"
            Image.new("L", (2, 2), 0).save(actual)
            self.assertIn("a_mask.png", image_mask_patterns("a"))
            self.assertIsNone(find_mask_file("a.png", str(root), directory_cache={}))

    def test_same_size_same_mtime_image_replacement_changes_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rel_path = "images/same.png"
            image_path = root / rel_path
            self._image(root, rel_path, (10, 20, 30))
            output = root / "output" / "bbox" / "yolo" / "same.txt"
            output.parent.mkdir(parents=True)
            output.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            first_bytes = image_path.read_bytes()
            original_stat = image_path.stat()
            first_identity = compute_raw_app_output_identity(
                root, rel_path, ["crack"], read_context=InventoryReadContext(root)
            ).raw_identity_digest
            Image.new("RGB", (8, 8), (70, 80, 90)).save(image_path)
            second_bytes = image_path.read_bytes()
            self.assertEqual(len(first_bytes), len(second_bytes))
            os.utime(image_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            second_identity = compute_raw_app_output_identity(
                root, rel_path, ["crack"], read_context=InventoryReadContext(root)
            ).raw_identity_digest
            self.assertNotEqual(first_identity, second_identity)

    def test_read_context_rejects_paths_outside_its_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as external:
            root = Path(temp)
            outside = Path(external) / "annotation.txt"
            outside.write_text("private", encoding="utf-8")
            context = InventoryReadContext(root)
            with self.assertRaises(RawOutputValidationError) as raised:
                context.read_bytes(outside, root)
            self.assertEqual(raised.exception.code, "unsafe_path")

    def test_read_context_rechecks_reparse_components_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "output" / "annotations.txt"
            path.parent.mkdir(parents=True)
            path.write_text("safe", encoding="utf-8")
            context = InventoryReadContext(root)
            parent_stat = path.parent.lstat()
            original = output_identity._is_reparse_info

            def mark_output_directory(info):
                if (info.st_dev, info.st_ino) == (parent_stat.st_dev, parent_stat.st_ino):
                    return True
                return original(info)

            with patch.object(output_identity, "_is_reparse_info", side_effect=mark_output_directory):
                with self.assertRaises(RawOutputValidationError) as raised:
                    context.read_bytes(path, root)
            self.assertEqual(raised.exception.code, "unsafe_path")

    def test_malformed_text_encoding_remains_an_invalid_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rel_path = "images/bad.png"
            self._image(root, rel_path)
            output = root / "output" / "bbox" / "yolo"
            output.mkdir(parents=True)
            (output / "bad.txt").write_bytes(b"\xff")
            inventory = build_inventory(self._session(root, [rel_path]))
            self.assertEqual(len(inventory.items), 1)
            self.assertEqual(inventory.items[0]["state"], "invalid")
            self.assertEqual(inventory.items[0]["reason_code"], "malformed_annotations")


if __name__ == "__main__":
    unittest.main()

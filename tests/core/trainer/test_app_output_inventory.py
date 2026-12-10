from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.output_inventory import (
    InventoryError,
    _assert_no_physical_aliases,
    build_inventory,
    filter_and_page,
)
from core.trainer.output_identity import normalize_rel_path
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    AppOutputLifecycle,
    approval_manifest_path,
    content_record_key,
    content_record_path,
)


class AppOutputInventoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.labels = ["crack"]
        self.images = [
            "images/z.png",
            "images/a.png",
            "images/awaiting.png",
            "images/approved.png",
            "images/stale.png",
            "images/empty.png",
            "images/invalid.png",
            "images/train/nested/legacy.png",
            "images/metadata_only.png",
        ]
        for index, rel_path in enumerate(self.images):
            path = self.root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (index, 20, 30)).save(path)
        self.service = AppOutputLifecycle(self.root, self.labels)
        for rel_path in self.images[:-2]:
            content = "" if rel_path.endswith("empty.png") else "0 0.5 0.5 0.25 0.25\n"
            self.write_yolo(rel_path, content)
        self.write_yolo("images/invalid.png", "malformed yolo row\n")
        self.write_yolo(
            "images/train/nested/legacy.png",
            "0 0.5 0.5 0.25 0.25\n",
            legacy=True,
        )
        # A shared sidecar alone must not make its image a candidate.
        self.output_root("images/metadata_only.png").mkdir(parents=True, exist_ok=True)
        metadata = self.root / "output" / "METADATA.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text('{"annotations":[]}', encoding="utf-8")

        self.adopt("images/awaiting.png")
        self.adopt("images/approved.png")
        self.service.approve(
            "images/approved.png",
            expected_raw_identity=self.identity("images/approved.png"),
            state=APPROVED_FOR_TRAINING,
        )
        self.adopt("images/stale.png")
        self.write_yolo("images/stale.png", "0 0.5 0.5 0.35 0.25\n")
        self.adopt("images/empty.png")
        self.service.approve(
            "images/empty.png",
            expected_raw_identity=self.identity("images/empty.png"),
            state=CONFIRMED_EMPTY,
        )
        self.session = self.session_for(self.images)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def output_root(self, rel_path: str) -> Path:
        return Path(resolve_dataset_export_dir(str(self.root), rel_path, "output", use_split_dirs=True))

    def write_yolo(self, rel_path: str, text: str, *, legacy: bool = False) -> Path:
        root = self.output_root(rel_path)
        if legacy and rel_path.startswith("images/train/"):
            root = self.root / "train" / Path(rel_path).relative_to("images/train").parent / "output"
        path = root / "bbox" / "yolo" / f"{Path(rel_path).stem}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def identity(self, rel_path: str) -> str:
        return self.service.current_identity(rel_path).raw_identity_digest

    def adopt(self, rel_path: str) -> None:
        self.service.adopt(rel_path, expected_raw_identity=self.identity(rel_path))

    def session_for(self, images):
        return SimpleNamespace(
            dataset_path=self.root,
            images=list(images),
            labels=list(self.labels),
            app_state=object(),
            _lock=threading.RLock(),
        )

    def test_candidate_states_match_slice_2a_and_summarize_empty_rows(self) -> None:
        inventory = build_inventory(self.session)
        rows = {row["normalized_rel_path"]: row for row in inventory.items}
        self.assertNotIn("images/metadata_only.png", rows)
        self.assertEqual(rows["images/z.png"]["state"], "requires_adoption")
        self.assertEqual(rows["images/awaiting.png"]["state"], "awaiting_approval")
        self.assertEqual(rows["images/approved.png"]["state"], "approved")
        self.assertEqual(rows["images/stale.png"]["state"], "stale")
        self.assertEqual(rows["images/invalid.png"]["state"], "invalid")
        self.assertEqual(rows["images/empty.png"]["state"], "approved")
        self.assertTrue(rows["images/empty.png"]["eligible"])
        self.assertEqual(rows["images/empty.png"]["annotation_mode"], "empty")
        self.assertEqual(rows["images/approved.png"]["annotation_mode"], "nonempty")
        self.assertEqual(rows["images/train/nested/legacy.png"]["state"], "requires_adoption")
        for rel_path, row in rows.items():
            direct = self.service.status(rel_path).to_dict()
            for field in (
                "state",
                "eligible",
                "reason_code",
                "current_raw_identity",
                "adopted_identity",
                "approved_identity",
                "annotation_count",
                "class_map_digest",
                "approval_state",
            ):
                self.assertEqual(row[field], direct[field], (rel_path, field))
            self.assertEqual(row["stable_image_id"], content_record_key(rel_path))
        self.assertEqual(inventory.summary["candidate_images"], len(rows))
        self.assertEqual(
            sum(inventory.summary[state] for state in ("invalid", "requires_adoption", "awaiting_approval", "stale", "approved")),
            len(rows),
        )
        self.assertEqual(inventory.summary["eligible"], 2)
        self.assertEqual(inventory.summary["confirmed_empty"], 1)
        self.assertEqual(inventory.summary["nonempty_approved"], 1)

    def test_order_filters_and_bounded_pagination(self) -> None:
        inventory = build_inventory(self.session)
        paths = [row["normalized_rel_path"] for row in inventory.items]
        self.assertEqual(paths, sorted(paths, key=lambda p: (p.casefold(), p, content_record_key(p))))
        first = filter_and_page(inventory, page=1, page_size=2)
        beyond = filter_and_page(inventory, page=100, page_size=2)
        self.assertEqual(first["total_pages"], (len(paths) + 1) // 2)
        self.assertEqual(len(first["items"]), 2)
        self.assertEqual(beyond["items"], [])
        self.assertEqual(beyond["summary"], first["summary"])
        empty = filter_and_page(inventory, page=1, page_size=10, state="approved", annotation_mode="empty")
        self.assertEqual(empty["matched_count"], 1)
        self.assertEqual(empty["items"][0]["normalized_rel_path"], "images/empty.png")
        selected = filter_and_page(inventory, page=1, page_size=50, path_contains="TRAIN/NESTED")
        self.assertEqual(selected["matched_count"], 1)
        self.assertEqual(selected["items"][0]["normalized_rel_path"], "images/train/nested/legacy.png")

    def test_duplicate_normalized_session_paths_fail_safely(self) -> None:
        duplicate = self.session_for(["images/a.png", "images/./a.png"])
        with self.assertRaises(InventoryError) as raised:
            build_inventory(duplicate)
        self.assertEqual(raised.exception.code, "duplicate_image_path")
        self.assertEqual(normalize_rel_path("images/./a.png"), "images/a.png")

    def test_physical_aliases_fail_without_merging_image_paths(self) -> None:
        paths = ("images/a.png", "images/A.png")
        with patch(
            "core.trainer.output_inventory._physical_file_identity",
            side_effect=[("file_id", 7, 11), ("file_id", 7, 11)],
        ):
            with self.assertRaises(InventoryError) as raised:
                _assert_no_physical_aliases(self.root, paths)
        self.assertEqual(raised.exception.code, "physical_image_alias")

        with patch(
            "core.trainer.output_inventory._physical_file_identity",
            side_effect=[("file_id", 7, 11), ("file_id", 7, 12)],
        ):
            _assert_no_physical_aliases(self.root, ("images/a.png", "images/a1.png"))

    def test_case_only_paths_are_rejected_only_when_they_alias_on_this_volume(self) -> None:
        lower = self.root / "images" / "a.png"
        upper = self.root / "images" / "A.png"
        if upper.exists() and os.path.samefile(lower, upper):
            with self.assertRaises(InventoryError) as raised:
                build_inventory(self.session_for(["images/a.png", "images/A.png"]))
            self.assertEqual(raised.exception.code, "physical_image_alias")
        else:
            Image.new("RGB", (16, 16), "white").save(upper)
            inventory = build_inventory(self.session_for(["images/a.png", "images/A.png"]))
            self.assertEqual([item["normalized_rel_path"] for item in inventory.items], ["images/a.png"])

            self.write_yolo("images/A.png", "0 0.5 0.5 0.25 0.25\n")
            inventory = build_inventory(self.session_for(["images/a.png", "images/A.png"]))
            self.assertEqual({item["normalized_rel_path"] for item in inventory.items}, {"images/a.png", "images/A.png"})
            self.assertEqual(len({item["stable_image_id"] for item in inventory.items}), 2)

    def test_content_record_evidence_can_create_candidate_without_current_output(self) -> None:
        rel_path = "images/content_only.png"
        image = self.root / rel_path
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), "white").save(image)
        content_record_path(self.root, rel_path).parent.mkdir(parents=True, exist_ok=True)
        content_record_path(self.root, rel_path).write_text("{}", encoding="utf-8")
        inventory = build_inventory(self.session_for([rel_path]))
        self.assertEqual(len(inventory.items), 1)
        self.assertEqual(inventory.items[0]["state"], "invalid")
        self.assertEqual(inventory.items[0]["reason_code"], "missing_output")

    def test_exact_approval_evidence_can_create_a_candidate_without_output(self) -> None:
        rel_path = "images/approved_only.png"
        self._image_for(rel_path)
        manifest = approval_manifest_path(self.root, rel_path)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "approvals": {
                        rel_path: {
                            "schema_version": 2,
                            "state": APPROVED_FOR_TRAINING,
                            "approved_identity_digest": "0" * 64,
                            "approved_at": "2026-01-01T00:00:00Z",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        inventory = build_inventory(self.session_for([rel_path]))
        self.assertEqual(len(inventory.items), 1)
        self.assertEqual(inventory.items[0]["reason_code"], "missing_output")

    def test_canonical_and_legacy_output_conflict_matches_slice_2a(self) -> None:
        rel_path = "images/train/nested/legacy.png"
        self.write_yolo(rel_path, "0 0.5 0.5 0.35 0.25\n")
        inventory = build_inventory(self.session_for([rel_path]))
        row = inventory.items[0]
        direct = self.service.status(rel_path)
        self.assertEqual(row["state"], "invalid")
        self.assertEqual(row["reason_code"], "conflicting_output_roots")
        self.assertEqual(row["state"], direct.state)
        self.assertEqual(row["reason_code"], direct.reason_code)

    def _image_for(self, rel_path: str) -> None:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), "white").save(path)


if __name__ == "__main__":
    unittest.main()

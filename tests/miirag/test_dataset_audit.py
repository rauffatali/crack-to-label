"""Tests for the MIIRAG local dataset-audit utility."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.miirag.dataset_audit import audit_dataset, write_audit_report


class DatasetAuditTests(unittest.TestCase):
    """Exercise pairing, issue detection, dimensions and report persistence."""

    @staticmethod
    def _image(path: Path, size: tuple[int, int] = (32, 24), value: int = 0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", size, color=value).save(path)

    def test_complete_edmcrack_layout_is_ready_for_split(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._image(root / "images" / "001.jpg", (40, 30), 120)
            self._image(root / "annotations" / "001.png", (40, 30), 255)
            self._image(root / "images" / "002.jpg", (40, 30), 80)
            self._image(root / "annotations" / "002.png", (40, 30), 0)

            report = audit_dataset(root)

            self.assertEqual(report["summary"]["image_count"], 2)
            self.assertEqual(report["summary"]["mask_image_count"], 2)
            self.assertEqual(report["summary"]["paired_count"], 2)
            self.assertTrue(report["summary"]["ready_for_split"])
            self.assertEqual(report["dimensions"]["images"], {"40x30": 2})
            self.assertEqual(report["dimensions"]["masks"], {"40x30": 2})
            self.assertEqual({pair["mask_source"] for pair in report["pairs"]}, {"annotations"})
            self.assertEqual(len(report["inventory_digest"]), 64)

    def test_missing_orphan_and_dimension_mismatch_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._image(root / "images" / "paired.jpg", (40, 30), 100)
            self._image(root / "annotations" / "paired.png", (20, 30), 255)
            self._image(root / "images" / "missing.jpg", (40, 30), 100)
            self._image(root / "annotations" / "orphan.png", (40, 30), 255)

            report = audit_dataset(root)
            summary = report["summary"]

            self.assertFalse(summary["ready_for_split"])
            self.assertEqual(summary["missing_mask_count"], 1)
            self.assertEqual(summary["orphan_mask_count"], 1)
            self.assertEqual(summary["dimension_mismatch_count"], 1)
            self.assertEqual(report["issues"]["missing_masks"], ["images/missing.jpg"])
            self.assertEqual(report["issues"]["orphan_masks"], ["annotations/orphan.png"])

    def test_duplicate_image_stems_are_flagged_across_nested_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._image(root / "images" / "region_a" / "road.jpg")
            self._image(root / "annotations" / "region_a" / "road.png")
            self._image(root / "images" / "region_b" / "road.jpg")
            self._image(root / "annotations" / "region_b" / "road.png")

            report = audit_dataset(root)

            self.assertFalse(report["summary"]["ready_for_split"])
            self.assertEqual(report["summary"]["duplicate_image_stem_count"], 1)
            self.assertEqual(
                report["issues"]["duplicate_image_stems"]["road"],
                ["images/region_a/road.jpg", "images/region_b/road.jpg"],
            )

    def test_canonical_masks_directory_has_priority_over_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._image(root / "images" / "001.jpg")
            self._image(root / "masks" / "001.png")
            self._image(root / "annotations" / "001.png")

            report = audit_dataset(root)

            self.assertEqual(report["pairs"][0]["mask"], "masks/001.png")
            self.assertEqual(report["pairs"][0]["mask_source"], "masks")
            # The lower-priority duplicate remains visible as an orphan instead
            # of being silently ignored.
            self.assertEqual(report["issues"]["orphan_masks"], ["annotations/001.png"])
            self.assertFalse(report["summary"]["ready_for_split"])

    def test_inventory_only_mode_skips_dimension_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            self._image(root / "images" / "001.jpg", (40, 30))
            self._image(root / "annotations" / "001.png", (10, 10))

            report = audit_dataset(root, inspect_dimensions=False)

            self.assertTrue(report["summary"]["ready_for_split"])
            self.assertEqual(report["summary"]["dimension_mismatch_count"], 0)
            self.assertEqual(report["dimensions"]["images"], {})
            self.assertNotIn("image_size", report["pairs"][0])

    def test_report_can_be_written_and_loaded_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir) / "dataset"
            self._image(root / "images" / "001.jpg")
            self._image(root / "annotations" / "001.png")
            report = audit_dataset(root)

            destination = write_audit_report(
                report,
                Path(tempdir) / "reports" / "audit.json",
            )
            loaded = json.loads(destination.read_text(encoding="utf-8"))

            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(loaded["summary"], report["summary"])
            self.assertFalse(destination.with_suffix(".json.tmp").exists())

    def test_missing_dataset_path_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            missing = Path(tempdir) / "does-not-exist"
            with self.assertRaises(FileNotFoundError):
                audit_dataset(missing)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

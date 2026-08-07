"""Tests for freezing the baseline split from a completed dataset audit."""

from __future__ import annotations

from datetime import datetime, timezone
import copy
import json
from pathlib import Path
import unittest

from core.miirag.baseline_split import (
    build_baseline_manifest_from_audit,
    image_ids_from_audit,
    verify_manifest_against_audit,
)
from core.miirag.splits import load_split_manifest


EXPECTED_SOURCE_DIGEST = "10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57"


def _clean_audit(count: int = 600) -> dict:
    pairs = [
        {
            "image": f"images/{index}.png",
            "mask": f"annotations/{index}.png",
            "mask_source": "annotations",
        }
        for index in range(1, count + 1)
    ]
    return {
        "summary": {
            "image_count": count,
            "paired_count": count,
            "missing_mask_count": 0,
            "orphan_mask_count": 0,
            "duplicate_image_stem_count": 0,
            "dimension_mismatch_count": 0,
            "unreadable_file_count": 0,
            "ready_for_split": True,
        },
        "pairs": pairs,
    }


class BaselineSplitFromAuditTests(unittest.TestCase):
    def test_real_edmcrack600_inventory_produces_expected_420_90_90_split(self):
        manifest = build_baseline_manifest_from_audit(
            _clean_audit(),
            created_at=datetime(2026, 8, 7, 10, 18, 51, tzinfo=timezone.utc),
        )
        self.assertEqual(manifest.source_count, 600)
        self.assertEqual(len(manifest.train), 420)
        self.assertEqual(len(manifest.validation), 90)
        self.assertEqual(len(manifest.test), 90)
        self.assertEqual(manifest.source_digest, EXPECTED_SOURCE_DIGEST)
        self.assertFalse(set(manifest.train) & set(manifest.validation))
        self.assertFalse(set(manifest.train) & set(manifest.test))
        self.assertFalse(set(manifest.validation) & set(manifest.test))

    def test_not_ready_audit_is_rejected(self):
        report = _clean_audit(10)
        report["summary"]["ready_for_split"] = False
        with self.assertRaisesRegex(ValueError, "ready_for_split"):
            image_ids_from_audit(report)

    def test_nonzero_issue_count_is_rejected_even_if_ready_flag_is_wrong(self):
        report = _clean_audit(10)
        report["summary"]["missing_mask_count"] = 1
        with self.assertRaisesRegex(ValueError, "missing_mask_count"):
            image_ids_from_audit(report)

    def test_manifest_detects_changed_audit_inventory(self):
        report = _clean_audit(10)
        manifest = build_baseline_manifest_from_audit(report)
        changed = copy.deepcopy(report)
        changed["pairs"][0]["image"] = "images/replaced.png"
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            verify_manifest_against_audit(manifest, changed)

    def test_committed_edmcrack600_manifest_matches_verified_inventory(self):
        path = Path("docs/miirag/datasets/edmcrack600_baseline_split_v1.json")
        manifest = load_split_manifest(path)
        verify_manifest_against_audit(manifest, _clean_audit())
        self.assertEqual(manifest.source_digest, EXPECTED_SOURCE_DIGEST)
        self.assertEqual((len(manifest.train), len(manifest.validation), len(manifest.test)), (420, 90, 90))


if __name__ == "__main__":
    unittest.main()

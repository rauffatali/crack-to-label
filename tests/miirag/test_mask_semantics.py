"""Tests for MIIRAG mask semantic profiling."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.miirag.mask_semantics import inspect_mask_semantics, write_mask_semantics_report


def _audit(mask_names: list[str]) -> dict:
    return {
        "summary": {
            "paired_count": len(mask_names),
            "ready_for_split": True,
        },
        "pairs": [
            {"image": f"images/{index}.png", "mask": name}
            for index, name in enumerate(mask_names, start=1)
        ],
    }


class MaskSemanticsTests(unittest.TestCase):
    def test_binary_grayscale_masks_are_profiled_without_assuming_foreground_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotations").mkdir()

            first = Image.new("L", (4, 4), 0)
            first.putpixel((0, 0), 255)
            first.save(root / "annotations" / "1.png")

            second = Image.new("L", (4, 4), 255)
            second.putpixel((0, 0), 0)
            second.save(root / "annotations" / "2.png")

            report = inspect_mask_semantics(
                root,
                _audit(["annotations/1.png", "annotations/2.png"]),
            )

            self.assertTrue(report["summary"]["ready_for_conversion"])
            self.assertEqual(report["mode_counts"], {"L": 2})
            self.assertEqual(report["unique_color_count_histogram"], {"2": 2})
            self.assertEqual(report["foreground_ratio"]["mean"], 0.0625)
            backgrounds = report["background_value_histogram"]
            self.assertEqual(backgrounds["0"], 1)
            self.assertEqual(backgrounds["255"], 1)

    def test_rgb_two_color_mask_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotations").mkdir()
            image = Image.new("RGB", (3, 3), (0, 0, 0))
            image.putpixel((1, 1), (255, 255, 255))
            image.save(root / "annotations" / "1.png")

            report = inspect_mask_semantics(root, _audit(["annotations/1.png"]))
            self.assertTrue(report["summary"]["ready_for_conversion"])
            self.assertEqual(report["mode_counts"], {"RGB": 1})
            self.assertEqual(report["profiles"][0]["unique_color_count"], 2)

    def test_high_color_mask_is_flagged_instead_of_thresholded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "annotations").mkdir()
            image = Image.new("L", (4, 4))
            image.putdata(list(range(16)))
            image.save(root / "annotations" / "1.png")

            report = inspect_mask_semantics(
                root,
                _audit(["annotations/1.png"]),
                max_colors=4,
            )
            self.assertFalse(report["summary"]["ready_for_conversion"])
            self.assertEqual(report["summary"]["high_color_mask_count"], 1)

    def test_clean_audit_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = _audit([])
            report["summary"]["ready_for_split"] = False
            with self.assertRaisesRegex(ValueError, "clean"):
                inspect_mask_semantics(Path(tmp), report)

    def test_report_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "mask_semantics.json"
            payload = {"schema_version": 1, "summary": {"ready_for_conversion": True}}
            written = write_mask_semantics_report(payload, output)
            self.assertEqual(written, output.resolve())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), payload)


if __name__ == "__main__":
    unittest.main()

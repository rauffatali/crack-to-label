"""Focused regression tests for the first LRDDB protocol alignment slice."""

from __future__ import annotations

import unittest
from core import labels as _labels

_LRDDB_LABEL_ALIAS_CONTRACT_AVAILABLE = hasattr(_labels, "LEGACY_LABEL_ALIASES")

if _LRDDB_LABEL_ALIAS_CONTRACT_AVAILABLE:
    import json
    import tempfile
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from core.io.export import export_annotations_to_metadata_json
    from core.io.utils import polygons_to_multiclass_mask

    CORE_TARGET_LABELS = _labels.CORE_TARGET_LABELS
    LEGACY_LABEL_ALIASES = _labels.LEGACY_LABEL_ALIASES


@unittest.skipUnless(
    _LRDDB_LABEL_ALIAS_CONTRACT_AVAILABLE,
    "LRDDB label-alias contract is not available in this build.",
)
class LrdDbProtocolAlignmentTests(unittest.TestCase):
    def test_protocol_targets_and_conditional_classes_remain_representable(self):
        required = {
            "crack.fatigue",
            "crack.block",
            "crack.longitudinal",
            "crack.transverse",
            "crack.edge",
            "crack.reflective",
            "crack.diagonal",
            "pothole",
            "repair.patch",
            "repair.seal",
            "deformation.rutting",
            "deformation.shoving",
            "surface.raveling",
            "surface.bleeding",
            "joint.seal_damage",
            "joint.spalling",
            "surface.scaling",
        }
        self.assertTrue(required.issubset(set(CORE_TARGET_LABELS)))
        self.assertEqual(LEGACY_LABEL_ALIASES["repair.sealed"], "repair.seal")
        self.assertNotIn("repair.sealed", CORE_TARGET_LABELS)

        polygons = [
            [(1, 1), (4, 1), (4, 4)],
            [(6, 1), (9, 1), (9, 4)],
            [(1, 6), (4, 6), (4, 9)],
        ]
        mask = polygons_to_multiclass_mask(
            polygons,
            ["crack.diagonal", "deformation.rutting", "joint.spalling"],
            list(CORE_TARGET_LABELS),
            12,
            12,
        )
        self.assertGreater(int(np.count_nonzero(mask)), 0)

    def test_patch_and_seal_keep_primary_labels_and_supported_metadata(self):
        with tempfile.TemporaryDirectory(prefix="lrd-db-protocol-") as raw_root:
            root = Path(raw_root)
            image = root / "image.png"
            Image.new("RGB", (16, 16), (90, 90, 90)).save(image)
            output = root / "METADATA.json"
            annotations = {
                str(image): {
                    "boxes": [[1, 1, 5, 5], [7, 7, 12, 12]],
                    "labels": ["repair.patch", "repair.seal"],
                    "box_crack_type": ["unknown", "crack.longitudinal"],
                    "polygons": [],
                    "polygon_labels": [],
                }
            }

            self.assertTrue(
                export_annotations_to_metadata_json(
                    str(root),
                    {"": ["image.png"]},
                    {"": {str(image): annotations[str(image)]}},
                    str(output),
                    source_dataset_id="lrddb-fixture",
                )
            )
            records = json.loads(output.read_text(encoding="utf-8"))["annotations"]
            self.assertEqual([r["canonical_label"] for r in records], ["repair.patch", "repair.seal"])
            self.assertEqual(records[1]["crack_type"], "crack.longitudinal")
            # Missing repair_condition is represented by the app's explicit
            # unknown sentinel, not by an inferred condition.
            self.assertEqual(records[0]["repair_condition"], "unknown")
            self.assertEqual(records[1]["repair_condition"], "unknown")

    def test_semantic_controls_do_not_become_background_or_supported_targets(self):
        empty = polygons_to_multiclass_mask([], [], list(CORE_TARGET_LABELS), 8, 8)
        self.assertTrue(np.array_equal(empty, np.zeros((8, 8), dtype=empty.dtype)))
        for control in ("ignore", "background", "negative_image", "unknown"):
            with self.subTest(control=control):
                with self.assertRaisesRegex(ValueError, "Unsupported polygon label"):
                    polygons_to_multiclass_mask(
                        [[(1, 1), (3, 1), (3, 3)]],
                        [control],
                        list(CORE_TARGET_LABELS),
                        8,
                        8,
                    )


if __name__ == "__main__":
    unittest.main()

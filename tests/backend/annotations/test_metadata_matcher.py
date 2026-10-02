from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest

from core.io.annotation_metadata import metadata_annotation_id
from core.io.export import export_annotations_to_metadata_json
from core.state.app import ImageAnnotation
from gui.web.backend.api.annotations import _apply_review_metadata_overlay, _dedupe_annotation_entry
from gui.web.backend.services.annotation_persistence.metadata_matcher import match_review_metadata
from PIL import Image


EXPORT_LABELS = ["longitudinal_crack", "transverse_crack", "pothole"]


def _record(kind, geometry, label="crack", instance_id=0, **extra):
    payload = {
        "annotation_format": kind,
        "canonical_label": label,
        "instance_id": instance_id,
        "geometry": {"bbox_xyxy": geometry} if kind == "bbox" else {"polygon": geometry},
        "severity": extra.pop("severity", "high"),
    }
    payload.update(extra)
    return payload


def _match(kind, geometries, records, labels=None, ids=None):
    return match_review_metadata(
        kind=kind,
        geometries=geometries,
        labels=labels or ["crack"] * len(geometries),
        instance_ids=ids or [0] * len(geometries),
        records=records,
        source_dataset_id="dataset",
        image_id="images/a.jpg",
    )


class MetadataMatcherTests(unittest.TestCase):
    def test_unchanged_box(self):
        self.assertEqual(_match("bbox", [[1, 2, 9, 8]], [_record("bbox", [1, 2, 9, 8])]).matches, {0: 0})

    def test_reversed_box_geometry(self):
        self.assertEqual(_match("bbox", [[9, 8, 1, 2]], [_record("bbox", [1, 2, 9, 8])]).matches, {0: 0})

    def test_reversed_metadata_order(self):
        records = [_record("bbox", [20, 20, 30, 30], severity="low"), _record("bbox", [0, 0, 10, 10])]
        self.assertEqual(_match("bbox", [[0, 0, 10, 10], [20, 20, 30, 30]], records).matches, {0: 1, 1: 0})

    def test_deleted_annotation_does_not_shift_metadata(self):
        records = [_record("bbox", [0, 0, 10, 10]), _record("bbox", [20, 20, 30, 30])]
        result = _match("bbox", [[20, 20, 30, 30]], records)
        self.assertEqual(result.matches, {0: 1})
        self.assertEqual(result.unmatched_records, (0,))

    def test_box_reorder_with_unique_instance_ids(self):
        records = [_record("bbox", [0, 0, 10, 10], instance_id=1), _record("bbox", [20, 20, 30, 30], instance_id=2)]
        self.assertEqual(_match("bbox", [[20, 20, 30, 30], [0, 0, 10, 10]], records, ids=[2, 1]).matches, {0: 1, 1: 0})

    def test_shared_ids_are_independent_by_geometry_type(self):
        box = _match("bbox", [[0, 0, 5, 5]], [_record("bbox", [0, 0, 5, 5], instance_id=1)], ids=[1])
        poly = _match("polygon", [[[0, 0], [5, 0], [0, 5]]], [_record("instance_mask", [[0, 0], [5, 0], [0, 5]], instance_id=1)], ids=[1])
        self.assertEqual((box.matches, poly.matches), ({0: 0}, {0: 0}))

    def test_duplicate_instance_ids_are_not_used_alone(self):
        records = [_record("bbox", [50, 50, 60, 60], instance_id=3), _record("bbox", [0, 0, 10, 10], instance_id=3)]
        result = _match("bbox", [[0, 0, 10, 10]], records, ids=[3])
        self.assertEqual(result.matches, {0: 1})

    def test_exact_annotation_id_precedes_stale_geometry(self):
        geometry = {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0]}
        ann_id = metadata_annotation_id("dataset", "images/a.jpg", "bbox", 0, "crack", 0, geometry)
        record = _record("bbox", [100, 100, 110, 110], annotation_id=ann_id)
        self.assertEqual(_match("bbox", [[0, 0, 10, 10]], [record]).matches, {0: 0})

    def test_missing_annotation_id_falls_back(self):
        self.assertEqual(_match("bbox", [[0, 0, 10, 10]], [_record("bbox", [0, 0, 10, 10])]).matches, {0: 0})

    def test_box_minor_quantization(self):
        self.assertEqual(_match("bbox", [[0, 0, 10, 10]], [_record("bbox", [0.0004, 0, 10.0004, 10])]).matches, {0: 0})

    def test_polygon_rotated_start(self):
        poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertEqual(_match("polygon", [poly], [_record("polygon", poly[2:] + poly[:2])]).matches, {0: 0})

    def test_polygon_reversed_winding(self):
        poly = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertEqual(_match("polygon", [poly], [_record("polygon", list(reversed(poly)))]).matches, {0: 0})

    def test_polygon_optional_closing_point(self):
        poly = [[0, 0], [10, 0], [0, 10]]
        self.assertEqual(_match("polygon", [poly], [_record("polygon", poly + [[0, 0]])]).matches, {0: 0})

    def test_polygon_minor_quantization(self):
        poly = [[0, 0], [10, 0], [0, 10]]
        shifted = [[0.0004, 0], [10.0004, 0], [0.0004, 10]]
        self.assertEqual(_match("polygon", [poly], [_record("polygon", shifted)]).matches, {0: 0})

    def test_materially_different_polygon_same_bbox_rejected(self):
        triangle = [[0, 0], [10, 0], [0, 10]]
        other = [[0, 0], [10, 10], [0, 10]]
        self.assertEqual(_match("polygon", [triangle], [_record("polygon", other)]).matches, {})

    def test_duplicate_geometry_candidates_are_ambiguous(self):
        records = [_record("bbox", [0, 0, 10, 10]), _record("bbox", [0, 0, 10, 10])]
        result = _match("bbox", [[0, 0, 10, 10]], records)
        self.assertEqual(result.matches, {})
        self.assertEqual(result.ambiguous_targets, (0,))

    def test_stale_record_is_unmatched(self):
        result = _match("bbox", [[0, 0, 10, 10]], [_record("bbox", [50, 50, 60, 60])])
        self.assertEqual(result.matches, {})
        self.assertEqual(result.unmatched_targets, (0,))

    def test_one_to_one_consumption(self):
        result = _match("bbox", [[0, 0, 10, 10], [0.2, 0, 10.2, 10]], [_record("bbox", [0.1, 0, 10.1, 10])])
        self.assertLessEqual(len(result.matches), 1)

    def test_no_safe_match_keeps_unmatched(self):
        result = _match("bbox", [[0, 0, 10, 10]], [_record("bbox", [0, 0, 10, 10], label="other")])
        self.assertEqual(result.matches, {})

    def test_tolerant_unique_geometry(self):
        self.assertEqual(_match("bbox", [[0, 0, 10, 10]], [_record("bbox", [0.6, 0, 10.6, 10])]).matches, {0: 0})

    def test_tolerant_near_tie_rejected(self):
        records = [_record("bbox", [0.5, 0, 10.5, 10]), _record("bbox", [0.6, 0, 10.6, 10])]
        self.assertEqual(_match("bbox", [[0, 0, 10, 10]], records).matches, {})

    def test_guarded_legacy_position_passes_unique_labels(self):
        records = [_record("bbox", [100, 100, 110, 110], label="a"), _record("bbox", [200, 200, 210, 210], label="b")]
        for record in records:
            record.pop("geometry")
        result = _match("bbox", [[0, 0, 10, 10], [20, 20, 30, 30]], records, labels=["a", "b"])
        self.assertEqual(result.matches, {0: 0, 1: 1})

    def test_guarded_legacy_position_rejects_duplicate_labels(self):
        records = [_record("bbox", [100, 100, 110, 110]), _record("bbox", [200, 200, 210, 210])]
        for record in records:
            record.pop("geometry")
        result = _match("bbox", [[0, 0, 10, 10], [20, 20, 30, 30]], records)
        self.assertEqual(result.matches, {})


class MetadataExportMatcherIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-metadata-matcher-")
        self.root = Path(self.temp.name)
        self.image = self.root / "images" / "fixture.png"
        self.image.parent.mkdir(parents=True)
        Image.new("RGB", (37, 29), (80, 90, 100)).save(self.image)

    def tearDown(self):
        self.temp.cleanup()

    def test_metadata_reordered_annotations_match_by_stable_identity(self):
        data = {
            "boxes": [[2, 3, 9, 10], [15, 4, 23, 16]],
            "labels": [EXPORT_LABELS[0], EXPORT_LABELS[1]],
            "box_instance_ids": [4, 8],
            "box_severity": ["high", "low"],
            "box_review_status": ["reviewed", "not_reviewed"],
            "box_needs_review": [True, False],
        }
        output = self.root / "output" / "METADATA.json"
        self.assertTrue(
            export_annotations_to_metadata_json(
                str(self.root),
                {"": ["images/fixture.png"]},
                {"": {str(self.image): data}},
                str(output),
                source_dataset_id="fixture",
            )
        )
        payload = json.loads(output.read_text())
        records = payload["annotations"]
        reordered = [data["boxes"][1], data["boxes"][0]]
        labels = [EXPORT_LABELS[1], EXPORT_LABELS[0]]
        result = match_review_metadata(
            kind="bbox",
            geometries=reordered,
            labels=labels,
            instance_ids=[8, 4],
            records=records,
            source_dataset_id="fixture",
            image_id="images/fixture.png",
        )
        self.assertEqual(result.matches, {0: 1, 1: 0})

    def test_metadata_deleted_annotation_does_not_shift_remaining_record(self):
        records = [
            {
                "annotation_id": "a",
                "canonical_label": EXPORT_LABELS[0],
                "instance_id": 1,
                "geometry": {"bbox_xyxy": [1, 1, 4, 4]},
            },
            {
                "annotation_id": "b",
                "canonical_label": EXPORT_LABELS[0],
                "instance_id": 2,
                "geometry": {"bbox_xyxy": [10, 10, 14, 14]},
            },
        ]
        result = match_review_metadata(
            kind="bbox",
            geometries=[[10, 10, 14, 14]],
            labels=[EXPORT_LABELS[0]],
            instance_ids=[2],
            records=records,
            source_dataset_id="fixture",
            image_id="images/fixture.png",
        )
        self.assertEqual(result.matches, {0: 1})
        self.assertEqual(result.unmatched_records, (0,))

    def test_metadata_duplicate_geometry_is_conservative(self):
        records = [
            {
                "canonical_label": EXPORT_LABELS[0],
                "geometry": {"bbox_xyxy": [1, 1, 4, 4]},
            },
            {
                "canonical_label": EXPORT_LABELS[0],
                "geometry": {"bbox_xyxy": [1, 1, 4, 4]},
            },
        ]
        result = match_review_metadata(
            kind="bbox",
            geometries=[[1, 1, 4, 4]],
            labels=[EXPORT_LABELS[0]],
            instance_ids=[0],
            records=records,
            source_dataset_id="fixture",
            image_id="images/fixture.png",
        )
        self.assertEqual(result.matches, {})
        self.assertEqual(result.ambiguous_targets, (0,))


class MetadataOverlayIntegrationTests(unittest.TestCase):
    def _write_metadata(self, root: Path, records):
        output = root / "output"
        output.mkdir()
        (output / "METADATA.json").write_text(json.dumps({"annotations": records}), encoding="utf-8")

    def test_overlay_applies_only_review_fields_after_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = _record("bbox", [0, 0, 10, 10], severity="high")
            record.update({"image_id": "images/a.jpg", "canonical_label": "different", "instance_id": 999})
            # Compatible label is required; use the saved canonical label while proving overlay cannot mutate it.
            record["canonical_label"] = "crack"
            self._write_metadata(root, [record])
            ann = ImageAnnotation(
                boxes=[[0, 0, 10, 10], [0, 0, 10, 10]],
                labels=["crack", "crack"],
                box_instance_ids=[7, 7],
                box_needs_review=[True, False],
                box_review_status=["reviewed", "not_reviewed"],
                box_candidate_classes=[["fissure"], []],
            )
            ann = _dedupe_annotation_entry(ann)
            _apply_review_metadata_overlay(ann, str(root), "images/a.jpg")
            self.assertEqual(len(ann.boxes), 1)
            self.assertEqual(ann.box_severity, ["high"])
            self.assertEqual(ann.labels, ["crack"])
            self.assertEqual(ann.box_instance_ids, [7])
            self.assertEqual(ann.box_needs_review, [True])
            self.assertEqual(ann.box_review_status, ["reviewed"])
            self.assertEqual(ann.box_candidate_classes, [["fissure"]])

    def test_unmatched_overlay_warns_once_per_image_type_and_keeps_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = _record("bbox", [100, 100, 110, 110], label="other")
            record["image_id"] = "images/a.jpg"
            self._write_metadata(root, [record])
            ann = ImageAnnotation(boxes=[[0, 0, 10, 10]], labels=["crack"])
            with self.assertLogs("gui.web.backend.api.annotations", level=logging.WARNING) as captured:
                _apply_review_metadata_overlay(ann, str(root), "images/a.jpg")
            messages = [line for line in captured.output if "Review metadata overlay incomplete" in line]
            self.assertEqual(len(messages), 1)
            self.assertEqual(ann.box_severity, ["unknown"])


if __name__ == "__main__":
    unittest.main()

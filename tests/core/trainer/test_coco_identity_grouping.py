from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.trainer.app_output_identity import compute_raw_app_output_identity
from core.trainer.readiness import APPROVED_FOR_TRAINING, AppOutputLifecycle


class CocoIdentityGroupingTests(unittest.TestCase):
    rel_path = "images/sample.png"
    class_labels = ["crack"]
    ring_a = [1, 1, 5, 1, 5, 5, 1, 5]
    ring_b = [8, 1, 12, 1, 12, 5, 8, 5]
    ring_c = [4, 8, 8, 8, 8, 12, 4, 12]

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / self.rel_path
        image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(image)
        self.coco_path = self.root / "output/instance/coco/annotations.json"
        self.coco_path.parent.mkdir(parents=True)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _document(self, groupings, *, reverse_records: bool = False) -> dict:
        annotations = []
        for index, rings in enumerate(groupings, start=1):
            annotations.append(
                {
                    "id": index,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [2, 2, 11, 11],
                    "segmentation": rings,
                    "area": 121,
                    "iscrowd": 0,
                }
            )
        if reverse_records:
            annotations.reverse()
        return {
            "images": [{"id": 1, "file_name": self.rel_path}],
            "annotations": annotations,
            "categories": [{"id": 1, "name": "crack"}],
        }

    def _document_without_boxes(self, groupings, *, reverse_records: bool = False) -> dict:
        document = self._document(groupings, reverse_records=reverse_records)
        for annotation in document["annotations"]:
            annotation.pop("bbox", None)
        return document

    def _write(self, document: dict, *, compact: bool = False) -> None:
        self.coco_path.write_text(
            json.dumps(
                document,
                ensure_ascii=False,
                sort_keys=compact,
                separators=(",", ":") if compact else None,
                indent=None if compact else 2,
            ),
            encoding="utf-8",
        )

    def _identity(self):
        return compute_raw_app_output_identity(
            self.root, self.rel_path, self.class_labels
        )

    @staticmethod
    def _reversed_rotated(ring: list[int]) -> list[int]:
        points = list(zip(ring[::2], ring[1::2]))
        points.reverse()
        points = points[1:] + points[:1]
        return [coordinate for point in points for coordinate in point]

    def test_one_object_with_two_rings_differs_from_two_objects(self) -> None:
        self._write(self._document([[self.ring_a, self.ring_b]]))
        one_object = self._identity()
        self._write(self._document([[self.ring_a], [self.ring_b]]))
        two_objects = self._identity()

        self.assertEqual(one_object.annotation_count, two_objects.annotation_count)
        self.assertNotEqual(one_object.annotation_digest, two_objects.annotation_digest)
        self.assertNotEqual(one_object.raw_identity_digest, two_objects.raw_identity_digest)

    def test_ring_to_object_association_is_part_of_identity(self) -> None:
        self._write(self._document([[self.ring_a, self.ring_b], [self.ring_c]]))
        first_association = self._identity()
        self._write(self._document([[self.ring_a], [self.ring_b, self.ring_c]]))
        second_association = self._identity()

        self.assertEqual(first_association.annotation_count, second_association.annotation_count)
        self.assertNotEqual(first_association.annotation_digest, second_association.annotation_digest)

    def test_json_and_ring_representation_rewrite_preserves_identity(self) -> None:
        self._write(self._document([[self.ring_a, self.ring_b], [self.ring_c]]))
        original = self._identity()
        rewritten = self._document(
            [
                [self._reversed_rotated(self.ring_b), self._reversed_rotated(self.ring_a)],
                [self._reversed_rotated(self.ring_c)],
            ],
            reverse_records=True,
        )
        self._write(rewritten, compact=True)

        rewritten_identity = self._identity()
        self.assertEqual(rewritten_identity, original)
        self.assertEqual(rewritten_identity.annotation_count, original.annotation_count)

    def _polygon_metadata_records(self, instance_ids: list[int]) -> list[dict]:
        polygons = [self.ring_a, self.ring_b]
        records = []
        for ring, instance_id in zip(polygons, instance_ids):
            points = [[ring[index], ring[index + 1]] for index in range(0, len(ring), 2)]
            records.append(
                {
                    "image_id": self.rel_path,
                    "annotation_format": "polygon",
                    "canonical_label": "crack",
                    "instance_id": instance_id,
                    "geometry": {"polygon": points},
                    "needs_review": False,
                    "review_status": "reviewed",
                }
            )
        return records

    def _bbox_metadata_records(self, instance_ids: list[int]) -> list[dict]:
        records = []
        for ring, instance_id in zip([self.ring_a, self.ring_b], instance_ids):
            points = list(zip(ring[::2], ring[1::2]))
            box = [
                min(point[0] for point in points),
                min(point[1] for point in points),
                max(point[0] for point in points),
                max(point[1] for point in points),
            ]
            records.append(
                {
                    "image_id": self.rel_path,
                    "annotation_format": "bbox",
                    "canonical_label": "crack",
                    "instance_id": instance_id,
                    "geometry": {"bbox_xyxy": box},
                    "needs_review": False,
                    "review_status": "reviewed",
                }
            )
        return records

    def _write_metadata(self, records: list[dict]) -> None:
        (self.root / "output/METADATA.json").write_text(
            json.dumps({"annotations": records}), encoding="utf-8"
        )

    def _write_polygon_metadata(self, instance_ids: list[int]) -> None:
        self._write_metadata(self._polygon_metadata_records(instance_ids))

    def test_bbox_only_sidecar_preserves_grouping_and_invalidates_approval(self) -> None:
        self._write_metadata(self._bbox_metadata_records([17, 18]))
        self._write(self._document_without_boxes([[self.ring_a, self.ring_b]]))
        one_object = self._identity()

        service = AppOutputLifecycle(self.root, self.class_labels)
        service.adopt(self.rel_path, expected_raw_identity=one_object.raw_identity_digest)
        approved = service.approve(
            self.rel_path,
            expected_raw_identity=one_object.raw_identity_digest,
            state=APPROVED_FOR_TRAINING,
        )
        self.assertTrue(approved.eligible)

        self._write(
            self._document_without_boxes(
                [[self._reversed_rotated(self.ring_b), self._reversed_rotated(self.ring_a)]]
            ),
            compact=True,
        )
        equivalent = self._identity()
        self.assertEqual(equivalent.annotation_count, one_object.annotation_count)
        self.assertEqual(equivalent.annotation_digest, one_object.annotation_digest)
        self.assertTrue(service.status(self.rel_path).eligible)

        self._write(self._document_without_boxes([[self.ring_a], [self.ring_b]]))
        two_objects = self._identity()
        stale = service.status(self.rel_path)

        self.assertEqual(two_objects.annotation_count, one_object.annotation_count)
        self.assertNotEqual(two_objects.annotation_digest, one_object.annotation_digest)
        self.assertNotEqual(two_objects.raw_identity_digest, one_object.raw_identity_digest)
        self.assertEqual(stale.state, "stale")
        self.assertFalse(stale.eligible)

    def test_both_sidecars_make_polygon_identity_authoritative(self) -> None:
        bbox_record = {
            "image_id": self.rel_path,
            "annotation_format": "bbox",
            "canonical_label": "crack",
            "instance_id": 7,
            "geometry": {"bbox_xyxy": [1, 1, 12, 5]},
            "needs_review": False,
            "review_status": "reviewed",
        }
        records = [bbox_record] + self._polygon_metadata_records([7, 7])
        self._write_metadata(records)
        self._write(self._document_without_boxes([[self.ring_a, self.ring_b]]))
        one_object = self._identity()

        self._write(
            self._document_without_boxes(
                [[self._reversed_rotated(self.ring_b), self._reversed_rotated(self.ring_a)]]
            ),
            compact=True,
        )
        equivalent = self._identity()
        self.assertEqual(equivalent.annotation_count, one_object.annotation_count)
        self.assertEqual(equivalent.annotation_digest, one_object.annotation_digest)

        self._write(self._document_without_boxes([[self.ring_a], [self.ring_b]]))
        sidecar_authoritative = self._identity()
        self.assertEqual(sidecar_authoritative.annotation_count, one_object.annotation_count)
        self.assertEqual(sidecar_authoritative.annotation_digest, one_object.annotation_digest)
        self.assertEqual(sidecar_authoritative.raw_identity_digest, one_object.raw_identity_digest)

    def test_sidecar_instance_ids_preserve_grouping_without_double_counting(self) -> None:
        self._write(self._document([[self.ring_a, self.ring_b]]))
        self._write_polygon_metadata([7, 7])
        one_object = self._identity()
        self._write(
            self._document(
                [[self._reversed_rotated(self.ring_b), self._reversed_rotated(self.ring_a)]]
            ),
            compact=True,
        )
        rewritten_one_object = self._identity()
        self.assertEqual(rewritten_one_object.annotation_count, one_object.annotation_count)
        self.assertEqual(rewritten_one_object.annotation_digest, one_object.annotation_digest)

        self._write(self._document([[self.ring_a], [self.ring_b]]))
        self._write_polygon_metadata([7, 8])
        two_objects = self._identity()
        self.assertNotEqual(one_object.annotation_digest, two_objects.annotation_digest)
        self.assertNotEqual(one_object.raw_identity_digest, two_objects.raw_identity_digest)

    def test_sidecar_ids_survive_equivalent_coco_rewrite(self) -> None:
        self._write(self._document([[self.ring_a, self.ring_b]]))
        self._write_polygon_metadata([7, 7])
        original = self._identity()

        self._write(
            self._document(
                [[self._reversed_rotated(self.ring_b), self._reversed_rotated(self.ring_a)]]
            ),
            compact=True,
        )
        rewritten = self._identity()

        self.assertEqual(rewritten.annotation_count, original.annotation_count)
        self.assertEqual(rewritten.annotation_digest, original.annotation_digest)
        self.assertEqual(rewritten.raw_identity_digest, original.raw_identity_digest)


if __name__ == "__main__":
    unittest.main()

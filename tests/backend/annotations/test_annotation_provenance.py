import json
import os
import tempfile
import unittest

from core.state.annotation_provenance import AnnotationProvenance, provenance_from_value, safe_model_id
from core.state.app import ImageAnnotation
from core.io.export import export_annotations_to_metadata_json
from gui.web.backend.schemas import AnnotationData, AnnotationProvenanceData
from gui.web.backend.api.annotations import (
    _annotation_from_payload,
    _annotation_to_response,
    _apply_review_metadata_overlay,
)


class AnnotationProvenanceTests(unittest.TestCase):
    def test_legacy_alignment_and_round_trip(self):
        ann = ImageAnnotation(boxes=[[0, 0, 5, 5]], box_provenance=[AnnotationProvenance(origin="ai", ai_assisted=True, initial_score=.9)])
        ann.ensure_label_lengths()
        self.assertEqual(ann.box_provenance[0].origin, "ai")
        body = AnnotationData(boxes=ann.boxes, box_provenance=[ann.box_provenance[0].to_dict()])
        restored = _annotation_from_payload(body)
        response = _annotation_to_response(restored)
        self.assertEqual(response.box_provenance[0].origin, "ai")
        self.assertEqual(response.box_provenance[0].initial_score, .9)

    def test_validation_and_safe_identifier(self):
        with self.assertRaises(ValueError):
            AnnotationProvenanceData(origin="nope")
        with self.assertRaises(ValueError):
            AnnotationProvenanceData(initial_score=float("nan"))
        ident, revision = safe_model_id({"provider": "huggingface", "model": "C:/weights/custom.pt", "repository_revision": "r1"})
        self.assertEqual(ident, "huggingface:custom.pt")
        self.assertEqual(revision, "r1")

    def test_metadata_nested_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            output = os.path.join(root, "METADATA.json")
            data = {os.path.join(root, "a.jpg"): {"boxes": [[1, 2, 5, 6]], "labels": ["crack"], "box_instance_ids": [1], "box_provenance": [AnnotationProvenance(origin="ai", ai_assisted=True, model_id="model:yolo", initial_score=.8)]}}
            self.assertTrue(export_annotations_to_metadata_json(root, {"": ["a.jpg"]}, {"": data}, output))
            with open(output, encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["annotations"][0]["provenance"]["model_id"], "model:yolo")

    def test_metadata_overlay_restores_provenance_after_restart(self):
        with tempfile.TemporaryDirectory() as root:
            image_id = "images/val/a.jpg"
            output = os.path.join(root, "val", "output", "METADATA.json")
            os.makedirs(os.path.dirname(output), exist_ok=True)
            with open(output, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "annotations": [
                            {
                                "image_id": image_id,
                                "annotation_format": "bbox",
                                "canonical_label": "crack",
                                "instance_id": 7,
                                "geometry": {"bbox_xyxy": [1, 2, 5, 6]},
                                "provenance": {
                                    "origin": "manual",
                                    "human_modified": True,
                                    "human_confirmed": True,
                                },
                            }
                        ]
                    },
                    handle,
                )
            ann = ImageAnnotation(
                boxes=[[1, 2, 5, 6]],
                labels=["crack"],
                box_instance_ids=[7],
            )
            _apply_review_metadata_overlay(
                ann=ann,
                dataset_path=root,
                rel_path=image_id,
            )
            self.assertEqual(ann.box_provenance[0].origin, "manual")
            self.assertTrue(ann.box_provenance[0].human_modified)
            self.assertTrue(ann.box_provenance[0].human_confirmed)


if __name__ == "__main__":
    unittest.main()

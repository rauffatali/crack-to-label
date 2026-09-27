"""Step 2 regression tests for task-extensible YOLO planning."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.trainer.capabilities import build_trainer_capability_response
from core.trainer.planning import (
    COMPATIBLE,
    COMPATIBLE_WITH_WARNING,
    DERIVED_FROM_INSTANCE_MASK,
    DERIVED_FROM_POLYGON,
    INCOMPATIBLE,
    analyze_compatibility,
    evaluate_candidate,
)
from core.trainer.readiness import ReadinessItem, SOURCE_DATASET, stable_image_id
from models.train.ultralytics import (
    SEGMENTATION_ADAPTER_ID,
    SEGMENTATION_FAMILY_ID,
    UltralyticsYoloSegmentationAdapter,
)


class SegmentationAdapterTests(unittest.TestCase):
    def test_segmentation_family_and_adapter_are_registered(self):
        response = build_trainer_capability_response()
        family = next(
            item
            for item in response.model_families
            if item.family_id == SEGMENTATION_FAMILY_ID
        )
        self.assertEqual(family.training_adapter_id, SEGMENTATION_ADAPTER_ID)
        self.assertEqual(family.supported_training_tasks, ("instance_segmentation",))
        self.assertEqual(
            family.required_annotation_representations,
            ("instance_polygons", "semantic_masks"),
        )
        self.assertTrue(family.local_training_supported)
        self.assertIn(SEGMENTATION_ADAPTER_ID, response.registered_training_adapters)

    def test_segmentation_adapter_uses_shared_bounded_parameters(self):
        adapter = UltralyticsYoloSegmentationAdapter()
        values = adapter.validate_parameters(
            {"model_size": "small", "epochs": 3, "device": "cpu"}
        )
        self.assertEqual(values["base_model_family"], "YOLO11")
        self.assertEqual(values["model_size"], "small")
        self.assertEqual(values["epochs"], 3)
        self.assertEqual(
            adapter.build_draft_specification(
                annotation_source="source_dataset",
                selected_candidate_ids=["image_a"],
                parameters=values,
            )["task"],
            "instance_segmentation",
        )


class SegmentationCompatibilityTests(unittest.TestCase):
    @staticmethod
    def _item(*representations: str, count: int = 1) -> ReadinessItem:
        return ReadinessItem(
            image_id=0,
            stable_id="image_test",
            rel_path="images/a.png",
            source_domain=SOURCE_DATASET,
            state="selectable",
            eligible=True,
            selectable=True,
            approval_state=None,
            annotation_count=count,
            class_count=1,
            representations=tuple(representations),
            confirmed_empty=False,
            can_approve=False,
            can_confirm_empty=False,
            reason_codes=(),
            reasons=(),
        )

    def test_polygons_are_direct_segmentation_geometry_not_boxes(self):
        result = evaluate_candidate(
            Path("."),
            self._item("polygons"),
            "image_test",
            family_id=SEGMENTATION_FAMILY_ID,
            class_labels=["crack"],
        )
        self.assertEqual(result.status, COMPATIBLE)
        self.assertEqual(result.provenance, DERIVED_FROM_POLYGON)
        self.assertEqual(result.proposed_box_count, 0)
        self.assertEqual(result.derived_box_count, 0)
        self.assertEqual(result.explicit_polygon_count, 1)
        self.assertIn("preserved", result.reasons[0])

    def test_single_class_binary_mask_is_vectorized_not_boxed(self):
        result = evaluate_candidate(
            Path("."),
            self._item("masks"),
            "image_test",
            family_id=SEGMENTATION_FAMILY_ID,
            class_labels=["crack"],
        )
        self.assertEqual(result.status, COMPATIBLE_WITH_WARNING)
        self.assertEqual(result.provenance, DERIVED_FROM_INSTANCE_MASK)
        self.assertEqual(result.proposed_box_count, 0)
        self.assertEqual(result.mask_instance_count, 1)
        self.assertIn("not be reduced to a bounding box", result.reasons[0])

    def test_multiclass_binary_mask_is_rejected_as_ambiguous(self):
        result = evaluate_candidate(
            Path("."),
            self._item("masks"),
            "image_test",
            family_id=SEGMENTATION_FAMILY_ID,
            class_labels=["crack", "patch"],
        )
        self.assertEqual(result.status, INCOMPATIBLE)
        self.assertIn("AMBIGUOUS_SEMANTIC_MASK", result.reason_codes)

    def test_boxes_alone_are_rejected_for_segmentation(self):
        result = evaluate_candidate(
            Path("."),
            self._item("boxes"),
            "image_test",
            family_id=SEGMENTATION_FAMILY_ID,
            class_labels=["crack"],
        )
        self.assertEqual(result.status, INCOMPATIBLE)
        self.assertIn("SEGMENTATION_GEOMETRY_REQUIRED", result.reason_codes)

    def test_source_mask_inventory_reaches_segmentation_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            Image.new("RGB", (16, 16), "black").save(root / "images" / "a.png")
            mask = Image.new("L", (16, 16), 0)
            for x in range(3, 13):
                for y in range(7, 10):
                    mask.putpixel((x, y), 255)
            mask.save(root / "masks" / "a.png")
            rel_path = "images/a.png"
            stable_id = stable_image_id(rel_path)
            report = analyze_compatibility(
                dataset_root=root,
                images=[rel_path],
                class_labels=["crack"],
                family_id=SEGMENTATION_FAMILY_ID,
                annotation_source=SOURCE_DATASET,
                selected_candidate_ids=[stable_id],
            )
        self.assertEqual(report["adapter_id"], SEGMENTATION_ADAPTER_ID)
        self.assertEqual(report["compatible_candidates"], 1)
        self.assertEqual(report["incompatible_candidates"], 0)
        self.assertEqual(report["instance_counts"]["binary_masks"], 1)
        self.assertEqual(report["instance_counts"]["total_proposed_boxes"], 0)


if __name__ == "__main__":
    unittest.main()

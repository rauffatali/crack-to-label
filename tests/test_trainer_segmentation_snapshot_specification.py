"""Regression tests for immutable YOLO11 segmentation snapshot planning."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.segmentation_snapshot_specification import (
    SEGMENTATION_CONVERSION_POLICY_VERSION,
    plan_segmentation_snapshot_specification,
)
from core.trainer.snapshot_specification import SnapshotPlanningError
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID


class SegmentationSnapshotSpecificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-seg-spec-")
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        (self.root / "masks").mkdir()
        self.images: list[str] = []
        for index in range(5):
            rel = f"images/{index}.png"
            Image.new("RGB", (48, 32), (index * 20, 10, 10)).save(self.root / rel)
            mask = np.zeros((32, 48), dtype=np.uint8)
            mask[4 + index:12 + index, 5:28] = 255
            Image.fromarray(mask).save(self.root / "masks" / f"{index}.png")
            self.images.append(rel)
        self.weights = self.root / "weights"
        self.weights.mkdir()
        self.snapshots = self.root / "training" / "snapshots"
        self.labels = ["crack"]
        self.selected = [stable_image_id(rel) for rel in self.images]

    def tearDown(self):
        self.temp.cleanup()

    def draft(self):
        return validate_training_draft(
            dataset_root=self.root,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 2},
        )

    def plan(self, **overrides):
        draft = self.draft()
        values = dict(
            dataset_root=self.root,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 2},
            split_policy="generated_deterministic",
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=draft["draft_digest"],
            created_at="2026-08-19T00:00:00+00:00",
        )
        values.update(overrides)
        return plan_segmentation_snapshot_specification(**values)

    def test_plan_is_valid_and_records_segmentation_conversion_policy(self):
        plan = self.plan()
        self.assertEqual(plan["specification_state"], "valid")
        self.assertTrue(plan["ready_for_materialization"])
        spec = plan["specification"]
        self.assertEqual(spec["model_family_id"], SEGMENTATION_FAMILY_ID)
        self.assertEqual(spec["training_adapter_id"], SEGMENTATION_ADAPTER_ID)
        self.assertEqual(spec["conversion_policy"]["version"], SEGMENTATION_CONVERSION_POLICY_VERSION)
        self.assertEqual(
            spec["conversion_policy"]["binary_masks"],
            "vectorize_external_contours_deterministically",
        )
        self.assertEqual(spec["conversion_policy"]["boxes"], "excluded_insufficient_segmentation_geometry")
        self.assertEqual(spec["representation_summary"]["binary_mask_image_count"], 5)
        self.assertEqual(spec["representation_summary"]["segmentation_instance_count"], 5)
        self.assertEqual(spec["base_checkpoint_reference"]["task"], "instance_segmentation")
        self.assertTrue(spec["base_checkpoint_reference"]["from_scratch"])

    def test_same_inputs_produce_same_semantic_specification_digest(self):
        first = self.plan()
        second = self.plan()
        self.assertEqual(
            first["specification"]["integrity"]["specification_digest"],
            second["specification"]["integrity"]["specification_digest"],
        )
        self.assertEqual(
            first["specification"]["specification_id"],
            second["specification"]["specification_id"],
        )

    def test_changed_mask_marks_frozen_specification_stale(self):
        first = self.plan()
        frozen_digest = first["specification"]["integrity"]["specification_digest"]
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[1:20, 1:20] = 255
        Image.fromarray(mask).save(self.root / "masks" / "0.png")
        changed = self.plan(expected_specification_digest=frozen_digest)
        self.assertEqual(changed["specification_state"], "stale")
        self.assertFalse(changed["ready_for_materialization"])
        self.assertIn(
            "SPECIFICATION_INPUTS_CHANGED",
            {item["code"] for item in changed["blocking_reasons"]},
        )

    def test_too_few_non_test_segmentation_images_exposes_preflight(self):
        (self.root / "test" / "images").mkdir(parents=True)
        (self.root / "test" / "masks").mkdir(parents=True)
        protected = "test/images/heldout-only.png"
        Image.new("RGB", (48, 32), "white").save(self.root / protected)
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[5:15, 5:20] = 255
        Image.fromarray(mask).save(
            self.root / "test" / "masks" / "heldout-only.png"
        )
        images = [self.images[0], protected]
        selected = [stable_image_id(item) for item in images]
        draft = validate_training_draft(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={"pretrained": False, "epochs": 2},
        )

        with self.assertRaises(SnapshotPlanningError) as raised:
            plan_segmentation_snapshot_specification(
                dataset_root=self.root,
                images=images,
                class_labels=self.labels,
                family_id=SEGMENTATION_FAMILY_ID,
                adapter_id=SEGMENTATION_ADAPTER_ID,
                annotation_source="source_dataset",
                selected_candidate_ids=selected,
                parameters={"pretrained": False, "epochs": 2},
                split_policy="generated_deterministic",
                base_checkpoint_registry_id=None,
                weights_root=self.weights,
                snapshot_root=self.snapshots,
                expected_draft_digest=draft["draft_digest"],
            )

        summary = raised.exception.preflight
        self.assertEqual(summary["selected_images"], 2)
        self.assertEqual(summary["test_split_excluded"], 1)
        self.assertEqual(summary["duplicate_content_excluded"], 0)
        self.assertEqual(summary["usable_images"], 1)
        self.assertEqual(
            summary["exclusion_preview"][0]["reason_code"],
            "TEST_SPLIT_EXCLUDED",
        )

    def test_test_split_candidate_is_excluded(self):
        (self.root / "test" / "images").mkdir(parents=True)
        (self.root / "test" / "masks").mkdir(parents=True)
        rel = "test/images/heldout.png"
        Image.new("RGB", (48, 32), "white").save(self.root / rel)
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[5:15, 5:20] = 255
        Image.fromarray(mask).save(self.root / "test" / "masks" / "heldout.png")
        images = [*self.images, rel]
        selected = [stable_image_id(item) for item in images]
        draft = validate_training_draft(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={"pretrained": False},
        )
        plan = plan_segmentation_snapshot_specification(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={"pretrained": False},
            split_policy="generated_deterministic",
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=draft["draft_digest"],
        )
        excluded = dict(plan["specification"]["excluded_candidates"])
        self.assertEqual(excluded[stable_image_id(rel)], "TEST_SPLIT_EXCLUDED")
        self.assertNotIn(stable_image_id(rel), plan["specification"]["train_candidate_ids"])
        self.assertNotIn(stable_image_id(rel), plan["specification"]["validation_candidate_ids"])


if __name__ == "__main__":
    unittest.main()

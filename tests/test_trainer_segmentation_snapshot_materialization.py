"""Regression tests for task-aware segmentation snapshot materialization."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.segmentation_snapshot_specification import plan_segmentation_snapshot_specification
from core.trainer.snapshot_materialization import ACTIVE_STATES, READY, verify_snapshot_directory
from core.trainer.task_snapshot_materialization import TaskAwareSnapshotMaterializationService
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID


class SegmentationSnapshotMaterializationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-seg-materialize-")
        self.workspace = Path(self.temp.name)
        self.dataset = self.workspace / "dataset"
        self.dataset.mkdir()
        (self.dataset / "images").mkdir()
        (self.dataset / "masks").mkdir()
        self.images: list[str] = []
        for index in range(5):
            rel = f"images/{index}.png"
            Image.new("RGB", (64, 48), (20 * index, 30, 40)).save(self.dataset / rel)
            mask = np.zeros((48, 64), dtype=np.uint8)
            mask[5:16, 5 + index:28 + index] = 255
            if index == 0:
                mask[28:38, 40:55] = 255
            Image.fromarray(mask).save(self.dataset / "masks" / f"{index}.png")
            self.images.append(rel)
        self.labels = ["crack"]
        self.selected = [stable_image_id(rel) for rel in self.images]
        self.weights = self.workspace / "weights"
        self.weights.mkdir()
        self.snapshots = self.workspace / "managed" / "snapshots"
        draft = validate_training_draft(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 2},
        )
        self.request = {
            "family_id": SEGMENTATION_FAMILY_ID,
            "adapter_id": SEGMENTATION_ADAPTER_ID,
            "annotation_source": "source_dataset",
            "selected_candidate_ids": self.selected,
            "parameters": {"pretrained": False, "epochs": 2},
            "split_policy": "generated_deterministic",
            "base_checkpoint_registry_id": None,
            "draft_digest": draft["draft_digest"],
            "membership_page": 1,
            "membership_page_size": 100,
        }
        self.plan = self.make_plan()
        self.request["expected_specification_digest"] = self.plan["specification"]["integrity"]["specification_digest"]
        self.service = TaskAwareSnapshotMaterializationService(self.snapshots)

    def tearDown(self):
        self.service.close()
        if self.workspace.exists():
            for path in self.workspace.rglob("*"):
                try:
                    path.chmod(0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass
        self.temp.cleanup()

    def make_plan(self):
        return plan_segmentation_snapshot_specification(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters=self.request["parameters"],
            split_policy=self.request["split_policy"],
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=self.request["draft_digest"],
            expected_specification_digest=self.request.get("expected_specification_digest"),
            membership_page_size=100,
        )

    def context(self):
        return {
            "dataset_root": self.dataset,
            "images": self.images,
            "class_labels": self.labels,
        }

    def wait_terminal(self, snapshot_id: str, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = self.service.registry.get_internal(snapshot_id)
            if record and record["state"] not in ACTIVE_STATES:
                return record
            time.sleep(0.02)
        self.fail("segmentation snapshot worker did not reach a terminal state")

    def test_snapshot_contains_polygon_annotations_and_no_boxes(self):
        submitted = self.service.submit(
            finalized_specification=self.plan["specification"],
            planning_request=self.request,
            context_provider=self.context,
            revalidate=self.make_plan,
        )
        record = self.wait_terminal(submitted["snapshot_id"])
        self.assertEqual(record["state"], READY, record.get("failure_message"))
        final = self.snapshots / submitted["snapshot_id"]
        self.assertTrue(verify_snapshot_directory(final)["verified"])
        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["task"], "instance_segmentation")
        self.assertEqual(manifest["canonical_annotation_schema_version"], 2)
        annotations = sorted((final / "data").glob("*/annotations/*.json"))
        self.assertEqual(len(annotations), len(self.images))
        all_objects = []
        for path in annotations:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["task"], "instance_segmentation")
            for obj in payload["objects"]:
                self.assertIn("polygon_xy_pixels", obj)
                self.assertNotIn("bbox_xyxy_pixels", obj)
                self.assertGreaterEqual(len(obj["polygon_xy_pixels"]), 3)
                all_objects.append(obj)
        # Image 0 has two disconnected mask regions, so total objects exceed images.
        self.assertGreater(len(all_objects), len(self.images))

    def test_snapshot_source_manifest_retains_mask_provenance(self):
        submitted = self.service.submit(
            finalized_specification=self.plan["specification"],
            planning_request=self.request,
            context_provider=self.context,
            revalidate=self.make_plan,
        )
        record = self.wait_terminal(submitted["snapshot_id"])
        self.assertEqual(record["state"], READY, record.get("failure_message"))
        final = self.snapshots / submitted["snapshot_id"]
        provenance = json.loads((final / "provenance.json").read_text(encoding="utf-8"))
        self.assertTrue(provenance["candidates"])
        self.assertTrue(all(row["source_format"] == "IMAGE_MASK" for row in provenance["candidates"]))
        self.assertTrue(all(row["conversion_provenance"] == "DERIVED_FROM_INSTANCE_MASK" for row in provenance["candidates"]))


if __name__ == "__main__":
    unittest.main()

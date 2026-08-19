"""End-to-end standalone Trainer workflow tests for generic segmentation datasets.

These tests intentionally use a synthetic dataset rather than EdmCrack600 so
standalone Trainer validation cannot accidentally depend on one named profile.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

from core.trainer.frozen_split import source_digest
from core.trainer.frozen_split_install import install_profile_frozen_split
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.segmentation_snapshot_specification import plan_segmentation_snapshot_specification
from core.trainer.snapshot_materialization import ACTIVE_STATES, READY
from core.trainer.task_snapshot_materialization import TaskAwareSnapshotMaterializationService
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID
from models.train.ultralytics.ultralytics_segmentation_training import prepare_ultralytics_segmentation_dataset


class StandaloneSegmentationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-standalone-seg-")
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "masks").mkdir(parents=True)
        self.images: list[str] = []
        for index in range(8):
            rel = f"images/sample-{index}.png"
            Image.new("RGB", (64, 48), (20 + index * 10, 30, 40)).save(self.dataset / rel)
            mask = np.zeros((48, 64), dtype=np.uint8)
            mask[5 + index % 4:18 + index % 4, 8:35] = 255
            Image.fromarray(mask).save(self.dataset / "masks" / f"sample-{index}.png")
            self.images.append(rel)
        self.labels = ["target"]
        self.selected = [stable_image_id(rel) for rel in self.images]
        self.weights = self.root / "weights"
        self.weights.mkdir()
        self.snapshots = self.root / "training" / "snapshots"
        self.materializer = TaskAwareSnapshotMaterializationService(self.snapshots)

    def tearDown(self):
        self.materializer.close()
        self.temp.cleanup()

    def _draft(self):
        return validate_training_draft(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 1, "seed": 42, "validation_percent": 25},
        )

    def _plan(self):
        draft = self._draft()
        return plan_segmentation_snapshot_specification(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 1, "seed": 42, "validation_percent": 25},
            split_policy="generated_deterministic",
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=draft["draft_digest"],
        )

    def _materialize(self, plan):
        request = {
            "family_id": SEGMENTATION_FAMILY_ID,
            "adapter_id": SEGMENTATION_ADAPTER_ID,
            "annotation_source": "source_dataset",
            "selected_candidate_ids": self.selected,
            "parameters": {"pretrained": False, "epochs": 1, "seed": 42, "validation_percent": 25},
            "split_policy": "generated_deterministic",
            "base_checkpoint_registry_id": None,
            "draft_digest": plan["specification"]["draft_digest"],
            "expected_specification_digest": plan["specification"]["integrity"]["specification_digest"],
        }
        submitted = self.materializer.submit(
            finalized_specification=plan["specification"],
            planning_request=request,
            context_provider=lambda: {
                "dataset_root": self.dataset,
                "images": self.images,
                "class_labels": self.labels,
            },
            revalidate=self._plan,
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            record = self.materializer.registry.get_internal(submitted["snapshot_id"])
            if record and record["state"] not in ACTIVE_STATES:
                self.assertEqual(record["state"], READY, record.get("failure_message"))
                return record
            time.sleep(0.02)
        self.fail("standalone segmentation snapshot did not materialize")

    def test_generic_dataset_without_manifest_uses_normal_generated_workflow(self):
        plan = self._plan()
        self.assertEqual(plan["split_summary"]["policy"], "generated_deterministic")
        self.assertEqual(plan["split_summary"]["training_images"], 6)
        self.assertEqual(plan["split_summary"]["validation_images"], 2)
        self.assertNotIn("authoritative_manifest", plan["specification"]["split_policy"])

        record = self._materialize(plan)
        snapshot_dir = self.snapshots / record["snapshot_id"]
        export = prepare_ultralytics_segmentation_dataset(
            snapshot_dir=snapshot_dir,
            workspace_dir=self.root / "derived-generated",
            expected_snapshot_digest=record["content_digest"],
        )
        self.assertEqual(export["task"], "instance_segmentation")
        self.assertEqual(export["image_count"], 8)

    def test_generic_dataset_with_manifest_preserves_exact_roles_and_protects_test(self):
        source = self.root / "scientific-split.json"
        payload = {
            "source_count": len(self.images),
            "source_digest": source_digest(self.images),
            "train": self.images[:4],
            "validation": self.images[4:6],
            "test": self.images[6:],
        }
        source.write_text(json.dumps(payload), encoding="utf-8")
        installed = install_profile_frozen_split(
            dataset_root=self.dataset,
            source_manifest=source,
            image_ids=self.images,
        )
        plan = self._plan()

        self.assertEqual(plan["split_summary"]["policy"], "respect_frozen_manifest")
        self.assertEqual(plan["split_summary"]["training_images"], 4)
        self.assertEqual(plan["split_summary"]["validation_images"], 2)
        self.assertEqual(plan["split_summary"]["excluded_images"], 2)
        authority = plan["specification"]["split_policy"]["authoritative_manifest"]
        self.assertEqual(authority["manifest_digest"], installed.manifest_digest)
        self.assertEqual(authority["test_count"], 2)
        excluded = dict(plan["specification"]["excluded_candidates"])
        for rel in self.images[6:]:
            self.assertEqual(excluded[stable_image_id(rel)], "TEST_SPLIT_EXCLUDED")

        record = self._materialize(plan)
        snapshot_dir = self.snapshots / record["snapshot_id"]
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        provenance = json.loads((snapshot_dir / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["train_count"], 4)
        self.assertEqual(manifest["validation_count"], 2)
        self.assertEqual(manifest["candidate_count"], 6)
        self.assertEqual(len(provenance["candidates"]), 6)
        materialized_ids = {
            row["stable_candidate_id"] for row in provenance["candidates"]
        }
        for rel in self.images[6:]:
            self.assertNotIn(stable_image_id(rel), materialized_ids)


if __name__ == "__main__":
    unittest.main()

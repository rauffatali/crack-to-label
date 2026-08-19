"""Regression tests for dataset-neutral authoritative segmentation splits."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core.trainer.frozen_split import FROZEN_MANIFEST_SPLIT, source_digest
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.segmentation_snapshot_specification import (
    plan_segmentation_snapshot_specification,
)
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID


class SegmentationAuthoritativeSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-seg-frozen-")
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        (self.root / "masks").mkdir()
        self.images: list[str] = []
        for index in range(6):
            rel = f"images/{index}.png"
            Image.new("RGB", (48, 32), (index * 20, 10, 10)).save(self.root / rel)
            mask = np.zeros((32, 48), dtype=np.uint8)
            mask[4 + index:12 + index, 5:28] = 255
            Image.fromarray(mask).save(self.root / "masks" / f"{index}.png")
            self.images.append(rel)
        self.weights = self.root / "weights"
        self.weights.mkdir()
        self.snapshots = self.root / "training" / "snapshots"
        self.labels = ["target"]
        self.selected = [stable_image_id(rel) for rel in self.images]

    def tearDown(self):
        self.temp.cleanup()

    def write_frozen_manifest(self) -> Path:
        path = self.root / ".crack_to_label_training" / "frozen_split.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "source_count": len(self.images),
                    "source_digest": source_digest(self.images),
                    "train": self.images[:4],
                    "validation": [self.images[4]],
                    "test": [self.images[5]],
                }
            ),
            encoding="utf-8",
        )
        return path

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

    def plan(self):
        draft = self.draft()
        return plan_segmentation_snapshot_specification(
            dataset_root=self.root,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 2},
            # The user-facing request remains generic. The dataset authority,
            # when present, must override this requested ad-hoc split.
            split_policy="generated_deterministic",
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=draft["draft_digest"],
            created_at="2026-08-19T00:00:00+00:00",
        )

    def test_verified_manifest_overrides_generated_split_and_protects_test(self):
        self.write_frozen_manifest()
        plan = self.plan()
        spec = plan["specification"]

        self.assertEqual(plan["split_summary"]["policy"], FROZEN_MANIFEST_SPLIT)
        self.assertEqual(spec["split_policy"]["policy"], FROZEN_MANIFEST_SPLIT)
        self.assertEqual(
            spec["split_policy"]["requested_policy"],
            "generated_deterministic",
        )
        self.assertEqual(plan["available_policies"], [FROZEN_MANIFEST_SPLIT])
        self.assertEqual(plan["split_summary"]["training_images"], 4)
        self.assertEqual(plan["split_summary"]["validation_images"], 1)
        self.assertEqual(plan["split_summary"]["excluded_images"], 1)

        expected_train = {stable_image_id(rel) for rel in self.images[:4]}
        expected_validation = {stable_image_id(self.images[4])}
        held_out = stable_image_id(self.images[5])
        self.assertEqual(set(spec["train_candidate_ids"]), expected_train)
        self.assertEqual(set(spec["validation_candidate_ids"]), expected_validation)
        self.assertEqual(dict(spec["excluded_candidates"])[held_out], "TEST_SPLIT_EXCLUDED")
        self.assertNotIn(held_out, spec["train_candidate_ids"])
        self.assertNotIn(held_out, spec["validation_candidate_ids"])

        provenance = spec["split_policy"]["authoritative_manifest"]
        self.assertEqual(provenance["source_count"], 6)
        self.assertEqual(provenance["train_count"], 4)
        self.assertEqual(provenance["validation_count"], 1)
        self.assertEqual(provenance["test_count"], 1)
        self.assertTrue(provenance["manifest_digest"].startswith("sha256:"))
        self.assertIn(
            "AUTHORITATIVE_FROZEN_SPLIT_ENFORCED",
            {item["code"] for item in plan["warnings"]},
        )

    def test_without_manifest_normal_generated_split_remains_available(self):
        plan = self.plan()
        self.assertEqual(plan["split_summary"]["policy"], "generated_deterministic")
        self.assertEqual(
            plan["available_policies"],
            ["respect_existing", "generated_deterministic"],
        )
        self.assertNotIn("authoritative_manifest", plan["split_summary"])

    def test_manifest_inventory_drift_fails_closed(self):
        path = self.write_frozen_manifest()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source_digest"] = "0" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.plan()


if __name__ == "__main__":
    unittest.main()

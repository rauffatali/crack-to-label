"""Regression tests for generic authoritative Trainer split manifests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.trainer.frozen_split import (
    FrozenSplitError,
    discover_frozen_split_manifest,
    frozen_candidate_membership,
    load_frozen_split_manifest,
    source_digest,
)


class Candidate:
    def __init__(self, stable_id: str, rel_path: str):
        self.stable_id = stable_id
        self.rel_path = rel_path


class FrozenSplitManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-frozen-split-")
        self.root = Path(self.temp.name)
        self.images = tuple(f"images/{index}.png" for index in range(5))

    def tearDown(self):
        self.temp.cleanup()

    def payload(self, *, train=None, validation=None, test=None):
        train = train or list(self.images[:3])
        validation = validation or [self.images[3]]
        test = test or [self.images[4]]
        return {
            "source_count": len(self.images),
            "source_digest": source_digest(self.images),
            "train": train,
            "validation": validation,
            "test": test,
        }

    def write(self, relative: str, payload=None) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload or self.payload()), encoding="utf-8")
        return path

    def test_discovers_legacy_manifest_and_verifies_inventory(self):
        self.write("output/miirag/baseline_split.json")
        manifest = discover_frozen_split_manifest(self.root, self.images)
        self.assertIsNotNone(manifest)
        assert manifest is not None
        self.assertEqual(manifest.source_kind, "miirag_legacy")
        self.assertEqual(manifest.source_count, 5)
        self.assertEqual(len(manifest.train), 3)
        self.assertEqual(len(manifest.validation), 1)
        self.assertEqual(len(manifest.test), 1)
        self.assertTrue(manifest.manifest_digest.startswith("sha256:"))
        self.assertEqual(manifest.role("images/4.png"), "test")

    def test_native_manifest_wins_when_semantics_match_legacy_copy(self):
        payload = self.payload()
        self.write(".crack_to_label_training/frozen_split.json", payload)
        self.write("output/miirag/baseline_split.json", payload)
        manifest = discover_frozen_split_manifest(self.root, self.images)
        assert manifest is not None
        self.assertEqual(manifest.source_kind, "trainer_native")
        self.assertEqual(
            manifest.source_relative_path,
            ".crack_to_label_training/frozen_split.json",
        )

    def test_conflicting_discovered_manifests_fail_closed(self):
        self.write(".crack_to_label_training/frozen_split.json")
        changed = self.payload(
            train=[self.images[0], self.images[1], self.images[3]],
            validation=[self.images[2]],
            test=[self.images[4]],
        )
        self.write("output/miirag/baseline_split.json", changed)
        with self.assertRaises(FrozenSplitError):
            discover_frozen_split_manifest(self.root, self.images)

    def test_inventory_drift_is_rejected(self):
        path = self.write("output/miirag/baseline_split.json")
        with self.assertRaises(FrozenSplitError):
            load_frozen_split_manifest(
                path,
                dataset_root=self.root,
                image_ids=(*self.images[:-1], "images/replacement.png"),
                source_kind="miirag_legacy",
            )

    def test_overlap_and_traversal_are_rejected(self):
        overlap = self.payload(
            train=list(self.images[:3]),
            validation=[self.images[2]],
            test=[self.images[4]],
        )
        with self.assertRaises(FrozenSplitError):
            load_frozen_split_manifest(
                self.write("overlap.json", overlap),
                dataset_root=self.root,
                image_ids=self.images,
                source_kind="test",
            )

        traversal = self.payload()
        traversal["train"][0] = "../outside.png"
        with self.assertRaises(FrozenSplitError):
            load_frozen_split_manifest(
                self.write("traversal.json", traversal),
                dataset_root=self.root,
                image_ids=self.images,
                source_kind="test",
            )

    def test_only_human_loop_feedback_may_use_val_only_split_and_confirmed_empty(self):
        feedback_images = self.images[:2]
        payload = {
            "source_count": 2,
            "source_digest": source_digest(feedback_images),
            "train": [feedback_images[0]],
            "validation": [feedback_images[1]],
            "test": [],
            "confirmed_empty": [feedback_images[0]],
            "human_loop": {
                "batch_id": "batch-1",
                "feedback_split_digest": "feedback-digest",
                "model_version": "v0",
            },
        }
        path = self.write(".crack_to_label_training/frozen_split.json", payload)
        manifest = load_frozen_split_manifest(
            path,
            dataset_root=self.root,
            image_ids=feedback_images,
            source_kind="trainer_native",
        )
        self.assertEqual(manifest.test, ())
        self.assertEqual(manifest.confirmed_empty, (feedback_images[0],))

        ordinary = dict(payload)
        ordinary.pop("human_loop")
        with self.assertRaises(FrozenSplitError):
            load_frozen_split_manifest(
                self.write("ordinary-val-only.json", ordinary),
                dataset_root=self.root,
                image_ids=feedback_images,
                source_kind="trainer_native",
            )

    def test_frozen_membership_requires_all_train_and_validation_candidates(self):
        path = self.write("output/miirag/baseline_split.json")
        manifest = load_frozen_split_manifest(
            path,
            dataset_root=self.root,
            image_ids=self.images,
            source_kind="miirag_legacy",
        )
        candidates = [
            Candidate(f"stable-{index}", rel)
            for index, rel in enumerate(self.images[:4])
        ]
        train, validation = frozen_candidate_membership(manifest, candidates)
        self.assertEqual(train, ("stable-0", "stable-1", "stable-2"))
        self.assertEqual(validation, ("stable-3",))

        with self.assertRaises(FrozenSplitError):
            frozen_candidate_membership(manifest, candidates[:-1])


if __name__ == "__main__":
    unittest.main()

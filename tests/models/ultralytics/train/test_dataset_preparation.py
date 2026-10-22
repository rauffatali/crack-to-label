"""Closed detection preparation from disposable sealed project snapshots."""

import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer import dataset_split_plan as splits
from core.trainer import training_plan_builder as builder
from core.trainer import provider_dataset_publication as p
from models.ultralytics.train import dataset_preparation as adapter
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_plan import intent_values


class PreparationFixture(SnapshotFixture):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        self.snapshot = self.materialize(self.make_spec(self.images))
        ids = sorted(member.stable_image_id for member in self.snapshot.manifest.members)
        split = splits.create_dataset_split_plan(self.snapshot.manifest.snapshot_id,
            {"kind": "explicit", "policy_version": 1, "train_member_ids": ids[:-1],
             "validation_member_ids": ids[-1:]}, root=self.storage)["split_plan"]
        self.split = splits.dataset_split_plan_from_dict(split)
        self.plan = builder.create_training_plan(root=self.storage, **intent_values(self.split))
        self.destination = self.project_storage.provider_dataset_destination()
        home = patch.object(Path, "home", side_effect=AssertionError("real home forbidden"))
        home.start(); self.addCleanup(home.stop)
        self.sentinel = self.workspace / "outside-sentinel"
        self.sentinel.write_bytes(b"preserve")
        self.addCleanup(lambda: self.assertEqual(self.sentinel.read_bytes(), b"preserve"))

    def inventory(self):
        return {str(path.relative_to(self.snapshot.path)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.snapshot.path.rglob("*") if path.is_file()}


class PreparationTests(PreparationFixture, unittest.TestCase):
    def test_deterministic_classes_splits_png_pairs_and_empty_labels(self):
        before = self.inventory()
        result = adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        files = dict(result.assets)
        data = json.loads(files["data.yaml"])
        self.assertEqual(data, {"train": "train.txt", "val": "validation.txt", "names": ["crack"]})
        wire = self.plan.to_dict()["split_plan"]
        for name, key in (("train.txt", "train_member_ids"), ("validation.txt", "validation_member_ids")):
            self.assertEqual(files[name].decode().splitlines(), ["./" + i + ".png" for i in wire[key]])
        empty = next(m for m in self.snapshot.manifest.members if m.approval_state == "confirmed_empty")
        self.assertEqual(files[empty.stable_image_id + ".txt"], b"")
        labels = [v for k, v in result.assets if k.endswith(".txt") and len(k) == 68 and v]
        self.assertTrue(all(v == b"0 0.5 0.5 0.25 0.25\n" for v in labels))
        self.assertEqual(self.inventory(), before)
        with self.assertRaises(p.PublicationError) as caught:
            adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        self.assertEqual(caught.exception.code, "publication_conflict")

    def test_foreign_project_rejects_before_publication(self):
        source = self.workspace / "other"
        source.mkdir()
        other = ApplicationStorage.open(root_override=self.workspace / "app").register_project(source)
        other.trainer_root.mkdir()
        with self.assertRaises(ValueError):
            adapter.prepare_detection_dataset(self.plan, destination=other.provider_dataset_destination())
        self.assertFalse((other.trainer_root / "provider_datasets").exists())

    def test_representable_other_model_is_not_preparation_support(self):
        plan = builder.create_training_plan(root=self.storage, **intent_values(self.split, family="yolo11"))
        with self.assertRaises(p.PublicationError) as caught:
            adapter.prepare_detection_dataset(plan, destination=self.destination)
        self.assertEqual(caught.exception.code, "unsupported_preparation_target")
        self.assertFalse((self.storage / "provider_datasets").exists())

    def test_segmentation_intent_is_explicitly_rejected(self):
        plan = builder.create_training_plan(root=self.storage, **intent_values(self.split, head="instance_segment"))
        with self.assertRaises(p.PublicationError) as caught:
            adapter.prepare_detection_dataset(plan, destination=self.destination)
        self.assertEqual(caught.exception.code, "unsupported_preparation_target")
        self.assertFalse((self.storage / "provider_datasets").exists())

    def test_payload_mutation_between_verification_and_capture_rejected(self):
        original = adapter._capture
        def mutate(destination, snapshot):
            image = snapshot.path / snapshot.manifest.members[0].image_path
            image.write_bytes(b"changed fixture")
            return original(destination, snapshot)
        with patch.object(adapter, "_capture", side_effect=mutate), self.assertRaises(p.PublicationError):
            adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        self.assertFalse((self.storage / "provider_datasets").exists())

    def test_hardlinked_payload_is_rejected_without_external_writes(self):
        image = self.snapshot.path / self.snapshot.manifest.members[0].image_path
        external = self.workspace / "image-copy"
        external.write_bytes(image.read_bytes())
        before = external.read_bytes()
        image.unlink(); os.link(external, image)
        with self.assertRaises(p.PublicationError):
            adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        self.assertEqual(external.read_bytes(), before)
        self.assertFalse((self.storage / "provider_datasets").exists())

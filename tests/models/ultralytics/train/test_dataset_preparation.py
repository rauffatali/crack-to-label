"""Closed detection preparation from disposable sealed project snapshots."""

import hashlib
import json
import os
from pathlib import Path
import random
import unittest
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from core.storage import ApplicationStorage
from core.trainer import dataset_split_plan as splits
from core.trainer import training_plan_builder as builder
from core.trainer import provider_dataset_publication as p
from core.trainer import checkpoint_identity, training_capacity as capacity
from core.trainer import training_executor_protocol as protocol, training_workspace as workspace
from models.ultralytics.train import checkpoint_catalog, dataset_preparation as adapter, execution_adapter
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values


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
    def test_independent_snapshot_binds_members_and_rejects_both_overlap_identities(self):
        source = adapter.prepare_detection_dataset(self.plan, destination=self.destination)

        def prepare(names):
            snapshot = self.materialize(self.make_spec(names))
            return adapter.prepare_independent_dataset(self.plan, project=self.project_storage,
                snapshot_id=snapshot.manifest.snapshot_id, source_dataset=source)

        def add(name, data):
            (self.dataset / name).write_bytes(data)
            self.session.images.append(name)
            self.write_annotation(name, "0 0.5 0.5 0.25 0.25\n")
            self.approve(name)

        with self.assertRaises(p.PublicationError) as same_member:
            prepare([self.images[0]])
        self.assertEqual(same_member.exception.code, "evaluation_dataset_overlap")
        add("images/renamed.png", (self.dataset / self.images[0]).read_bytes())
        with self.assertRaises(p.PublicationError) as same_content:
            prepare(["images/renamed.png"])
        self.assertEqual(same_content.exception.code, "evaluation_dataset_overlap")
        from io import BytesIO
        image = BytesIO()
        Image.new("RGB", (32, 32), (170, 110, 50)).save(image, format="PNG")
        add("images/independent.png", image.getvalue())
        dataset, selection = prepare(["images/independent.png"])
        assets = dict(dataset.assets)
        member, = selection["member_ids"]
        self.assertEqual(assets["train.txt"], b"")
        self.assertEqual(assets["validation.txt"], f"./{member}.png\n".encode("ascii"))
        self.assertEqual(json.loads(dataset.manifest)["provenance"]["source_publication_id"], source.publication_id)
        self.assertEqual(prepare(["images/independent.png"]), (dataset, selection))
        self.session.labels.append("different-class")
        self.lifecycle = type(self.lifecycle)(self.dataset, self.session.labels)
        add("images/incompatible.png", image.getvalue())
        with self.assertRaises(p.PublicationError) as different_classes:
            prepare(["images/incompatible.png"])
        self.assertEqual(different_classes.exception.code, "invalid_class_mapping")

    def test_research_publication_and_request_byte_boundary(self):
        rng = random.Random(3701)
        members = []
        for index in range(6):
            name = f"images/budget-{index}.png"
            size = (1728, 1728)
            Image.frombytes("RGB", size, rng.randbytes(3 * size[0] * size[1])).save(self.dataset / name)
            self.write_annotation(name, "0 0.5 0.5 0.25 0.25\n")
            self.session.images.append(name)
            self.approve(name)
            members.append(name)

        # The opaque checkpoint is local to the test; the production catalogue is untouched.
        checkpoint = b"opaque research capacity fixture"
        sha = hashlib.sha256(checkpoint).hexdigest()
        identity = checkpoint_identity.checkpoint_identity_from_dict(checkpoint_wire(len(checkpoint), sha))

        def make_plan(names):
            snapshot = self.materialize(self.make_spec(names))
            ids = sorted(member.stable_image_id for member in snapshot.manifest.members)
            split = splits.create_dataset_split_plan(snapshot.manifest.snapshot_id, {
                "kind": "explicit", "policy_version": 1, "train_member_ids": ids[:-1],
                "validation_member_ids": ids[-1:],
            }, root=self.storage)["split_plan"]
            values = intent_values(splits.dataset_split_plan_from_dict(split), epochs=3)
            return builder.create_training_plan(root=self.storage, **(values | {"checkpoint_identity": identity}))

        accepted = make_plan(members[:-1])
        with self.assertRaises(p.PublicationError) as smoke:
            adapter.prepare_detection_dataset(accepted, destination=self.destination)
        self.assertEqual(smoke.exception.code, "publication_too_large")
        self.assertFalse((self.storage / "provider_datasets").exists())

        dataset = adapter.prepare_detection_dataset(accepted, destination=self.destination, research=True)
        size = sum(len(data) for _, data in dataset.assets)
        self.assertGreater(size, p.MAX_BYTES)
        self.assertLess(size + len(dataset.manifest), p.RESEARCH_BYTES)
        self.assertEqual(len(dataset.assets), 2 * 5 + 3)
        with patch.object(checkpoint_catalog, "CHECKPOINTS", {
            "yolov8n.pt": checkpoint_catalog.CheckpointAsset(0, len(checkpoint), sha),
        }):
            request = execution_adapter.create_strict_cpu_request(
                accepted, project=self.project_storage, publication_id=dataset.publication_id,
                checkpoint=checkpoint, recipe_profile=capacity.RESEARCH_RECIPE,
            )
        execution = request.to_dict()
        self.assertEqual(len(execution["files"]), len(dataset.assets) + 1)
        self.assertEqual(sum(row[1] for row in execution["files"]), size + len(checkpoint))
        self.assertLessEqual(len(request.inputs), workspace.RESEARCH_INPUT_FILES)
        budget = capacity.production_budget(request)
        self.assertLessEqual(budget.input_bytes + budget.retained_bytes, workspace.MAX_BYTES)
        self.assertLessEqual(budget.peak_bytes, capacity.production_envelope("yolov8n.pt").combined)
        self.assertLessEqual(budget.checkpoint_load_bytes + budget.adapter_buffer_bytes,
                             budget.process_memory_bytes // 4)

        binding = {name: uuid4().hex for name in ("store_id", "run_id", "launch_nonce", "controller_id")}
        binding["scope_id"] = self.project_storage.scope_id
        envelope = {"request_sha256": request.sha256, "binding": binding, "epochs": 3, "duration_seconds": 240,
                    "workspace": {}, "execution": execution}
        bootstrap = protocol.ProviderBootstrap.create(request=envelope, **binding)
        self.assertEqual(protocol.ProviderBootstrap.decode(bootstrap._encoded).request(), envelope)
        self.assertLessEqual(len(request.encoded), 49152)
        self.assertLessEqual(len(bootstrap.frame()) - 4, 65536)

        rejected = make_plan(members)
        rejected_image_bytes = sum((self.dataset / name).stat().st_size for name in members)
        self.assertGreater(rejected_image_bytes, p.RESEARCH_BYTES)
        with self.assertRaises(p.PublicationError) as research:
            adapter.prepare_detection_dataset(rejected, destination=self.destination, research=True)
        self.assertEqual(research.exception.code, "publication_too_large")
        self.assertEqual(p.read_publication(self.destination, dataset.publication_id, expected_assets=dataset.assets),
                         dataset)
        print(f"RESEARCH_BOUNDARY accepted={size} rejected_images={rejected_image_bytes} "
              f"inputs={len(request.inputs)} request={len(request.encoded)} bootstrap={len(bootstrap.frame()) - 4} "
              f"allocated_inputs={budget.input_bytes} peak={budget.peak_bytes}")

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
        self.assertEqual(adapter.prepare_detection_dataset(self.plan, destination=self.destination, reuse=True), result)

    def test_foreign_project_rejects_before_publication(self):
        source = self.workspace / "other"
        source.mkdir()
        other = ApplicationStorage.open(root_override=self.workspace / "app").register_project(source)
        other.trainer_root.mkdir()
        with self.assertRaises(ValueError):
            adapter.prepare_detection_dataset(self.plan, destination=other.provider_dataset_destination())
        self.assertFalse((other.trainer_root / "provider_datasets").exists())

    def test_other_closed_detection_target_reuses_sealed_preparation(self):
        plan = builder.create_training_plan(root=self.storage, **intent_values(self.split, family="yolo11"))
        result = adapter.prepare_detection_dataset(plan, destination=self.destination)
        self.assertEqual(json.loads(result.manifest)["provenance"]["plan"], plan.to_dict())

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

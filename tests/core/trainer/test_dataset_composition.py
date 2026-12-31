from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import unittest
from unittest.mock import patch

from core.trainer import composition_snapshot, dataset_split_plan, materialized_snapshot as sealed
from core.trainer import dataset_composition as composition
from core.trainer.adaptation import _live_source
from tests.core.trainer.test_materialization import SnapshotFixture


def member(scope, image, annotation="a", role="train", groups=()):
    return composition.SourceMember(
        scope=scope, snapshot_id="f" * 64, member_id=image * 64,
        image_sha256=image * 64, annotation_sha256=annotation * 64,
        role=role, groups=tuple(groups),
    )


class DatasetCompositionTests(unittest.TestCase):
    def test_equivalent_duplicates_retain_provenance_and_count_once(self):
        first, second = member("a", "1"), member("b", "1")
        population = composition.merge_members([second, first])
        self.assertEqual(list(population.values()), [(first, second)])

    def test_reencoded_image_coalesces_and_cannot_cross_roles(self):
        first = replace(member("a", "1"), pixel_sha256="d" * 64)
        reencoded = replace(member("b", "2"), pixel_sha256="d" * 64)
        self.assertEqual(list(composition.merge_members([first, reencoded]).values()), [(first, reencoded)])
        with self.assertRaisesRegex(composition.CompositionError, "role"):
            composition.merge_members([first, replace(reencoded, role="test")])
        with self.assertRaisesRegex(composition.CompositionError, "replay"):
            composition.select_replay([first], count=1, seed=42, new_images=set(), new_pixels={reencoded.pixel_sha256})

    def test_conflicting_annotations_are_rejected(self):
        with self.assertRaisesRegex(composition.CompositionError, "annotation"):
            composition.merge_members([member("a", "1"), member("b", "1", annotation="b")])

    def test_image_cannot_cross_roles(self):
        with self.assertRaisesRegex(composition.CompositionError, "role"):
            composition.merge_members([member("a", "1"), member("b", "1", role="test")])

    def test_known_group_cannot_cross_roles(self):
        with self.assertRaisesRegex(composition.CompositionError, "group"):
            composition.merge_members([
                member("a", "1", groups=("survey:road-a",)),
                member("b", "2", role="validation", groups=("survey:road-a",)),
            ])

    def test_binding_requires_the_parent_or_exact_continuation(self):
        parent = {"kind": "registered_parent", "version_id": "a" * 64, "project_scope": "b" * 64}
        receipt = {"kind": "adaptation", "task": "detect", "parent": parent}
        plan = {"snapshot_id": "c" * 64, "task_identity": {"task_kind": "object_detection"}, "initialization": parent}
        self.assertTrue(composition_snapshot.matches_training_binding(receipt, plan))
        self.assertFalse(composition_snapshot.matches_training_binding(receipt, {
            **plan, "initialization": {**parent, "version_id": "d" * 64},
        }))
        resume = {"kind": "resume_training", "project_scope": parent["project_scope"], "snapshot_id": plan["snapshot_id"]}
        self.assertTrue(composition_snapshot.matches_training_binding(receipt, {**plan, "initialization": resume}))
        self.assertFalse(composition_snapshot.matches_training_binding(receipt, {
            **plan, "initialization": {**resume, "dataset_expansion": {}},
        }))

    def test_replay_is_deterministic_and_train_only(self):
        parent = [member("a", "1"), member("a", "2"), member("a", "3", role="validation")]
        selected = composition.select_replay(parent, count=1, seed=19, new_images={"1" * 64})
        self.assertEqual(selected, (parent[1],))
        self.assertEqual(composition.select_replay(parent[::-1], count=1, seed=19,
                                                   new_images={"1" * 64}), selected)
        self.assertEqual(composition.select_replay(parent, count=None, seed=19,
                                                   new_images={"1" * 64}), selected)
        with self.assertRaisesRegex(composition.CompositionError, "replay"):
            composition.select_replay(parent, count=2, seed=19, new_images={"1" * 64})


class SealedCompositionTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.source = self.materialize()
        self.destination = self.workspace / "composed"
        self.inputs = {}
        files = {row.relative_path: row for row in self.source.manifest.files}
        for index, original in enumerate(self.source.manifest.members):
            descriptor = files[original.image_path]
            fact = composition.SourceMember(
                "a" * 64, self.source.manifest.snapshot_id, original.stable_image_id,
                descriptor.sha256, original.annotation_semantic_digest, ("train", "validation")[index],
            )
            annotation = sealed.decode_json(sealed._read_file(self.source.path / original.annotation_path))
            self.inputs[fact] = (self.source, original, annotation, {})
        self.metadata = {"schema_version": 1, "kind": "adaptation", "task": "detect",
                         "created_at": self.spec.created_at, "parent": {"version_id": "d" * 64},
                         "independent_tests": [], "sources": []}

    def publish(self, recheck=nullcontext):
        return composition_snapshot.publish(
            self.destination, metadata=self.metadata, labels=["other", "crack"],
            population=composition.merge_members(self.inputs), inputs=self.inputs, recheck=recheck,
        )

    def test_freeze_class_mapping_membership_and_restore(self):
        result = self.publish()
        digest = result.manifest.snapshot_id
        reopened = sealed.load_materialized_snapshot(self.destination, digest)
        receipt = composition_snapshot.read_receipt(reopened)
        for row in reopened.manifest.members:
            payload = sealed.decode_json(sealed._read_file(reopened.path / row.annotation_path))
            self.assertEqual(payload["class_ids"]["boxes"], [1])
            self.assertEqual(len(receipt["members"][row.stable_image_id]["origins"]), 1)
        self.assertEqual(self.publish().manifest.snapshot_id, digest)
        self.assertTrue(self.publish().reused)
        split = dataset_split_plan.create_dataset_split_plan(digest, {
            "kind": "automatic", "algorithm_version": 1, "seed": 42, "validation_percent": 20,
        }, root=self.destination)["split_plan"]
        self.assertEqual(split["split_policy"]["kind"], "explicit")
        with self.assertRaisesRegex(dataset_split_plan.DatasetSplitPlanError, "frozen composition"):
            dataset_split_plan.create_dataset_split_plan(digest, {
                "kind": "explicit", "policy_version": 1, "train_member_ids": split["validation_member_ids"],
                "validation_member_ids": split["train_member_ids"],
            }, root=self.destination)

    def test_interrupted_publication_leaves_no_composed_snapshot_and_can_retry(self):
        @contextmanager
        def interrupted():
            raise composition.CompositionError("Preparation interrupted")
            yield

        with self.assertRaisesRegex(composition.CompositionError, "interrupted"):
            self.publish(interrupted)
        base = self.destination / "snapshots" / "v1"
        self.assertEqual(list(base.iterdir()), [base / ".staging"])
        self.assertEqual(list((base / ".staging").iterdir()), [])
        self.assertFalse(self.publish().reused)

    def test_oversized_receipt_never_publishes(self):
        with patch.object(composition_snapshot, "MAX_RECEIPT_BYTES", 32):
            with self.assertRaisesRegex(composition.CompositionError, "supported size"):
                self.publish()
        base = self.destination / "snapshots" / "v1"
        self.assertFalse(base.exists())

    def test_reuse_rechecks_live_evidence_without_building_a_stage(self):
        result = self.publish()

        @contextmanager
        def revoked():
            raise composition.CompositionError("Approval was revoked")
            yield

        with patch.object(composition_snapshot.tempfile, "mkdtemp", side_effect=AssertionError):
            with self.assertRaisesRegex(composition.CompositionError, "revoked"):
                self.publish(revoked)
            replay = self.publish()
        self.assertTrue(replay.reused)
        self.assertEqual(replay.manifest, result.manifest)

    def test_concurrent_publications_share_one_verified_identity(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = tuple(pool.map(lambda _: self.publish(), range(2)))
        self.assertEqual(first.manifest, second.manifest)
        self.assertEqual(sorted((first.reused, second.reused)), [False, True])
        self.assertEqual(list((first.path.parent / ".staging").iterdir()), [])

    def test_tampered_receipt_is_rejected_on_reopen(self):
        result = self.publish()
        (result.path / composition_snapshot.RECEIPT).write_bytes(b"{}")
        with self.assertRaises(sealed.MaterializationError):
            sealed.load_materialized_snapshot(self.destination, result.manifest.snapshot_id)

    def test_stale_live_revision_is_rejected_before_feedback_admission(self):
        from types import SimpleNamespace

        self.revoke()
        fact = next(iter(self.inputs))
        snapshot, member, _, _ = self.inputs[fact]
        project = SimpleNamespace(project_root=self.dataset, scope_id="a" * 64)
        with self.assertRaisesRegex(composition.CompositionError, "approval changed"):
            _live_source(project, snapshot, member, fact, required=True, state_reader=None)

    def test_box_only_approval_cannot_train_segmentation(self):
        _, _, annotation, _ = next(iter(self.inputs.values()))
        with self.assertRaisesRegex(composition.CompositionError, "incompatible"):
            composition_snapshot.map_annotation(annotation, ["crack"], "segment")
        with self.assertRaisesRegex(composition.CompositionError, "absent"):
            composition_snapshot.map_annotation(annotation, ["other"], "detect")

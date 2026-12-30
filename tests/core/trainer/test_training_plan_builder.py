"""Fresh admission against sealed snapshots in isolated temporary storage."""

from contextlib import ExitStack
from dataclasses import replace
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from core.trainer import training_plan as plan
from core.trainer import training_plan_builder as builder
from core.trainer import dataset_split_plan as split
from core.trainer import materialized_snapshot as snapshot_owner
from core.trainer import geometry_policy as geometry
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_plan import intent_values, rehash_split, wire_from_values


class TrainingPlanBuilderTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.snapshot = self.materialize()
        self.split = self.split_for(self.snapshot)
        self.args = intent_values(self.split)

    def split_for(self, snapshot, policy=None):
        ids = sorted(member.stable_image_id for member in snapshot.manifest.members)
        response = split.create_dataset_split_plan(snapshot.manifest.snapshot_id, policy or {
            "kind": "explicit", "policy_version": 1,
            "train_member_ids": ids[:-1], "validation_member_ids": ids[-1:]}, root=self.storage)
        return split.dataset_split_plan_from_dict(response["split_plan"])

    def create(self, **changes):
        return builder.create_training_plan(root=self.storage, **{**self.args, **changes})

    def error(self, code, action):
        with self.assertRaises(plan.TrainingPlanError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), str(plan.TrainingPlanError(code)))
        return caught.exception

    def altered_split(self, **changes):
        return split.dataset_split_plan_from_dict(rehash_split({**self.split.to_dict(), **changes}))

    def image_path(self):
        return self.snapshot.path / self.snapshot.manifest.members[0].image_path

    def test_snapshot_creation_deep_loads(self):
        with patch.object(snapshot_owner, "load_materialized_snapshot", wraps=snapshot_owner.load_materialized_snapshot) as load:
            value = self.create()
        load.assert_called_once_with(self.storage, self.snapshot.manifest.snapshot_id)
        self.assertEqual(value.snapshot_id, self.snapshot.manifest.snapshot_id)
        self.assertEqual(value.split_plan.to_dict(), self.split.to_dict())

    def test_snapshot_revalidation_deep_loads(self):
        value = self.create()
        with patch.object(snapshot_owner, "load_materialized_snapshot", wraps=snapshot_owner.load_materialized_snapshot) as load:
            fresh = builder.revalidate_training_plan(value, root=self.storage)
        load.assert_called_once_with(self.storage, value.snapshot_id)
        self.assertIsNot(value, fresh)
        self.assertEqual(value.to_json(), fresh.to_json())
        relocated = self.workspace / "relocated"
        shutil.copytree(self.storage, relocated)
        self.assertEqual(builder.revalidate_training_plan(value, root=relocated).to_json(), value.to_json())

    def test_snapshot_old_materialized_object_rejected(self):
        value = self.create()
        self.error("training_plan_locator_invalid", lambda: builder.revalidate_training_plan(value, root=self.snapshot))
        with self.assertRaises(TypeError):
            builder.create_training_plan(root=self.storage, snapshot=self.snapshot, **self.args)
        with self.assertRaises(TypeError):
            builder.revalidate_training_plan(value, root=self.storage, snapshot=self.snapshot)
        self.image_path().write_bytes(b"changed")
        self.error("training_plan_snapshot_invalid", lambda: builder.revalidate_training_plan(value, root=self.storage))

    def test_snapshot_root_locator_safety(self):
        class Locator:
            def __fspath__(self):
                raise AssertionError("No arbitrary path coercion")
        class String(str):
            pass
        for root in (None, Locator(), String(str(self.storage)), "relative", str(self.workspace / "bad."),
                     str(self.workspace / "CON"), "//server/share/trainer", str(self.workspace / ".crack_to_label_training")):
            self.error("training_plan_locator_invalid", lambda: builder.create_training_plan(root=root, **self.args))
        file_root = self.workspace / "file-root"; file_root.write_text("file", encoding="utf-8")
        self.error("training_plan_locator_invalid", lambda: builder.create_training_plan(root=file_root, **self.args))
        # The owner rejects link/reparse ancestors on every supported platform.
        from core.trainer.paths import TrainerPathError
        with patch.object(snapshot_owner, "validate_training_root", side_effect=TrainerPathError("linked root")):
            self.error("training_plan_locator_invalid", self.create)
        value = self.create()
        for root in (str(self.storage), self.storage):
            with patch.object(snapshot_owner, "load_materialized_snapshot", wraps=snapshot_owner.load_materialized_snapshot) as load:
                exact = builder.create_training_plan(root=root, **self.args)
            load.assert_called_once_with(root, value.snapshot_id)
            self.assertEqual(exact.to_json(), value.to_json())
            with patch.object(snapshot_owner, "load_materialized_snapshot", wraps=snapshot_owner.load_materialized_snapshot) as load:
                fresh = builder.revalidate_training_plan(value, root=root)
            load.assert_called_once_with(root, value.snapshot_id)
            self.assertEqual(fresh.to_json(), value.to_json())
        calls = {}
        def trap(name):
            calls[name] = calls.get(name, 0) + 1
            raise AssertionError("Foreign locator hook: " + name)
        class Meta(type):
            def __eq__(cls, other): return trap("equality")
            def __hash__(cls): return trap("hash")
            def __instancecheck__(cls, other): return trap("instance")
            def __subclasscheck__(cls, other): return trap("subclass")
        class Foreign(metaclass=Meta):
            def __getattribute__(self, name): return trap("attribute")
            def __getattr__(self, name): return trap("missing_attribute")
            def __fspath__(self): return trap("path")
            def __iter__(self): return trap("iteration")
            def __getitem__(self, key): return trap("mapping")
        class UnhashableMeta(Meta):
            __hash__ = None
        class Unhashable(Foreign, metaclass=UnhashableMeta):
            pass
        class SpoofMeta(Meta):
            def __eq__(cls, other):
                calls["equality"] = calls.get("equality", 0) + 1
                return True
        class Spoof(Foreign, metaclass=SpoofMeta):
            pass
        class OpenMeta(Meta):
            def __eq__(cls, other): return open("foreign-locator")
        class OpenRoot(Foreign, metaclass=OpenMeta):
            pass
        class StatMeta(Meta):
            def __eq__(cls, other): return os.stat("foreign-locator")
        class StatRoot(Foreign, metaclass=StatMeta):
            pass
        class NetworkMeta(Meta):
            def __eq__(cls, other):
                import socket
                return socket.socket()
        class NetworkRoot(Foreign, metaclass=NetworkMeta):
            pass
        class ProcessMeta(Meta):
            def __eq__(cls, other):
                import subprocess
                return subprocess.Popen(["foreign-locator"])
        class ProcessRoot(Foreign, metaclass=ProcessMeta):
            pass
        class StringRoot(str, metaclass=Meta):
            pass
        class PathRoot(type(Path())):
            pass
        class PathLike(os.PathLike):
            def __fspath__(self): return trap("path")
        roots = (None, object(), self.snapshot, Foreign(), Unhashable(), Spoof(), OpenRoot(), StatRoot(),
                 NetworkRoot(), ProcessRoot(), StringRoot(str(self.storage)), PathRoot(self.storage), PathLike())
        oversized = plan.training_plan_from_dict(value.to_dict())
        object.__setattr__(oversized, "plan_id", "x" * 1_048_577)
        oversized_args = {name: getattr(oversized, name) for name in self.args}
        object.__setattr__(oversized.geometry_policy, "policy_kind", "x" * 1_048_577)
        deep = plan.training_plan_from_dict(value.to_dict())
        object.__setattr__(deep.geometry_policy, "policy_kind", [[[[[[[[[0]]]]]]]]])
        deep_args = {name: getattr(deep, name) for name in self.args}
        with ExitStack() as stack:
            effects = [stack.enter_context(patch(name, side_effect=AssertionError(name))) for name in (
                "builtins.open", "io.open", "os.stat", "pathlib.Path.stat", "socket.socket", "subprocess.Popen")]
            for root in roots:
                for stored, args, code, message in (
                    (value, self.args, "training_plan_locator_invalid", "The snapshot locator is invalid."),
                    (oversized, oversized_args, "training_plan_too_large", "The training plan exceeds the v1 wire limits."),
                    (deep, deep_args, "training_plan_too_large", "The training plan exceeds the v1 wire limits."),
                ):
                    for action in (lambda: builder.create_training_plan(root=root, **args),
                                   lambda: builder.revalidate_training_plan(stored, root=root)):
                        error = self.error(code, action)
                        self.assertEqual(str(error), message)
            self.assertEqual(calls, {})
            for effect in effects:
                effect.assert_not_called()

    def test_snapshot_missing_snapshot(self):
        absent = self.altered_split(snapshot_id="f" * 64)
        self.error("training_plan_snapshot_not_found", lambda: self.create(snapshot_id=absent.snapshot_id, split_plan=absent))

    def test_snapshot_corrupt_manifest_spec_and_payload(self):
        for relative in ("manifest.json", "spec.json", self.snapshot.manifest.members[0].image_path,
                         self.snapshot.manifest.members[0].annotation_path):
            path = self.snapshot.path / relative
            before = path.read_bytes()
            try:
                path.write_bytes(b"corrupt")
                self.error("training_plan_snapshot_invalid", self.create)
            finally:
                path.write_bytes(before)

    def test_snapshot_same_size_mtime_byte_mutation(self):
        path = self.image_path(); before = path.read_bytes(); info = path.stat()
        path.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(path.stat().st_size, info.st_size)
        self.assertEqual(path.stat().st_mtime_ns, info.st_mtime_ns)
        self.error("training_plan_snapshot_invalid", self.create)

    def test_snapshot_changed_entries_during_verification(self):
        original = snapshot_owner._read_file
        changed = False
        def read(path):
            nonlocal changed
            encoded = original(path)
            if path.name == "image.bin" and not changed:
                changed = True
                (self.snapshot.path / "unexpected").write_bytes(b"entry")
            return encoded
        with patch.object(snapshot_owner, "_read_file", side_effect=read):
            self.error("training_plan_snapshot_invalid", self.create)
        self.assertTrue(changed)

    def test_snapshot_stale_snapshot_split(self):
        self.error("training_plan_snapshot_mismatch", lambda: self.create(snapshot_id="f" * 64))
        stale = self.altered_split(spec_digest="f" * 64)
        with patch.object(snapshot_owner, "load_materialized_snapshot", wraps=snapshot_owner.load_materialized_snapshot) as load:
            self.error("training_plan_split_mismatch", lambda: self.create(split_plan=stale))
        load.assert_called_once()

    def test_snapshot_only_fresh_detached_bindings_retained(self):
        old_spec = self.snapshot.spec
        object.__setattr__(self.snapshot, "spec", replace(old_spec, created_at="2000-01-01T00:00:00Z"))
        value = self.create()
        for name, authority in self.args.items():
            if name != "snapshot_id":
                self.assertIsNot(getattr(value, name), authority)
        self.assertFalse(hasattr(value, "snapshot"))
        self.assertFalse(hasattr(value, "root"))
        object.__setattr__(self.args["training_config"], "epochs", 0)
        self.assertEqual(value.training_config.epochs, 10)
        later = self.materialize(replace(self.spec, created_at="2026-10-06T00:00:00Z"))
        self.assertEqual(old_spec.spec_digest, later.spec.spec_digest)
        self.assertNotEqual(value.snapshot_id, later.manifest.snapshot_id)
        later_plan = builder.create_training_plan(root=self.storage, **intent_values(self.split_for(later)))
        self.assertNotEqual(value.plan_id, later_plan.plan_id)

    def test_snapshot_no_payload_reopen_after_load(self):
        original_load = snapshot_owner.load_materialized_snapshot
        original_read = snapshot_owner._read_file
        loaded = False
        def read(path, *, expected_size=None):
            self.assertFalse(loaded, "Payload reopened after deep verification")
            return original_read(path, expected_size=expected_size)
        def load(root, snapshot_id):
            nonlocal loaded
            result = original_load(root, snapshot_id)
            loaded = True
            return result
        with patch.object(snapshot_owner, "_read_file", side_effect=read), \
                patch.object(snapshot_owner, "load_materialized_snapshot", side_effect=load):
            value = self.create()
        self.assertTrue(loaded)
        with patch.object(Path, "open", side_effect=AssertionError("No payload IO")):
            value.to_dict(); value.to_json(); value.semantic_payload()

    def test_snapshot_no_live_dataset_access_or_source_mutation(self):
        def inventory():
            return {str(p.relative_to(self.workspace)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in self.workspace.rglob("*") if p.is_file()}
        before = inventory(); environment = dict(os.environ)
        original_read = snapshot_owner._read_file
        def read(path, *, expected_size=None):
            self.assertTrue(path.is_relative_to(self.storage))
            return original_read(path, expected_size=expected_size)
        with ExitStack() as stack:
            stack.enter_context(patch.object(snapshot_owner, "_read_file", side_effect=read))
            for name in ("core.trainer.output_inventory.build_inventory", "core.trainer.materialization.materialize_snapshot",
                         "socket.socket", "socket.create_connection", "subprocess.Popen", "os.system"):
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
            value = self.create()
            builder.revalidate_training_plan(value, root=self.storage)
        self.assertEqual(before, inventory())
        self.assertEqual(environment, dict(os.environ))

    def test_split_owner_revalidation_and_forged_policy(self):
        wire = self.split.to_dict()
        object.__setattr__(self.split.split_policy, "policy_version", 99)
        object.__setattr__(self.split, "to_dict", lambda: copy.deepcopy(wire))
        object.__setattr__(self.split, "__post_init__", lambda: None)
        object.__setattr__(self.split.split_policy, "to_dict", lambda: wire["split_policy"])
        object.__setattr__(self.split.split_policy, "__post_init__", lambda: None)
        with patch.object(snapshot_owner, "load_materialized_snapshot", side_effect=AssertionError("No IO")):
            self.error("invalid_training_plan_split", self.create)

    def test_split_schema_and_digest_revalidation(self):
        for name, value in (("schema_version", 2), ("split_plan_id", "f" * 64), ("split_plan_digest", "f" * 64)):
            forged = split.dataset_split_plan_from_dict(self.split.to_dict())
            object.__setattr__(forged, name, value)
            with patch.object(snapshot_owner, "load_materialized_snapshot", side_effect=AssertionError("No IO")):
                self.error("invalid_training_plan_split", lambda: self.create(split_plan=forged))

    def test_split_snapshot_spec_class_map_agreement(self):
        for name in ("spec_digest", "class_map_digest"):
            stale = self.altered_split(**{name: "f" * 64})
            self.error("training_plan_split_mismatch", lambda: self.create(split_plan=stale))
        other = replace(self.snapshot, manifest=replace(self.snapshot.manifest, snapshot_id="f" * 64))
        with patch.object(snapshot_owner, "load_materialized_snapshot", return_value=other):
            self.error("training_plan_snapshot_mismatch", self.create)

    def test_split_unknown_member(self):
        stale = self.altered_split(train_member_ids=["f" * 64])
        self.error("training_plan_split_mismatch", lambda: self.create(split_plan=stale))

    def test_split_missing_member(self):
        three = self.materialize(self.make_spec(self.images))
        complete = self.split_for(three)
        wire = complete.to_dict(); wire["train_member_ids"] = wire["train_member_ids"][:1]
        missing = split.dataset_split_plan_from_dict(rehash_split(wire))
        self.error("training_plan_split_mismatch", lambda: self.create(snapshot_id=three.manifest.snapshot_id, split_plan=missing))

    def test_split_duplicate_and_overlapping_members(self):
        for train, validation in ((self.split.train_member_ids * 2, self.split.validation_member_ids),
                                  (self.split.train_member_ids, self.split.train_member_ids),
                                  ((), self.split.validation_member_ids)):
            forged = split.dataset_split_plan_from_dict(self.split.to_dict())
            object.__setattr__(forged, "train_member_ids", train)
            object.__setattr__(forged, "validation_member_ids", validation)
            self.error("invalid_training_plan_split", lambda: self.create(split_plan=forged))

    def test_split_identical_image_bytes_across_splits(self):
        first, second = (self.dataset / name for name in self.images[:2])
        second.write_bytes(first.read_bytes()); self.approve(self.images[1])
        duplicate = self.materialize(self.make_spec(self.images[:2]))
        ids = sorted(member.stable_image_id for member in duplicate.manifest.members)
        wire = self.split.to_dict()
        wire.update(snapshot_id=duplicate.manifest.snapshot_id, spec_digest=duplicate.spec.spec_digest,
                    class_map_digest=duplicate.spec.class_map_digest,
                    train_member_ids=ids[:1], validation_member_ids=ids[1:])
        value = split.dataset_split_plan_from_dict(rehash_split(wire))
        self.error("training_plan_split_mismatch", lambda: self.create(snapshot_id=value.snapshot_id, split_plan=value))

    def test_split_automatic_assignment_recomputed(self):
        automatic = self.split_for(self.snapshot, {"kind": "automatic", "algorithm_version": 1,
                                                   "seed": 7, "validation_percent": 20})
        self.create(split_plan=automatic)
        wire = automatic.to_dict()
        wire["train_member_ids"], wire["validation_member_ids"] = wire["validation_member_ids"], wire["train_member_ids"]
        forged = split.dataset_split_plan_from_dict(rehash_split(wire))
        self.error("training_plan_split_mismatch", lambda: self.create(split_plan=forged))

    def geometry_intent(self, head):
        values = intent_values(self.split, head=head)
        with patch.object(geometry, "convert_training_geometry", side_effect=AssertionError("No conversion")), \
                patch.object(geometry, "convert_training_geometry_collection", side_effect=AssertionError("No preparation")):
            value = builder.create_training_plan(root=self.storage, **values)
            builder.revalidate_training_plan(value, root=self.storage)
        self.assertFalse(hasattr(value, "geometry_ready"))
        self.assertFalse(hasattr(value, "training_supported"))
        return value

    def test_geometry_detection_policy_bound_without_conversion(self):
        value = self.geometry_intent("detect")
        self.assertEqual(value.geometry_policy.policy_kind, "detection_boxes_and_polygon_envelopes")
        self.assertEqual(geometry.geometry_conversion_behavior(value.geometry_policy, "polygon_ring"), "lossy_envelope")

    def test_geometry_instance_box_intent_not_prepared(self):
        value = self.geometry_intent("instance_segment")
        self.assertEqual(geometry.geometry_conversion_behavior(value.geometry_policy, "box_xyxy"), "reject")
        self.assertEqual(value.to_dict(), wire_from_values(intent_values(self.split, head="instance_segment")))

    def test_geometry_multipart_defer_intent_not_prepared(self):
        relative = self.images[0]
        self.annotation_path(relative).unlink()
        source = self.dataset / "output/instance/coco/annotations.json"
        source.parent.mkdir(parents=True)
        rings = [[1, 1, 5, 1, 5, 5, 1, 5], [8, 1, 12, 1, 12, 5, 8, 5]]
        source.write_text(json.dumps({"images": [{"id": 1, "file_name": relative}],
            "categories": [{"id": 1, "name": "crack"}], "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "segmentation": rings, "iscrowd": 0, "area": 32}]}),
            encoding="utf-8")
        self.approve(relative)
        grouped = self.materialize(self.make_spec(self.images[:2]))
        member = next(m for m in grouped.manifest.members if m.normalized_source_path == relative)
        annotation = json.loads((grouped.path / member.annotation_path).read_bytes())
        self.assertEqual(len(annotation["semantics"]["coco_instance_groups"][0]["rings"]), 2)
        self.split = self.split_for(grouped)
        value = self.geometry_intent("instance_segment")
        self.assertEqual(geometry.geometry_conversion_behavior(value.geometry_policy, "polygon_group"), "defer")

    def test_geometry_required_reject_defer_left_for_verified_preparation(self):
        value = self.geometry_intent("instance_segment")
        for kind, behavior in (("box_xyxy", "reject"), ("polygon_group", "defer"), ("binary_mask", "defer"),
                               ("point_prompt", "reject"), ("open_polyline", "reject")):
            self.assertEqual(geometry.geometry_conversion_behavior(value.geometry_policy, kind), behavior)
        self.assertFalse(hasattr(value, "executable"))

    def test_guards_snapshot_before_split_binding_precedence(self):
        stale = self.altered_split(spec_digest="f" * 64)
        self.image_path().write_bytes(b"corrupt")
        with patch.object(split, "validate_dataset_split_plan", side_effect=AssertionError("Must verify snapshot first")):
            self.error("training_plan_snapshot_invalid", lambda: self.create(split_plan=stale))
        with patch.object(snapshot_owner, "load_materialized_snapshot", side_effect=RuntimeError("programmer bug")):
            with self.assertRaisesRegex(RuntimeError, "programmer bug"):
                self.create()

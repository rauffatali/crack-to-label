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
    def test_conversion_failure_captures_verified_member_without_publishing(self):
        from core.trainer.preparation_diagnostics import capture, valid
        before = self.inventory()
        members = self.snapshot.manifest.members
        with patch.object(adapter, "serialize_labels",
                          side_effect=adapter.publication.PublicationError("unsupported_preparation_geometry")), \
                patch.object(p, "publish", side_effect=AssertionError("failed conversion must not publish")):
            with self.assertRaises(p.PublicationError) as caught:
                adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
        details = capture(caught.exception)
        self.assertEqual(details["image_id"], members[0].stable_image_id)
        self.assertEqual(details["image_name"], members[0].normalized_source_path)
        self.assertEqual(details["image_index"], 1)
        self.assertEqual(details["image_count"], len(members))
        self.assertFalse(valid({**details, "image_name": "C:/private.png"}, details["code"]))
        self.assertEqual(self.inventory(), before)

    def test_preparation_stage_counts_follow_real_conversion_and_publication(self):
        seen = []
        def stage(name, completed=None, total=None):
            seen.append((name, completed, total))
        prepared = adapter.prepare_detection_dataset(self.plan, destination=self.destination,
            research="local", reuse=True, progress=lambda *args, **kwargs: None, stage_progress=stage)
        count = len(self.snapshot.manifest.members)
        self.assertEqual([row for row in seen if row[0]=="convert"],
                         [("convert", i, count) for i in range(count+1)])
        self.assertIn(("publish", 0, count*2+3), seen)
        self.assertIn(("verify", None, None), seen)
        seen.clear()
        reused = adapter.prepare_detection_dataset(self.plan, destination=self.destination,
            research="local", reuse=True, progress=lambda *args, **kwargs: None, stage_progress=stage)
        self.assertEqual(prepared.publication_id, reused.publication_id)
        self.assertIn(("reuse", None, None), seen)
        self.assertFalse(any(row[0]=="publish" for row in seen))

    def test_imported_singleton_coco_and_box_rows_prepare_without_duplicate_objects(self):
        relative=self.images[0]
        # The imported app output contains a detection label file and COCO
        # polygon instances. No stable sidecar IDs are available.
        self.write_annotation(relative,"0 0.25 0.25 0.25 0.25\n0 0.75 0.75 0.25 0.25\n")
        path=self.dataset/"output/instance/coco/annotations.json"
        path.parent.mkdir(parents=True)
        rings=[[2.3,2.1,6.7,2.1,6.7,6.8,2.3,6.8],
               [10.3,10.1,14.7,10.1,14.7,14.8,10.3,14.8]]
        path.write_text(json.dumps({"images":[{"id":1,"file_name":relative}],
            "categories":[{"id":1,"name":"crack"}],
            "annotations":[{"id":i+1,"image_id":1,"category_id":1,
                            "segmentation":[ring],"iscrowd":0,"area":16}
                           for i,ring in enumerate(rings)]}),encoding="utf-8")
        self.approve(relative)
        snapshot=self.materialize(self.make_spec(self.images[:2]))
        member=next(m for m in snapshot.manifest.members if m.normalized_source_path==relative)
        annotation=json.loads((snapshot.path/member.annotation_path).read_bytes())
        self.assertEqual(len(annotation["semantics"]["coco_instance_groups"]),2)
        self.assertEqual(len(annotation["semantics"]["boxes"]),2)
        self.assertEqual(len(annotation["semantics"]["polygons"]),2)
        ids=sorted(m.stable_image_id for m in snapshot.manifest.members)
        split=splits.dataset_split_plan_from_dict(splits.create_dataset_split_plan(
            snapshot.manifest.snapshot_id,{"kind":"explicit","policy_version":1,
                "train_member_ids":ids[:-1],"validation_member_ids":ids[-1:]},
            root=self.storage)["split_plan"])
        plan=builder.create_training_plan(root=self.storage,**intent_values(split))
        before={x.relative_path:x.sha256 for x in snapshot.manifest.files}
        dataset=adapter.prepare_detection_dataset(plan,destination=self.destination)
        rows=dict(dataset.assets)[member.stable_image_id+".txt"].decode().splitlines()
        self.assertEqual(len(rows),2)
        self.assertEqual({tuple(map(float,row.split())) for row in rows},
                         {(0.,.25,.25,.25,.25),(0.,.75,.75,.25,.25)})
        self.assertEqual({name:hashlib.sha256((snapshot.path/name).read_bytes()).hexdigest()
                          for name in before},before)
        self.assertEqual(adapter.prepare_detection_dataset(plan,destination=self.destination,reuse=True),dataset)

    def test_explicit_instance_pairs_use_authoritative_detection_boxes(self):
        image = {"encoded_format": "PNG", "exif_orientation": 1, "width": 16, "height": 16}
        polygon = {"label": "crack", "instance_id": 7,
                   "geometry": [[2.3, 2.1], [6.7, 2.1], [6.7, 6.8], [2.3, 6.8]]}
        box = {"label": "crack", "instance_id": 7, "geometry": [2, 2, 6, 6]}
        annotation = {"image": image, "coordinate_frame": "exif_transposed_pixels",
                      "semantics": {"boxes": [box], "polygons": [polygon]}}
        self.assertEqual(adapter.serialize_labels(self.plan, annotation, {"crack": 0}),
                         b"0 0.25 0.25 0.25 0.25\n")
        for changed in ({**polygon, "instance_id": 0}, {**polygon, "instance_id": 8},
                        {**polygon, "label": "foreign"},
                        {**polygon, "geometry": [[9, 9], [10, 9], [10, 10], [9, 10]]}):
            with self.subTest(changed=changed):
                annotation["semantics"]["polygons"] = [changed]
                with self.assertRaises((p.PublicationError, adapter.geometry_policy.TrainingGeometryPolicyError)):
                    adapter.serialize_labels(self.plan, annotation, {"crack": 0})

    def test_detection_uses_proven_box_even_when_redundant_contour_crosses(self):
        from types import SimpleNamespace
        g = adapter.geometry_policy
        image = {"encoded_format": "PNG", "exif_orientation": 1, "width": 16, "height": 16}
        box = {"label": "crack", "instance_id": 7, "geometry": [2, 2, 6, 6]}
        polygon = {"label": "crack", "instance_id": 7,
                   "geometry": [[2, 2], [6, 6], [2, 6], [6, 2]]}
        annotation = {"image": image, "coordinate_frame": "exif_transposed_pixels",
                      "semantics": {"boxes": [box], "polygons": [polygon]}}
        original = json.dumps(annotation, sort_keys=True)
        self.assertEqual(adapter.serialize_labels(self.plan, annotation, {"crack": 0}),
                         b"0 0.25 0.25 0.25 0.25\n")
        segment = SimpleNamespace(model_identity=SimpleNamespace(architecture_head="instance_segment"),
            geometry_policy=g.create_training_geometry_policy(policy_kind="instance_polygons_only"))
        with self.assertRaises(g.TrainingGeometryPolicyError):
            adapter.serialize_labels(segment, annotation, {"crack": 0})
        self.assertEqual(json.dumps(annotation, sort_keys=True), original)
        # An unpaired polygon cannot confer a valid detection label.
        annotation["semantics"]["boxes"] = []
        with self.assertRaises(g.TrainingGeometryPolicyError):
            adapter.serialize_labels(self.plan, annotation, {"crack": 0})

    def test_redundant_consecutive_and_closing_vertices_preserve_polygon(self):
        from types import SimpleNamespace
        g = adapter.geometry_policy
        plan = SimpleNamespace(model_identity=SimpleNamespace(architecture_head="instance_segment"),
            geometry_policy=g.create_training_geometry_policy(policy_kind="instance_polygons_only"))
        polygon = {"label": "crack", "instance_id": 7,
                   "geometry": [[2, 2], [6, 2], [6, 6], [2, 6]]}
        annotation = {"image": {"encoded_format": "PNG", "exif_orientation": 1, "width": 16, "height": 16},
                      "coordinate_frame": "exif_transposed_pixels", "semantics": {"boxes": [], "polygons": [polygon]}}
        expected = adapter.serialize_labels(plan, annotation, {"crack": 0})
        polygon["geometry"] = [[2, 2], [2, 2], [6, 2], [6, 6], [2, 6], [2, 2]]
        original = json.dumps(annotation, sort_keys=True)
        self.assertEqual(adapter.serialize_labels(plan, annotation, {"crack": 0}), expected)
        self.assertEqual(json.dumps(annotation, sort_keys=True), original)
        polygon["geometry"] = [[2, 2], [6, 2], [2, 2], [6, 6], [2, 6]]
        with self.assertRaises(g.TrainingGeometryPolicyError):
            adapter.serialize_labels(plan, annotation, {"crack": 0})

    def test_derived_rounding_at_boundary_is_bounded_and_does_not_edit_snapshot(self):
        import math
        box = {"label": "crack", "instance_id": 7,
               "geometry": [0, 0, math.nextafter(16., math.inf), 16]}
        annotation = {"image": {"encoded_format": "PNG", "exif_orientation": 1, "width": 16, "height": 16},
                      "coordinate_frame": "exif_transposed_pixels", "semantics": {"boxes": [box], "polygons": []}}
        original = json.dumps(annotation)
        self.assertEqual(adapter.serialize_labels(self.plan, annotation, {"crack": 0}), b"0 0.5 0.5 1 1\n")
        self.assertEqual(json.dumps(annotation), original)
        box["geometry"][2] = 16.001
        with self.assertRaises(adapter.geometry_policy.TrainingGeometryPolicyError) as caught:
            adapter.serialize_labels(self.plan, annotation, {"crack": 0})
        self.assertIn("outside", caught.exception.detail)
        self.assertIn("instance 7", caught.exception.detail)

    def test_held_out_geometry_diagnostics_name_members_without_publication(self):
        name = "test/images/geometry.png"
        path = self.dataset / name
        path.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), (90, 30, 20)).save(path)
        self.session.images.append(name)
        self.write_annotation(name, "0 0.25 0.25 0.25 0.25\n")
        polygon = self.annotation_path(name).parents[2] / "mask" / "yolo" / "geometry.txt"
        polygon.parent.mkdir(parents=True)
        polygon.write_text("0 0.6 0.6 0.8 0.6 0.8 0.8 0.6 0.8\n", encoding="utf-8")
        self.approve(name)
        snapshot = self.materialize(self.make_spec([name]))
        before = {item.relative_path: item.sha256 for item in snapshot.manifest.files}
        with patch.object(p, "publish", side_effect=AssertionError("diagnostics may not publish")):
            diagnostics = adapter.inspect_evaluation_geometry(self.plan, project=self.project_storage,
                snapshot_id=snapshot.manifest.snapshot_id)
        self.assertEqual(diagnostics["images"], 1)
        self.assertEqual(diagnostics["issues"], [{"image": name, "code": "ambiguous_training_geometry_representations"}])
        self.assertEqual({name: hashlib.sha256((snapshot.path/name).read_bytes()).hexdigest()
                          for name in before}, before)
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
        # Independent preparation returns metadata only. Read the committed
        # publication explicitly when verifying the actual label bytes.
        self.assertEqual(dataset.assets, ())
        complete = p.read_publication(self.destination, dataset.publication_id, include_assets=True)
        self.assertEqual(complete.manifest, dataset.manifest)
        assets = dict(complete.assets)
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

    def test_normalization_matches_all_approved_exif_frames(self):
        from io import BytesIO
        from PIL import ImageOps

        image = Image.new("RGB", (20, 16), "white")
        image.paste("black", (0, 0, 8, 6))
        for fmt in ("JPEG", "PNG"):
            for orientation in range(1, 9):
                with self.subTest(format=fmt, orientation=orientation):
                    source = BytesIO()
                    exif = Image.Exif()
                    exif[274] = orientation
                    image.save(source, format=fmt, exif=exif)
                    raw = source.getvalue()
                    width, height = (20, 16) if orientation < 5 else (16, 20)
                    metadata = dict(encoded_format=fmt, exif_orientation=orientation, width=width, height=height)
                    derived = adapter._normalized_png(raw, metadata)
                    self.assertEqual(adapter._normalized_png(raw, metadata), derived)
                    with Image.open(BytesIO(derived)) as result, Image.open(BytesIO(raw)) as original:
                        self.assertEqual(result.size, (width, height))
                        self.assertEqual(result.tobytes(), ImageOps.exif_transpose(original).tobytes())
                        self.assertNotIn(274, result.getexif())
                    for change in (dict(width=width+1), dict(exif_orientation=9)):
                        with self.assertRaises(ValueError):
                            adapter._normalized_png(raw, {**metadata, **change})

    def test_oriented_jpeg_preserves_frame_and_source(self):
        from io import BytesIO
        from PIL import ImageOps

        relative = "images/turned.jpg"
        path = self.dataset / relative
        image = Image.new("RGB", (20, 16), "white")
        image.paste("black", (0, 0, 10, 8))
        exif = Image.Exif()
        exif[274] = 6
        image.save(path, exif=exif)
        raw = path.read_bytes()
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.2\n")
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        result = adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        prepared, selection = adapter.prepare_independent_dataset(self.plan, project=self.project_storage,
            snapshot_id=snapshot.manifest.snapshot_id, source_dataset=result)
        member, = selection["member_ids"]
        provenance = json.loads(prepared.manifest)["provenance"]
        self.assertTrue(adapter.matches_preparation(provenance, self.plan.to_dict(), selection=selection))
        report = adapter.inspect_evaluation_geometry(self.plan, project=self.project_storage,
                                                     snapshot_id=snapshot.manifest.snapshot_id)
        self.assertEqual(report["issues"], [])
        transform = provenance["normalization"]["members"][member]
        self.assertEqual(transform["raw"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(transform["orientation"], 6)
        files = dict(p.read_publication(self.destination, prepared.publication_id).assets)
        encoded = files[member + ".png"]
        self.assertEqual(transform["derived"], hashlib.sha256(encoded).hexdigest())
        with Image.open(BytesIO(encoded)) as derived, Image.open(path) as original:
            self.assertEqual(derived.size, (16, 20))
            self.assertEqual(derived.tobytes(), ImageOps.exif_transpose(original).tobytes())
            self.assertFalse(derived.getexif())
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(list(map(float, files[member + ".txt"].split())), [0, .5, .5, .25, .2])
        local, _ = adapter.prepare_independent_dataset(self.plan, project=self.project_storage,
            snapshot_id=snapshot.manifest.snapshot_id, source_dataset=result, research="local")
        reopened, _ = adapter.prepare_independent_dataset(self.plan, project=self.project_storage,
            snapshot_id=snapshot.manifest.snapshot_id, source_dataset=result, research="local",
            expected_id=local.publication_id)
        shared = json.loads(reopened.manifest)["provenance"]
        self.assertEqual(shared["normalization"], provenance["normalization"])
        self.assertTrue(adapter.matches_preparation(shared, self.plan.to_dict(), local=True, selection=selection))
        shared["normalization"]["members"][member]["width"] = 0
        self.assertFalse(adapter.matches_preparation(shared, self.plan.to_dict(), local=True, selection=selection))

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

    def test_local_preparation_reuses_legacy_publication_without_rewriting(self):
        # Obtain the original plan-bound manifest through the legacy path, then
        # materialize the same committed bytes with a pre-v2 local reservation.
        with patch.object(adapter, "_local_publication", side_effect=lambda *args, **kwargs: None) as capture:
            adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
            destination, scope, provenance, assets = capture.call_args.args
            identifier = p.digest(p.canonical({"scope_id": scope, "provenance": provenance,
                "files": [[name, p.asset_fact(asset)[1]] for name, asset in assets]}))
            # The capture callbacks close when preparation returns; use a
            # second call to publish while its pinned snapshot is still open.
        def legacy(destination, scope, provenance, assets, **kwargs):
            return p.publish(destination, identifier, provenance=provenance, assets=assets, research="local")
        with patch.object(adapter, "_local_publication", side_effect=legacy):
            original = adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
        other = builder.create_training_plan(root=self.storage,
            **intent_values(self.split, family="yolo11", epochs=15))
        reused = adapter.prepare_detection_dataset(other, destination=self.destination, research="local", reuse=True)
        self.assertEqual(original, reused)
        self.assertEqual(json.loads(reused.manifest)["provenance"]["plan"], self.plan.to_dict())
        self.assertEqual(p.diagnose(self.destination)["reservations"], 1)

    def test_local_preparation_shares_compatible_plans_and_preserves_legacy_bytes(self):
        old = adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
        other = builder.create_training_plan(root=self.storage,
            **intent_values(self.split, family="yolo11", epochs=15))
        self.assertNotEqual(other.to_dict(), self.plan.to_dict())
        reused = adapter.prepare_detection_dataset(other, destination=self.destination,
            research="local", reuse=True)
        self.assertEqual(reused, old)
        self.assertEqual(p.diagnose(self.destination)["reservations"], 1)
        self.assertTrue(adapter.matches_preparation(json.loads(old.manifest)["provenance"],
            other.to_dict(), local=True))
        self.assertFalse(adapter.matches_preparation(json.loads(old.manifest)["provenance"],
            other.to_dict(), local=False))

    def test_registered_legacy_evaluation_coexists_with_local_training(self):
        from models.ultralytics.train.execution_adapter import _independent_dataset
        from core.trainer.training_capacity import SMOKE_RECIPE

        baseline_dataset = adapter.prepare_detection_dataset(self.plan, destination=self.destination)
        adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
        baseline = {
            "publication_id": baseline_dataset.publication_id,
            "manifest_sha256": p.digest(baseline_dataset.manifest),
            "recipe_profile": SMOKE_RECIPE,
            "execution_profile": "trusted-local-v1",
        }
        relative = "images/held-out-legacy.png"
        Image.new("RGB", (16, 16), (90, 11, 77)).save(self.dataset / relative)
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        with self.assertRaises(p.PublicationError) as legacy:
            _independent_dataset(self.project_storage, self.plan, baseline, snapshot.manifest.snapshot_id)
        self.assertEqual(legacy.exception.code, "publication_capacity")
        prepared, selection = _independent_dataset(
            self.project_storage, self.plan, baseline, snapshot.manifest.snapshot_id, registered=True,
        )
        self.assertTrue(adapter.matches_preparation(
            json.loads(prepared.manifest)["provenance"], self.plan.to_dict(), selection=selection,
        ))
        reopened = _independent_dataset(
            self.project_storage, self.plan, baseline, snapshot.manifest.snapshot_id,
            expected_id=prepared.publication_id, registered=True,
        )
        self.assertEqual(reopened, (prepared, selection))
        self.assertEqual(p.diagnose(self.destination)["reservations"], 3)

    def test_local_held_out_publication_shared_across_source_plans(self):
        source = adapter.prepare_detection_dataset(self.plan, destination=self.destination, research="local")
        other = builder.create_training_plan(root=self.storage,
            **intent_values(self.split, family="yolo11", epochs=15))
        relative = "images/held-out.png"
        Image.new("RGB", (16, 16), (90, 11, 77)).save(self.dataset / relative)
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        first, selection = adapter.prepare_independent_dataset(self.plan,
            project=self.project_storage, snapshot_id=snapshot.manifest.snapshot_id,
            source_dataset=source, research="local")
        second, other_selection = adapter.prepare_independent_dataset(other,
            project=self.project_storage, snapshot_id=snapshot.manifest.snapshot_id,
            source_dataset=source, research="local")
        self.assertEqual((first, selection), (second, other_selection))
        self.assertEqual(p.diagnose(self.destination)["reservations"], 2)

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

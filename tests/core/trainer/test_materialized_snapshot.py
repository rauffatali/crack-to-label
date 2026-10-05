from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from core.trainer import materialized_snapshot as domain
from core.trainer import paths as storage_paths
from core.trainer.materialized_snapshot import (
    MaterializationError, canonical_json, decode_json, manifest_digest,
    load_materialized_snapshot, verify_snapshot_directory,
)
from core.trainer.output_identity import (
    annotation_semantic_digest, capture_app_output, compute_raw_app_output_identity, raw_identity_digest,
)
from core.trainer.output_inventory import InventoryReadContext
from core.trainer.paths import TrainerPathError, resolve_training_root, validate_training_root
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer import test_snapshot_spec as spec_fixtures


class MaterializedIdentityTests(unittest.TestCase):
    def test_golden_manifest_identity(self):
        case = spec_fixtures.SnapshotSpecTests()
        row = case.row("images/a.png", "a" * 64)
        spec = case.create([row], [row["stable_image_id"]])
        prefix = "m/" + spec.members[0].stable_image_id
        payload = {"spec.json": canonical_json(spec.to_dict()),
                   prefix + "/image.bin": b"image", prefix + "/annotation.json": b"{}"}
        files = [domain.MaterializedFileDescriptor(path, len(encoded), domain.sha256(encoded))
                 for path, encoded in payload.items()]
        member = domain.MaterializedSnapshotMember(spec.members[0].stable_image_id, "images/a.png",
                 "a" * 64, "canonical", "approved_for_training", 1, "b" * 64,
                 prefix + "/image.bin", prefix + "/annotation.json")
        manifest = domain.build_manifest(spec, [member], files)
        self.assertEqual(manifest.snapshot_id,
                         "70ef1d5676c91dc04349b78470dd89df7967cb14ef4d6dc53216605f74951b50")
        self.assertEqual(domain.build_manifest(spec, [member], list(reversed(files))), manifest)


class MaterializedSnapshotTests(SnapshotFixture, unittest.TestCase):
    def persisted(self):
        snapshot = self.materialize()
        return snapshot, snapshot.manifest.to_dict()

    def rewrite(self, snapshot, data, *, payload=False):
        if payload:
            for item in data["files"]:
                encoded = (snapshot.path / item["relative_path"]).read_bytes()
                item["sha256"] = domain.sha256(encoded)
                item["byte_size"] = len(encoded)
            data["payload_byte_count"] = sum(item["byte_size"] for item in data["files"])
        data["snapshot_id"] = data["snapshot_digest"] = manifest_digest(data)
        (snapshot.path / "manifest.json").write_bytes(canonical_json(data))
        return data["snapshot_id"]

    def rejects(self, snapshot, expected_id=None, code="snapshot_corrupt"):
        with self.assertRaises(MaterializationError) as caught:
            verify_snapshot_directory(snapshot.path, expected_id or snapshot.manifest.snapshot_id)
        self.assertEqual(caught.exception.code, code)

    def test_manifest_schema_and_domain(self):
        snapshot = self.materialize()
        self.assertEqual(snapshot.manifest.schema_version, 1)
        self.assertEqual(snapshot.manifest.representation_version, 1)
        self.assertEqual(snapshot.manifest.domain, "trainer_materialized_snapshot_v1")
        self.assertEqual(snapshot.manifest.snapshot_id, snapshot.manifest.snapshot_digest)
        self.assertNotEqual(snapshot.manifest.snapshot_id, self.spec.spec_digest)

    def test_canonical_encoding(self):
        self.assertEqual(canonical_json({"z": [1, 2], "a": "é"}), b'{"a":"\xc3\xa9","z":[1,2]}')
        self.assertEqual(decode_json(canonical_json({"a": 1})), {"a": 1})
        with self.assertRaises(ValueError):
            canonical_json({"number": float("nan")})

    def test_exact_spec_and_aggregates(self):
        snapshot = self.materialize()
        self.assertEqual(json.loads((snapshot.path / "spec.json").read_bytes()), self.spec.to_dict())
        self.assertEqual(snapshot.manifest.summary, self.spec.summary)
        self.assertEqual(snapshot.manifest.payload_file_count, 5)
        self.assertEqual(snapshot.manifest.payload_byte_count,
                         sum((snapshot.path / item.relative_path).stat().st_size for item in snapshot.manifest.files))
        for item in snapshot.manifest.files:
            self.assertEqual(domain.sha256((snapshot.path / item.relative_path).read_bytes()), item.sha256)

    def test_portable_files(self):
        snapshot = self.materialize()
        for path in snapshot.path.rglob("*.json"):
            encoded = path.read_text(encoding="utf-8")
            self.assertNotIn(str(self.dataset), encoded)
            self.assertNotIn(str(self.storage), encoded)
            self.assertNotIn(str(snapshot.path), encoded)

    def test_identity_evidence_parity_box_and_empty(self):
        historical = {
            self.images[0]: ("5ec432e6b218ca4548d77e145c59b849cbe8efff55991aca5bdb9d5779275746",
                             "8da14a173cb161d944d6d853ce70cb5d3ed0ca17d9f357e2076b2ad6ebf6a7d2"),
            self.images[2]: ("92cc40747c2740f965d5b671aa51ddb7158d87bce3f322e56268e6098b542bd2",
                             "dcbcd61accd7eab3d9b630efbf485d5c349de86358f6be2737dae1cda21a97db"),
        }
        for relative, (raw_digest, semantic_digest) in historical.items():
            original = compute_raw_app_output_identity(self.dataset, relative, self.session.labels)
            self.assertEqual(original.raw_identity_digest, raw_digest)
            self.assertEqual(original.annotation_digest, semantic_digest)
            captured = capture_app_output(self.dataset, relative, self.session.labels)
            self.assertEqual(captured.identity, original)
            self.assertEqual(annotation_semantic_digest(captured.semantics), original.annotation_digest)
            self.assertEqual(raw_identity_digest(
                normalized_rel_path=relative, image_sha256=captured.image_sha256,
                annotation_digest=original.annotation_digest, class_map_digest=original.class_map_digest,
                source_layout=original.source_layout,
            ), original.raw_identity_digest)

    def test_released_image_buffer_retains_proof(self):
        context = InventoryReadContext(self.dataset)
        path = self.dataset / self.images[0]
        encoded = context.read_bytes(path)
        context.release_file_bytes(path)
        self.assertIsNone(context._file_bytes[context._key(path)].value)
        context.verify_cached_inputs()
        self.assertEqual(context.read_bytes(path), encoded)

    def test_mask_derived_approved_interpretation(self):
        relative = self.images[0]
        self.annotation_path(relative).unlink()
        path = self.dataset / "output/mask/voc/SegmentationClass/a.png"
        path.parent.mkdir(parents=True)
        xml = self.dataset / "output/bbox/voc/a.xml"
        xml.parent.mkdir(parents=True)
        xml.write_text("<annotation><object><name>crack</name><bndbox>"
                       "<xmin>1</xmin><ymin>1</ymin><xmax>14</xmax><ymax>14</ymax>"
                       "</bndbox></object><segmented>1</segmented></annotation>", encoding="utf-8")
        mask = Image.new("L", (16, 16), 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle((1, 1, 14, 14), fill=1)
        draw.rectangle((5, 5, 10, 10), fill=0)
        mask.save(path)
        captured = capture_app_output(self.dataset, relative, self.session.labels)
        self.assertEqual(captured.identity, compute_raw_app_output_identity(self.dataset, relative, self.session.labels))
        self.assertTrue(captured.semantics["polygons"])
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        persisted = json.loads((snapshot.path / snapshot.manifest.members[0].annotation_path).read_bytes())
        self.assertEqual(persisted["semantics"], captured.semantics)
        self.assertEqual(persisted["coordinate_frame"], "exif_transposed_pixels")

    def test_exif_geometry(self):
        relative = "images/oriented.jpg"
        path = self.dataset / relative
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (12, 20), "white").save(path, exif=exif)
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        evidence = capture_app_output(self.dataset, relative, self.session.labels)
        self.assertEqual(evidence.identity.raw_identity_digest,
                         "e14aa992af13b6ad23f516f17c356eca2f1c0ee7ffb061581191d798032cf5f7")
        self.assertEqual(evidence.identity.annotation_digest,
                         "e0db3242ae7a15325cedcd8bde39af65eb26c22b35bb3fca8759cbc2bc20085c")
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        image = json.loads((snapshot.path / snapshot.manifest.members[0].annotation_path).read_bytes())["image"]
        self.assertEqual(image, {"encoded_format": "JPEG", "raw_width": 12, "raw_height": 20,
                                 "width": 20, "height": 12, "exif_orientation": 6})

    def coco(self):
        relative = self.images[0]
        self.annotation_path(relative).unlink()
        path = self.dataset / "output/instance/coco/annotations.json"
        path.parent.mkdir(parents=True)
        rings = [[1, 1, 5, 1, 5, 5, 1, 5], [8, 1, 12, 1, 12, 5, 8, 5]]
        document = {"images": [{"id": 1, "file_name": relative}],
                    "categories": [{"id": 1, "name": "crack"}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                                     "segmentation": rings, "iscrowd": 0, "area": 32}]}
        path.write_text(json.dumps(document), encoding="utf-8")
        return relative, rings

    def test_coco_polygons_grouping_parity(self):
        relative, _ = self.coco()
        original = compute_raw_app_output_identity(self.dataset, relative, self.session.labels)
        captured = capture_app_output(self.dataset, relative, self.session.labels)
        self.assertEqual(captured.identity.raw_identity_digest,
                         "11e3a47f84b48365bda4d0575b6169e8562a71d24b68d7881c7ab58bdee22721")
        self.assertEqual(captured.identity.annotation_digest,
                         "4ffc4ba73fbd2dbc692188c69b2ac31cf5e7e75ade61e7c2040f0e2075b1d7b3")
        self.assertEqual(captured.identity, original)
        self.assertEqual(len(captured.semantics["coco_instance_groups"]), 1)
        self.assertEqual(len(captured.semantics["coco_instance_groups"][0]["rings"]), 2)
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        self.assertEqual(snapshot.manifest.members[0].annotation_count,
                         len(captured.semantics["boxes"]) + len(captured.semantics["polygons"]))

    def test_stable_instance_and_provenance(self):
        relative, rings = self.coco()
        records = []
        for ring in rings:
            records.append({"image_id": relative, "annotation_format": "polygon",
                            "canonical_label": "crack", "instance_id": 7,
                            "geometry": {"polygon": [ring[i:i + 2] for i in range(0, len(ring), 2)]},
                            "needs_review": False, "review_status": "reviewed",
                            "provenance": {"origin": "manual", "human_modified": True}})
        (self.dataset / "output/METADATA.json").write_text(json.dumps({"annotations": records}), encoding="utf-8")
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        value = json.loads((snapshot.path / snapshot.manifest.members[0].annotation_path).read_bytes())
        self.assertEqual([item["instance_id"] for item in value["semantics"]["polygons"]], [7, 7])
        self.assertTrue(all(item["provenance"]["human_modified"] for item in value["semantics"]["polygons"]))

    def test_legacy_source_layout_parity_and_normalized_representation(self):
        relative = "images/train/legacy.png"
        path = self.dataset / relative
        path.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(path)
        self.session.images.append(relative)
        legacy = self.dataset / "train/output/bbox/yolo/legacy.txt"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        captured = capture_app_output(self.dataset, relative, self.session.labels)
        self.assertEqual(captured.identity.source_layout, "legacy")
        self.assertEqual(captured.identity.raw_identity_digest,
                         "4a4178331b87011bbb7a742d9bd7cb3e17bd8302840602e5df46868ae4d9661e")
        self.assertEqual(captured.identity, compute_raw_app_output_identity(self.dataset, relative, self.session.labels))
        self.approve(relative)
        snapshot = self.materialize(self.make_spec([relative]))
        self.assertEqual(snapshot.manifest.members[0].source_layout, "legacy")
        self.assertTrue(snapshot.manifest.members[0].annotation_path.endswith("/annotation.json"))

    def test_unknown_manifest_version(self):
        snapshot, data = self.persisted()
        data["schema_version"] = 2
        self.rejects(snapshot, self.rewrite(snapshot, data), "unsupported_materialization_schema")

    def test_unknown_annotation_version(self):
        snapshot, data = self.persisted()
        path = snapshot.path / snapshot.manifest.members[0].annotation_path
        annotation = json.loads(path.read_bytes())
        annotation["schema_version"] = 2
        path.write_bytes(canonical_json(annotation))
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True), "unsupported_materialization_schema")

    def test_duplicate_json_key(self):
        snapshot, _ = self.persisted()
        (snapshot.path / "manifest.json").write_bytes(b'{"schema_version":1,"schema_version":1}')
        self.rejects(snapshot)

    def test_duplicate_spec_json_key(self):
        snapshot, data = self.persisted()
        encoded = (snapshot.path / "spec.json").read_bytes()
        (snapshot.path / "spec.json").write_bytes(b'{"schema_version":1,' + encoded[1:])
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True))

    def test_noncanonical_json(self):
        snapshot, data = self.persisted()
        (snapshot.path / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.rejects(snapshot)

    def test_missing_manifest(self):
        snapshot = self.materialize()
        (snapshot.path / "manifest.json").unlink()
        self.rejects(snapshot)

    def test_missing_image(self):
        snapshot = self.materialize()
        (snapshot.path / snapshot.manifest.members[0].image_path).unlink()
        self.rejects(snapshot)

    def test_missing_annotation_not_implicit_empty(self):
        snapshot = self.materialize(self.make_spec(self.images[2:]))
        (snapshot.path / snapshot.manifest.members[0].annotation_path).unlink()
        self.rejects(snapshot)

    def test_extra_file_including_integrity_basename(self):
        snapshot = self.materialize()
        (snapshot.path / "m/integrity.json").write_bytes(b"unexpected")
        self.rejects(snapshot)

    def test_extra_directory(self):
        snapshot = self.materialize()
        (snapshot.path / "unexpected").mkdir()
        self.rejects(snapshot)

    def test_corrupt_image_bytes(self):
        snapshot = self.materialize()
        (snapshot.path / snapshot.manifest.members[0].image_path).write_bytes(b"bad")
        self.rejects(snapshot)

    def test_duplicate_descriptor(self):
        snapshot, data = self.persisted()
        data["files"].append(dict(data["files"][0]))
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_snapshot_digest_mismatch(self):
        snapshot, data = self.persisted()
        data["snapshot_digest"] = "0" * 64
        (snapshot.path / "manifest.json").write_bytes(canonical_json(data))
        self.rejects(snapshot)

    def test_embedded_spec_digest_mismatch(self):
        snapshot, data = self.persisted()
        path = snapshot.path / "spec.json"
        value = json.loads(path.read_bytes())
        value["spec_id"] = value["spec_digest"] = "0" * 64
        path.write_bytes(canonical_json(value))
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True))

    def test_embedded_spec_value_encoding_mismatch(self):
        snapshot, data = self.persisted()
        path = snapshot.path / "spec.json"
        value = json.loads(path.read_bytes())
        value["app_version"] = None
        path.write_bytes(canonical_json(value))
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True))

    def test_file_size_mismatch(self):
        snapshot, data = self.persisted()
        data["files"][0]["byte_size"] += 1
        data["payload_byte_count"] += 1
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_summary_mismatch(self):
        snapshot, data = self.persisted()
        data["summary"]["member_count"] += 1
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_payload_count_mismatch(self):
        snapshot, data = self.persisted()
        data["payload_file_count"] += 1
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_payload_bytes_mismatch(self):
        snapshot, data = self.persisted()
        data["payload_byte_count"] += 1
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_member_order_mismatch(self):
        snapshot, data = self.persisted()
        data["members"].reverse()
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_class_map_digest_mismatch(self):
        snapshot, data = self.persisted()
        data["class_map_digest"] = "0" * 64
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_class_reference_mismatch(self):
        snapshot, data = self.persisted()
        path = snapshot.path / snapshot.manifest.members[0].annotation_path
        value = json.loads(path.read_bytes())
        value["class_ids"]["boxes"][0] = 99
        path.write_bytes(canonical_json(value))
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True))

    def test_raw_recomposition_mismatch(self):
        snapshot, data = self.persisted()
        member = data["members"][0]
        member["source_layout"] = "legacy"
        self.rejects(snapshot, self.rewrite(snapshot, data))

    def test_image_geometry_mismatch(self):
        snapshot, data = self.persisted()
        path = snapshot.path / snapshot.manifest.members[0].annotation_path
        value = json.loads(path.read_bytes())
        value["image"]["width"] += 1
        path.write_bytes(canonical_json(value))
        self.rejects(snapshot, self.rewrite(snapshot, data, payload=True))

    def test_unsafe_entry_mocked_reparse(self):
        snapshot = self.materialize()
        original = Path.lstat
        target = snapshot.path / snapshot.manifest.members[0].image_path
        def inspect(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path == target:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info
        with patch.object(Path, "lstat", inspect):
            self.rejects(snapshot)

    def test_inspection_failure(self):
        snapshot = self.materialize()
        with patch.object(Path, "lstat", side_effect=PermissionError("injected")):
            self.rejects(snapshot)

    def test_invalid_id(self):
        for value in ("../escape", "A" * 64, "0" * 63, "C:/escape", "\\\\host\\share"):
            with self.assertRaises(MaterializationError) as caught:
                load_materialized_snapshot(self.storage, value)
            self.assertEqual(caught.exception.code, "unsafe_path")

    def test_unknown_id(self):
        with self.assertRaises(MaterializationError) as caught:
            load_materialized_snapshot(self.storage, "0" * 64)
        self.assertEqual(caught.exception.code, "snapshot_not_found")

    def test_root_environment_and_no_creation(self):
        with patch.dict(os.environ, {"CRACK_TO_LABEL_TRAINING_ROOT": str(self.storage)}):
            self.assertEqual(resolve_training_root(), self.storage)
        self.assertFalse(self.storage.exists())

    def test_user_data_root_precedence(self):
        environment = {"LOCALAPPDATA": str(self.workspace), "XDG_DATA_HOME": str(self.workspace)}
        with patch.dict(os.environ, environment):
            with patch.dict(os.environ):
                os.environ.pop("CRACK_TO_LABEL_TRAINING_ROOT", None)
                with patch("core.trainer.paths.sys.platform", "win32"):
                    self.assertEqual(resolve_training_root(), self.workspace / "crack-to-label/training")
                with patch("core.trainer.paths.sys.platform", "linux"):
                    self.assertEqual(resolve_training_root(), self.workspace / "crack-to-label/training")
                with patch("core.trainer.paths.sys.platform", "darwin"), patch.object(Path, "home", return_value=self.workspace):
                    self.assertEqual(resolve_training_root(), self.workspace / "Library/Application Support/crack-to-label/training")

    def test_root_rejections(self):
        for root in ("relative", self.dataset / "training", self.workspace / "CON",
                     self.workspace / "trailing.", self.workspace / "trailing ",
                     self.workspace / ".crack_to_label_training", "\\\\host\\share\\training"):
            with self.assertRaises(TrainerPathError):
                validate_training_root(root, dataset_root=self.dataset)

    def test_manifest_mutation_during_load(self):
        snapshot = self.materialize()
        original = domain._read_file
        def read(path):
            encoded = original(path)
            if path.name == "annotation.json":
                (snapshot.path / "manifest.json").write_bytes(b"changed")
            return encoded
        with patch.object(domain, "_read_file", side_effect=read):
            self.rejects(snapshot)

    def earlier_payload_mutation(self, load):
        snapshot = self.materialize()
        trigger = snapshot.path / snapshot.manifest.members[1].annotation_path
        earlier = snapshot.manifest.members[0]
        for relative in (earlier.image_path, earlier.annotation_path, "spec.json"):
            with self.subTest(payload=relative):
                target = snapshot.path / relative
                original_bytes = target.read_bytes()
                original_info = target.stat()
                original_read = domain._read_file
                read_earlier = mutated = False

                def read(path):
                    nonlocal read_earlier, mutated
                    encoded = original_read(path)
                    if path == target:
                        read_earlier = True
                    if path == trigger and not mutated:
                        self.assertTrue(read_earlier)
                        changed = original_bytes[:-1] + bytes([original_bytes[-1] ^ 1])
                        target.write_bytes(changed)
                        os.utime(target, ns=(original_info.st_atime_ns, original_info.st_mtime_ns))
                        self.assertEqual(target.stat().st_size, original_info.st_size)
                        self.assertEqual(target.stat().st_mtime_ns, original_info.st_mtime_ns)
                        mutated = True
                    return encoded

                try:
                    with patch.object(domain, "_read_file", side_effect=read):
                        with self.assertRaises(MaterializationError) as caught:
                            load(snapshot)
                    self.assertEqual(caught.exception.code, "snapshot_corrupt")
                    self.assertTrue(mutated)
                finally:
                    target.write_bytes(original_bytes)

    def test_earlier_payload_mutation_during_directory_verification(self):
        self.earlier_payload_mutation(
            lambda snapshot: verify_snapshot_directory(snapshot.path, snapshot.manifest.snapshot_id))

    def test_earlier_payload_mutation_during_load(self):
        self.earlier_payload_mutation(
            lambda snapshot: load_materialized_snapshot(self.storage, snapshot.manifest.snapshot_id))

    def test_protected_component_spelling_before_inspection(self):
        for name in (".crack_to_label_training", ".CRACK_TO_LABEL_TRAINING", ".Crack_To_Label_Training"):
            for suffix in ((), ("child",)):
                candidate = self.workspace.joinpath(name, *suffix)
                with self.subTest(name=name, suffix=suffix):
                    if os.name == "nt" or name == ".crack_to_label_training":
                        with patch.object(storage_paths, "inspect_path") as inspect, \
                             patch.object(storage_paths.os.path, "realpath") as canonicalize:
                            with self.assertRaises(TrainerPathError):
                                validate_training_root(candidate)
                            inspect.assert_not_called()
                            canonicalize.assert_not_called()
                    else:
                        self.assertEqual(validate_training_root(candidate), candidate)
                        self.assertFalse(candidate.exists())

    def test_root_containment_and_unrelated_nonexistent_root(self):
        candidates = [self.dataset, self.dataset / "not-created/training"]
        if os.name == "nt":
            candidates.extend((Path(str(self.dataset).upper()) / "training",
                               Path(str(self.dataset).replace("\\", "/")) / "training"))
        for candidate in candidates:
            with self.subTest(candidate=candidate):
                with self.assertRaises(TrainerPathError):
                    validate_training_root(candidate, dataset_root=self.dataset)
        self.assertEqual(validate_training_root(self.storage / "nested", dataset_root=self.dataset),
                         self.storage / "nested")
        self.assertFalse(self.storage.exists())
        self.assertFalse((self.dataset / "not-created").exists())

    def test_root_containment_uses_canonical_existing_ancestor(self):
        alias = self.workspace / "physical-alias"
        alias.mkdir()
        original = storage_paths.os.path.realpath
        physical_dataset = original(self.dataset, strict=True)

        def canonicalize(path, *, strict=False):
            return physical_dataset if Path(path) == alias else original(path, strict=strict)

        with patch.object(storage_paths.os.path, "realpath", side_effect=canonicalize):
            for candidate in (alias, alias / "pending/training"):
                with self.subTest(candidate=candidate):
                    with self.assertRaises(TrainerPathError):
                        validate_training_root(candidate, dataset_root=self.dataset)
        self.assertFalse((alias / "pending").exists())

    def test_root_canonicalization_requires_safe_inspection(self):
        with patch.object(Path, "lstat", side_effect=PermissionError("injected")), \
             patch.object(storage_paths.os.path, "realpath") as canonicalize:
            with self.assertRaises(TrainerPathError):
                validate_training_root(self.storage)
            canonicalize.assert_not_called()
        original = Path.lstat

        def inspect(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if path == self.workspace:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info

        with patch.object(Path, "lstat", inspect), \
             patch.object(storage_paths.os.path, "realpath") as canonicalize:
            with self.assertRaises(TrainerPathError):
                validate_training_root(self.storage)
            canonicalize.assert_not_called()

    def test_root_canonicalization_failure_is_closed(self):
        with patch.object(storage_paths.os.path, "realpath", side_effect=OSError("injected")):
            with self.assertRaises(TrainerPathError):
                validate_training_root(self.storage)
        with patch.object(storage_paths, "inspect_path", return_value=None), \
             patch.object(storage_paths.os.path, "realpath") as canonicalize:
            with self.assertRaises(TrainerPathError):
                validate_training_root(self.storage)
            canonicalize.assert_not_called()
        self.assertFalse(self.storage.exists())

    def test_windows_short_name_dataset_containment(self):
        if os.name != "nt":
            self.skipTest("Windows 8.3 short-name capability is unavailable.")
        import ctypes
        from ctypes import wintypes

        dataset = self.workspace / "Dataset With Long Components"
        candidate = dataset / "Candidate With Long Components"
        candidate.mkdir(parents=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        get_short = kernel.GetShortPathNameW
        get_short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_short.restype = wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        length = get_short(str(candidate), buffer, len(buffer))
        if not length or length >= len(buffer):
            self.skipTest("GetShortPathNameW cannot expose a short-name alias.")
        short = Path(buffer.value)
        if os.path.normcase(str(short)) == os.path.normcase(str(candidate)):
            self.skipTest("The temporary filesystem does not expose an 8.3 alias.")
        self.assertTrue(candidate.samefile(short))
        for root, active in ((short, dataset), (short / "pending/training", dataset),
                             (candidate, short.parent), (short.parent, dataset)):
            with self.subTest(root=root, dataset=active):
                with self.assertRaises(TrainerPathError):
                    validate_training_root(root, dataset_root=active)
        self.assertFalse((candidate / "pending").exists())

    def test_long_nested_local_root(self):
        self.storage = self.workspace / ("nested" * 5) / ("local" * 5)
        self.assertTrue(self.materialize().response()["verified"])

    def test_mixed_source_separators(self):
        self.session.images = [path.replace("/", "\\") for path in self.session.images]
        self.assertTrue(self.materialize().response()["verified"])

    @unittest.skipUnless(os.name == "nt", "Windows case aliases require a case-insensitive filesystem.")
    def test_windows_case_alias(self):
        self.session.images.append("IMAGES/A.PNG")
        self.assert_error("unsafe_path")

    @unittest.skipUnless(os.name == "nt", "Windows filename alias semantics.")
    def test_windows_trailing_and_reserved_source_aliases(self):
        for relative in ("images/a.png.", "images/a.png ", "images/.. /outside.png", "images/CON"):
            self.session.images = [*self.images, relative]
            self.assert_error("unsafe_path")
        self.assertFalse(self.storage.exists())

    @unittest.skipUnless(os.name == "nt", "Windows handle sharing semantics.")
    def test_windows_open_directory_handle_prevents_publication(self):
        import ctypes
        from ctypes import wintypes
        from core.trainer import materialization as engine

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        original = os.rename
        def rename(source, target):
            handle = create(str(source), 0x80000000, 3, None, 3, 0x02000000, None)
            self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
            try:
                original(source, target)
            finally:
                close(handle)
        with patch.object(engine.os, "rename", side_effect=rename):
            self.assert_error("snapshot_write_failed")


if __name__ == "__main__":
    unittest.main()

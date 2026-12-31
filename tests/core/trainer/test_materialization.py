from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from core.io.utils import resolve_dataset_export_dir

from core.trainer import materialization as engine
from core.trainer import output_identity as identity
from core.trainer.materialization import materialize_snapshot
from core.trainer.materialized_snapshot import MaterializationError, load_materialized_snapshot
from core.trainer.output_inventory import build_inventory
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING, CONFIRMED_EMPTY, AppOutputLifecycle, approval_manifest_path,
)
from core.trainer.snapshot_spec import create_snapshot_spec


class SnapshotFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-snapshot-")
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name).resolve()
        self.dataset = self.workspace / "data"
        self.storage = self.workspace / "training"
        self.images = ["images/a.png", "images/b.png", "images/empty.png"]
        for index, relative in enumerate(self.images):
            path = self.dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (10 + index, 20, 30)).save(path)
            self.write_annotation(relative, "" if "empty" in relative else "0 0.5 0.5 0.25 0.25\n")
        self.session = SimpleNamespace(
            dataset_path=self.dataset, images=list(self.images), labels=["crack"],
            app_state=object(), _lock=threading.RLock(), can_start_training=False,
        )
        self.lifecycle = AppOutputLifecycle(self.dataset, self.session.labels)
        for relative in self.images:
            self.approve(relative, CONFIRMED_EMPTY if "empty" in relative else APPROVED_FOR_TRAINING)
        self.spec = self.make_spec(self.images[:2])

    def annotation_path(self, relative):
        output = Path(resolve_dataset_export_dir(str(self.dataset), relative, "output", use_split_dirs=True))
        return output / "bbox" / "yolo" / (Path(relative).stem + ".txt")

    def write_annotation(self, relative, text):
        path = self.annotation_path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def approve(self, relative, state=APPROVED_FOR_TRAINING):
        identity = self.lifecycle.current_identity(relative).raw_identity_digest
        self.lifecycle.adopt(relative, expected_raw_identity=identity)
        self.lifecycle.approve(relative, expected_raw_identity=identity, state=state)

    def revoke(self):
        member = self.spec.members[0]
        self.lifecycle.revoke(member.normalized_rel_path, expected_raw_identity=member.current_raw_identity)

    def make_spec(self, relatives):
        inventory = build_inventory(self.session)
        selected = [row["stable_image_id"] for row in inventory.items if row["normalized_rel_path"] in relatives]
        return create_snapshot_spec(self.session, inventory_token=inventory.inventory_token,
                                    stable_image_ids=selected, created_at="2026-10-05T00:00:00Z")

    def materialize(self, spec=None, **kwargs):
        return materialize_snapshot(self.session, spec or self.spec, root=self.storage, **kwargs)

    def use_project_storage(self):
        from core.trainer.paths import prepare_training_project, resolve_training_root
        environment = patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.workspace / "app")})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("CRACK_TO_LABEL_TRAINING_ROOT", None)
        self.project_storage = prepare_training_project(self.dataset)
        self.storage = resolve_training_root(project=self.project_storage)

    def assert_error(self, code, action=None):
        with self.assertRaises(MaterializationError) as caught:
            (action or self.materialize)()
        self.assertEqual(caught.exception.code, code)
        base = self.storage / "snapshots" / "v1"
        if base.exists():
            self.assertEqual([p for p in base.iterdir() if p.name != ".staging"], [])
        return caught.exception

    def mutate_approval(self, transform):
        path = approval_manifest_path(self.dataset, self.images[0])
        payload = json.loads(path.read_text(encoding="utf-8"))
        transform(payload)
        path.write_text(json.dumps(payload), encoding="utf-8")


class MaterializationTests(SnapshotFixture, unittest.TestCase):
    def test_one_member(self):
        snapshot = self.materialize(self.make_spec(self.images[:1]))
        self.assertEqual(snapshot.spec.summary.member_count, 1)
        self.assertFalse(snapshot.reused)

    def test_only_selected_members_are_content_validated(self):
        spec = self.make_spec(self.images[:1])
        with patch.object(identity, "_compute_raw_app_output_identity",
                          wraps=identity._compute_raw_app_output_identity) as compute:
            self.materialize(spec)
        self.assertEqual({call.args[1] for call in compute.call_args_list}, {self.images[0]})

    def test_snapshot_parses_each_member_once_per_fresh_capture(self):
        with patch.object(identity, "_compute_raw_app_output_identity",
                          wraps=identity._compute_raw_app_output_identity) as compute:
            snapshot = self.materialize()
        self.assertEqual(len(snapshot.manifest.members), 2)
        # Both the initial capture and the independent final capture are
        # required, but checking approval must not decode the same image again.
        self.assertEqual(compute.call_count, 4)

    def test_combined_held_out_freeze_reuses_initial_spec_capture(self):
        from core.trainer.held_out import read_candidates
        from core.trainer.output_inventory import capture_session_binding
        paths = ["test/images/one.png", "test/images/two.png"]
        for index, relative in enumerate(paths):
            path = self.dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (90, index, 10)).save(path)
            self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
            self.session.images.append(relative)
            self.approve(relative)
        binding = capture_session_binding(self.session)
        rows = read_candidates(self.session, binding)["items"]
        members = [{key: row[key] for key in ("stable_image_id", "current_raw_identity", "approval_state")}
                   for row in rows]
        with patch.object(identity, "_compute_raw_app_output_identity",
                          wraps=identity._compute_raw_app_output_identity) as compute:
            snapshot = engine.materialize_held_out_selection(self.session, dataset_binding=binding.binding,
                members=members, root=self.storage)
        self.assertEqual(compute.call_count, 4)
        self.assertEqual({m.normalized_source_path for m in snapshot.manifest.members}, set(paths))
        self.assertEqual(load_materialized_snapshot(self.storage, snapshot.manifest.snapshot_id), snapshot)
        training = self.spec.members[0]
        with self.assertRaises(MaterializationError):
            engine.materialize_held_out_selection(self.session, dataset_binding=binding.binding,
                members=[{"stable_image_id": training.stable_image_id,
                          "current_raw_identity": training.current_raw_identity,
                          "approval_state": training.approval_state}], root=self.storage)

    def test_multi_member_and_physical_copy(self):
        snapshot = self.materialize()
        for member in snapshot.manifest.members:
            source = self.dataset / member.normalized_source_path
            copied = snapshot.path / member.image_path
            self.assertEqual(source.read_bytes(), copied.read_bytes())
            self.assertNotEqual(source.stat().st_ino, copied.stat().st_ino)
        self.assertEqual(load_materialized_snapshot(self.storage, snapshot.manifest.snapshot_id), snapshot)

    def test_confirmed_empty(self):
        snapshot = self.materialize(self.make_spec(self.images[2:]))
        member = snapshot.manifest.members[0]
        annotation = json.loads((snapshot.path / member.annotation_path).read_bytes())
        self.assertEqual(annotation["semantics"], {"boxes": [], "polygons": []})
        self.assertEqual(annotation["class_ids"], {"boxes": [], "polygons": []})
        self.assertEqual(member.approval_state, CONFIRMED_EMPTY)
        self.assertEqual(snapshot.manifest.summary.confirmed_empty_count, 1)

    def test_deterministic_reuse(self):
        first, second = self.materialize(), self.materialize()
        self.assertEqual(first.manifest, second.manifest)
        self.assertTrue(second.reused)

    def test_descriptive_timestamp_changes_realization(self):
        first = self.materialize()
        second = self.materialize(replace(self.spec, created_at="2027-01-01T00:00:00+00:00"))
        self.assertEqual(first.spec.spec_digest, second.spec.spec_digest)
        self.assertNotEqual(first.manifest.snapshot_id, second.manifest.snapshot_id)

    def test_descriptive_app_version_changes_realization(self):
        first = self.materialize()
        second = self.materialize(replace(self.spec, app_version="descriptive"))
        self.assertEqual(first.spec.spec_digest, second.spec.spec_digest)
        self.assertNotEqual(first.manifest.snapshot_id, second.manifest.snapshot_id)

    def test_reuse_requires_current_approval(self):
        snapshot = self.materialize()
        self.revoke()
        with self.assertRaises(MaterializationError) as caught:
            self.materialize()
        self.assertEqual(caught.exception.code, "approval_changed")
        self.assertTrue(snapshot.path.exists())

    def test_same_path_restart(self):
        self.session.app_state = object()
        self.assertTrue(self.materialize().response()["verified"])

    def test_image_changed_before_staging(self):
        Image.new("RGB", (16, 16), "red").save(self.dataset / self.images[0])
        self.assert_error("source_changed")
        self.assertFalse(self.storage.exists())

    def test_annotation_changed_before_staging(self):
        self.write_annotation(self.images[0], "0 0.5 0.5 0.5 0.5\n")
        self.assert_error("source_changed")

    def test_approval_revoked_before_staging(self):
        self.revoke()
        self.assert_error("approval_changed")

    def test_approval_state_changed(self):
        def change(payload):
            for record in payload["approvals"].values():
                record["state"] = CONFIRMED_EMPTY
        self.mutate_approval(change)
        self.assert_error("approval_changed")

    def test_class_map_changed(self):
        self.session.labels.append("pothole")
        self.assert_error("class_map_changed")

    def test_member_missing(self):
        (self.dataset / self.images[0]).unlink()
        self.assert_error("source_member_missing")

    def test_member_no_longer_active(self):
        self.session.images.remove(self.images[0])
        self.assert_error("source_member_missing")

    def test_no_dataset(self):
        self.session.dataset_path = None
        self.assert_error("no_dataset")

    def test_hardlink_alias(self):
        alias = self.dataset / "images/alias.png"
        os.link(self.dataset / self.images[0], alias)
        self.session.images.append("images/alias.png")
        self.assert_error("unsafe_path")

    def test_source_symlink(self):
        source = self.dataset / self.images[0]
        source.unlink()
        with patch("core.trainer.output_identity._is_reparse_info", return_value=True):
            self.assert_error("unsafe_path")

    def during_copy(self, mutation, code):
        original = engine._copy_image
        changed = False
        def copy(*args):
            nonlocal changed
            original(*args)
            if not changed:
                changed = True
                mutation()
        with patch.object(engine, "_copy_image", side_effect=copy):
            self.assert_error(code)
        self.assertEqual(list((self.storage / "snapshots/v1/.staging").iterdir()), [])

    def test_source_mutation_during_copy(self):
        self.during_copy(lambda: Image.new("RGB", (16, 16), "blue").save(self.dataset / self.images[0]),
                         "source_changed")

    def test_same_size_same_mtime_mutation(self):
        path = self.annotation_path(self.images[0])
        def mutate():
            before = path.stat()
            encoded = path.read_bytes().replace(b"0.25", b"0.50")
            self.assertEqual(len(encoded), before.st_size)
            path.write_bytes(encoded)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.during_copy(mutate, "source_changed")

    def test_approval_revocation_during_copy(self):
        self.during_copy(self.revoke, "approval_changed")

    def test_class_map_mutation_during_copy(self):
        self.during_copy(lambda: self.session.labels.append("pothole"), "class_map_changed")

    def test_session_replacement_during_copy(self):
        self.during_copy(lambda: setattr(self.session, "app_state", object()), "dataset_changed")

    def test_competing_layout_during_copy(self):
        relative = "images/train/a.png"
        image = self.dataset / relative
        image.parent.mkdir(parents=True)
        image.write_bytes((self.dataset / self.images[0]).read_bytes())
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        self.spec = self.make_spec([relative])
        def mutate():
            path = self.dataset / "train/output/bbox/yolo/a.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        self.during_copy(mutate, "source_changed")

    def write_failure(self, target):
        original = engine._write_file
        def write(path, value):
            if path.name == target:
                raise OSError("injected")
            original(path, value)
        with patch.object(engine, "_write_file", side_effect=write):
            self.assert_error("snapshot_write_failed")

    def test_annotation_write_failure(self):
        self.write_failure("annotation.json")

    def test_spec_write_failure(self):
        self.write_failure("spec.json")

    def test_manifest_write_failure(self):
        self.write_failure("manifest.json")

    def test_copy_failure_member_two(self):
        original = engine._copy_image
        def copy(binding, member, evidence, destination):
            if member.normalized_rel_path == self.images[1]:
                raise OSError("injected")
            original(binding, member, evidence, destination)
        with patch.object(engine, "_copy_image", side_effect=copy):
            self.assert_error("snapshot_write_failed")

    def test_deep_verification_failure(self):
        with patch.object(engine, "verify_snapshot_directory", side_effect=MaterializationError("snapshot_corrupt", "injected")):
            self.assert_error("snapshot_verification_failed")

    def test_rename_failure(self):
        with patch.object(engine.os, "rename", side_effect=PermissionError("injected")):
            self.assert_error("snapshot_write_failed")

    @unittest.skipUnless(os.name == "nt", "Windows directory sharing semantics")
    def test_windows_snapshot_publication_recovers_after_descendant_handle_closes(self):
        original = os.rename
        refused = []

        def contend(stage, final):
            if not refused:
                with next(stage.glob("m/*/image.bin")).open("rb"):
                    try:
                        original(stage, final)
                    except PermissionError as exc:
                        refused.append(exc.winerror)
                        self.assertFalse(final.exists())
                        raise
                    self.fail("Expected the open descendant to block directory rename.")
            original(stage, final)

        with patch.object(engine.os, "rename", side_effect=contend):
            snapshot = self.materialize()
        self.assertEqual(len(refused), 1)
        self.assertIn(refused[0], {5, 32, 33})
        self.assertEqual(load_materialized_snapshot(self.storage, snapshot.manifest.snapshot_id), snapshot)
        self.assertTrue(self.materialize().reused)

    @unittest.skipUnless(os.name == "nt", "Windows directory sharing semantics")
    def test_persistent_windows_rename_refusal_leaves_no_final_and_can_retry(self):
        error = PermissionError(13, "persistent denial", None, 5)
        with patch.object(engine.os, "rename", side_effect=error) as rename:
            self.assert_error("snapshot_write_failed")
        self.assertGreater(rename.call_count, 1)
        self.assertLessEqual(rename.call_count, 5)
        self.assertEqual(list((self.storage / "snapshots/v1/.staging").iterdir()), [])
        self.assertFalse(self.materialize().reused)

    def test_snapshot_rename_os_error_is_logged_but_public_message_is_safe(self):
        with patch.object(engine.os, "rename", side_effect=PermissionError("synthetic-publication-diagnostic")), self.assertLogs(
                "core.storage.ownership",level="WARNING") as logged:
            error=self.assert_error("snapshot_write_failed")
        self.assertIn("synthetic-publication-diagnostic"," ".join(logged.output))
        self.assertNotIn("synthetic-publication-diagnostic",str(error))


    def test_corrupt_existing_is_not_overwritten(self):
        snapshot = self.materialize()
        path = snapshot.path / "spec.json"
        path.write_bytes(b"corrupt")
        with self.assertRaises(MaterializationError) as caught:
            self.materialize()
        self.assertEqual(caught.exception.code, "snapshot_conflict")
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_warm_metadata_does_not_authorize_a_changed_sealed_image(self):
        snapshot = self.materialize()
        identifier = snapshot.manifest.snapshot_id
        load_materialized_snapshot(self.storage, identifier)
        path = snapshot.path / snapshot.manifest.members[0].image_path
        original = path.stat()
        payload = bytearray(path.read_bytes())
        payload[len(payload) // 2] ^= 1
        path.write_bytes(payload)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))

        with self.assertRaises(MaterializationError) as caught:
            load_materialized_snapshot(self.storage, identifier)
        self.assertEqual(caught.exception.code, "snapshot_corrupt")

    def test_conflicting_empty_directory(self):
        original = engine._verify_produced
        def verify(path, snapshot_id):
            result = original(path, snapshot_id)
            (self.storage / "snapshots/v1" / snapshot_id).mkdir()
            return result
        with patch.object(engine, "_verify_produced", side_effect=verify):
            with self.assertRaises(MaterializationError) as caught:
                self.materialize()
        self.assertEqual(caught.exception.code, "snapshot_conflict")

    def test_conflicting_file(self):
        original = engine._verify_produced
        def verify(path, snapshot_id):
            result = original(path, snapshot_id)
            (self.storage / "snapshots/v1" / snapshot_id).write_bytes(b"occupied")
            return result
        with patch.object(engine, "_verify_produced", side_effect=verify):
            with self.assertRaises(MaterializationError) as caught:
                self.materialize()
        self.assertEqual(caught.exception.code, "snapshot_conflict")

    def test_historical_staging_untouched(self):
        historical = self.storage / "snapshots/v1/.staging/old"
        historical.mkdir(parents=True)
        marker = historical / "marker"
        marker.write_bytes(b"preserve")
        with patch.object(engine.os, "rename", side_effect=OSError("injected")):
            self.assert_error("snapshot_write_failed")
        self.assertEqual(marker.read_bytes(), b"preserve")
        self.assertEqual(list(historical.parent.iterdir()), [historical])

    def test_interrupted_stage_is_not_a_snapshot(self):
        stage = self.storage / "snapshots/v1/.staging/interrupted"
        stage.mkdir(parents=True)
        with self.assertRaises(MaterializationError) as caught:
            load_materialized_snapshot(self.storage, "0" * 64)
        self.assertEqual(caught.exception.code, "snapshot_not_found")
        self.assertTrue(stage.exists())

    def test_final_guard_only_after_copy(self):
        events = []
        original = engine._copy_image
        def copy(*args):
            events.append("copy")
            original(*args)
        @contextmanager
        def guard(_):
            events.append("guard")
            yield
        with patch.object(engine, "_copy_image", side_effect=copy):
            self.materialize(publication_guard=guard)
        self.assertEqual(events, ["copy", "copy", "guard"])

    def test_simultaneous_same_request(self):
        barrier = threading.Barrier(2)
        def run():
            barrier.wait()
            return self.materialize()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: run(), range(2)))
        self.assertEqual(sum(item.reused for item in results), 1)
        self.assertEqual(results[0].manifest.snapshot_id, results[1].manifest.snapshot_id)

    def test_simultaneous_different_requests(self):
        barrier = threading.Barrier(2)
        other = replace(self.spec, created_at="2027-01-01T00:00:00Z")
        def run(spec):
            barrier.wait()
            return self.materialize(spec)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, [self.spec, other]))
        self.assertNotEqual(results[0].manifest.snapshot_id, results[1].manifest.snapshot_id)
        self.assertFalse(any(item.reused for item in results))

    def test_inert_files_and_session(self):
        with patch("requests.sessions.Session.request", side_effect=AssertionError("No model downloads")), \
             patch("urllib.request.urlopen", side_effect=AssertionError("No model downloads")):
            snapshot = self.materialize()
        self.assertFalse(self.session.can_start_training)
        self.assertEqual(set(snapshot.response()), {"snapshot_id", "snapshot_digest", "spec_digest",
                                                  "summary", "materialized", "verified", "reused"})
        manifest = snapshot.manifest.to_dict()
        self.assertFalse({"split", "checkpoint", "task", "model", "run"} & manifest.keys())
        self.assertEqual(set(p.name for p in self.storage.iterdir()), {"snapshots", ".storage.lock"})


if __name__ == "__main__":
    unittest.main()

"""Real disposable run custody, separate inventories and retained workspace limits."""

from contextlib import contextmanager
import os
import unittest
from unittest.mock import patch

from core.trainer import training_run_service as service
from core.trainer import training_runtime as runtime
from core.trainer import training_run as d
from core.trainer import training_workspace as w
from tests.core.trainer.test_training_supervisor import Fixture
from tests.core.trainer.test_training_run import NONCE, CONTROLLER


class WorkspaceTests(Fixture, unittest.TestCase):
    @contextmanager
    def capability(self):
        run = service.create_provider_training_run(self.plan, store=self.store, request_sha256="a" * 64)
        with runtime._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            self.store._claim_launch(run.run_id, expected_revision=1, nonce=NONCE, controller_id=CONTROLLER)
            binding = runtime._provision(self.store, run.run_id, nonce=NONCE, lease=lease)
            self.store._register_runtime(run.run_id, expected_revision=2, nonce=NONCE,
                controller_id=CONTROLLER, runtime_identity=binding.to_dict()["directory_identity"])
            with runtime._hold_runtime(self.store, run.run_id, nonce=NONCE, lease=lease) as cap:
                yield cap

    def test_separate_workspace_authenticated_readback_retention_and_old_owner_inventory(self):
        with self.capability() as runtime_cap:
            with w.provision(runtime_cap, request_sha256="a" * 64, inputs=(("fixture.txt", b"fixture"),)) as cap:
                descriptor = cap.descriptor()
                self.assertEqual({p.name for p in runtime_cap._directories[-1].path.iterdir()}, {"owner.json"})
                with w.open_admitted(descriptor, runtime_cap._binding, "a" * 64) as directory:
                    self.assertIn("inputs/fixture.txt", {row[0] for row in w.inventory(directory)})
                before = cap.output_digest()
                self.assertEqual(cap.output_digest(), before)
                self.error("runtime_conflict", lambda: self.open_wrong(descriptor, runtime_cap._binding))
                retained = cap._directory.path
            self.assertTrue(retained.exists())
        self.assertTrue(retained.exists())
        self.assertEqual(self.store.get(runtime_cap._binding["run_id"]).to_dict()["execution_kind"], d.PROVIDER_KIND)

    def test_local_research_workspace_retains_six_hundred_pairs(self):
        inputs = tuple((f"{index:064x}.{ext}", b"fixture")
                       for index in range(600) for ext in ("png", "txt"))
        with self.capability() as runtime_cap:
            with w.provision(runtime_cap, request_sha256="a"*64, inputs=inputs,
                             research=True, local=True) as cap:
                descriptor = cap.descriptor()
                self.assertEqual(w.workspace_limits(cap._directory)[0], w.LOCAL_WORKSPACE_BYTES)
                with w.open_admitted(descriptor, runtime_cap._binding, "a"*64, local=True) as directory:
                    self.assertEqual(sum(row[0].startswith("inputs/") for row in w.inventory(directory)), 1200)
                with self.assertRaises(d.TrainingRunError):
                    with w.open_admitted(descriptor, runtime_cap._binding, "a"*64):
                        self.fail("large workspace admitted under legacy charge")

    def test_local_workspace_admission_uses_disk_not_restricted_project_charge(self):
        with self.capability() as runtime_cap, patch.object(w, "PROJECT_WORKSPACE_BYTES", 1), patch.object(w, "LOCAL_PROJECT_BYTES", 1):
            with w.provision(runtime_cap, request_sha256="a"*64, inputs=(("fixture.txt", b"fixture"),),
                             research=True, local=True):
                pass
        with self.capability() as runtime_cap, patch.object(w.shutil, "disk_usage", return_value=type("Disk", (), {"free": 0})()):
            with self.assertRaises(d.TrainingRunError) as caught:
                with w.provision(runtime_cap, request_sha256="a"*64, inputs=(), research=True, local=True):
                    self.fail("disk headroom was not enforced")
            self.assertEqual(caught.exception.code, "local_insufficient_disk")

    def test_input_content_change_is_rejected_by_parent_and_authenticated_child(self):
        with self.capability() as runtime_cap:
            with w.provision(runtime_cap, request_sha256="a" * 64, inputs=(("fixture.txt", b"fixture"),)) as cap:
                descriptor = cap.descriptor()
                path = cap._directory.path / "inputs" / "fixture.txt"
                path.write_bytes(b"changed")
                try:
                    self.error("runtime_conflict", cap.check)
                    with self.assertRaises(d.TrainingRunError):
                        with w.open_admitted(descriptor, runtime_cap._binding, "a" * 64):
                            self.fail("changed input admitted")
                finally:
                    path.write_bytes(b"fixture")

    def open_wrong(self, descriptor, binding):
        with w.open_admitted(descriptor, binding, "b" * 64):
            self.fail("wrong request admitted")

    def test_traversal_rejected_before_workspace_and_foreign_root_preserved(self):
        with self.capability() as runtime_cap:
            with self.assertRaises(d.TrainingRunError):
                with w.provision(runtime_cap, request_sha256="a" * 64, inputs=(("../escape", b"x"),)):
                    self.fail("traversal admitted")
            self.assertFalse((self.store._root / "work").exists())
            foreign = self.store._root / "work"
            foreign.mkdir()
            keep = foreign / "foreign"
            keep.mkdir()
            (keep / "keep.txt").write_bytes(b"preserve")
            with self.assertRaises(d.TrainingRunError):
                with w.provision(runtime_cap, request_sha256="a" * 64, inputs=()):
                    self.fail("foreign workspace adopted")
            self.assertEqual((keep / "keep.txt").read_bytes(), b"preserve")

    def test_file_byte_and_reservation_caps_fail_closed_without_cleanup(self):
        with self.capability() as runtime_cap:
            with w.provision(runtime_cap, request_sha256="a" * 64, inputs=(("fixture.txt", b"fixture"),)) as cap:
                with patch.object(w, "MAX_BYTES", 2):
                    self.error("provider_quota_exceeded", cap.check)
                with patch.object(w, "MAX_FILES", 1):
                    self.error("provider_quota_exceeded", cap.check)
                self.assertEqual((cap._directory.path / "inputs" / "fixture.txt").read_bytes(), b"fixture")
        with self.capability() as runtime_cap, patch.object(w, "MAX_WORKSPACES", 1):
            with self.assertRaises(d.TrainingRunError) as caught:
                with w.provision(runtime_cap, request_sha256="a" * 64, inputs=()):
                    self.fail("unbounded reservation")
            self.assertEqual(caught.exception.code, "provider_quota_exceeded")

    def test_retained_allocation_blocks_new_reservation_without_eviction(self):
        with self.capability() as runtime_cap:
            with w.provision(runtime_cap, request_sha256="a" * 64, inputs=(("fixture.txt", b"fixture"),)) as cap:
                retained = cap._directory.path / "inputs" / "fixture.txt"
        budget = w.MAX_BYTES + w.MAX_OBJECTS * 4096
        with self.capability() as runtime_cap, patch.object(w, "PROJECT_WORKSPACE_BYTES", budget):
            with self.assertRaises(d.TrainingRunError) as caught:
                with w.provision(runtime_cap, request_sha256="a" * 64, inputs=()):
                    self.fail("aggregate reservation exceeded")
            self.assertEqual(caught.exception.code, "provider_quota_exceeded")
        self.assertEqual(retained.read_bytes(), b"fixture")

"""Portable checks for the explicit trusted-local execution contract."""

from contextlib import nullcontext
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from core.trainer import training_gpu as gpu, training_run as d, training_workspace as w
from core.trainer import training_trusted_local as trusted
from tests.core.trainer import test_training_gpu as gpu_tests


class TrustedLocalTests(unittest.TestCase):
    def request(self, *, cuda=False, epochs=1):
        value, inputs = gpu_tests.GPURequestTests().request(epochs=epochs)
        if cuda:
            value["accelerator"]["profile"] = gpu.TRUSTED_PROFILE
        else:
            del value["accelerator"]
        value.update(schema_version=3, execution_profile=trusted.PROFILE)
        return value, inputs

    def test_explicit_profile_changes_request_identity_and_is_not_a_fallback(self):
        value, inputs = self.request()
        local = w.ExecutionRequest(d._canonical(value), inputs)
        legacy = copy.deepcopy(value)
        legacy.pop("execution_profile")
        legacy["schema_version"] = 1
        strict = w.ExecutionRequest(d._canonical(legacy), inputs)
        self.assertNotEqual(local.sha256, strict.sha256)
        self.assertTrue(trusted.is_trusted_local(local.to_dict()))
        self.assertFalse(trusted.is_trusted_local(strict.to_dict()))
        for update in ({"schema_version": 1}, {"execution_profile": "unknown"}):
            with self.assertRaises(d.TrainingRunError):
                w.ExecutionRequest(d._canonical(value | update), inputs).to_dict()

    def test_cuda_profile_cannot_cross_the_strict_contract(self):
        value, inputs = self.request(cuda=True)
        w.ExecutionRequest(d._canonical(value), inputs).to_dict()
        value["accelerator"]["profile"] = gpu.PROFILE
        with self.assertRaises(d.TrainingRunError):
            w.ExecutionRequest(d._canonical(value), inputs).to_dict()

    def test_untrusted_checkpoint_refused_before_device_query(self):
        for cuda in (False, True):
            value, inputs = self.request(cuda=cuda)
            request = w.ExecutionRequest(d._canonical(value), inputs)
            with patch.object(gpu, "sample") as sample, self.assertRaises(d.TrainingRunError) as error:
                trusted.preflight(request)
            self.assertEqual(error.exception.code, "provider_preflight_failed")
            sample.assert_not_called()

    def test_request_factory_rejects_unpinned_checkpoint_before_storage(self):
        from models.ultralytics.train.execution_adapter import create_trusted_local_request
        value, inputs = self.request()
        plan = d._plan.training_plan_from_dict(value["plan"])
        project = Mock()
        with self.assertRaises(d.TrainingRunError) as error:
            create_trusted_local_request(plan, project=project,
                publication_id=value["publication_id"],
                checkpoint=dict(inputs)[value["model"]["resource_name"]],
                recipe_profile=value["recipe_profile"])
        self.assertEqual(error.exception.code, "provider_preflight_failed")
        project.provider_dataset_destination.assert_not_called()

    def test_bounded_profile_refuses_long_workload(self):
        value, inputs = self.request(epochs=4)
        with self.assertRaises(d.TrainingRunError):
            w.ExecutionRequest(d._canonical(value), inputs).to_dict()

    def test_research_uses_distinct_timing_and_preserves_bounded_cuda_admission(self):
        from core.trainer import training_capacity as capacity

        for epochs in (4, capacity.TRUSTED_RESEARCH_EPOCHS):
            value, inputs = self.request(cuda=True, epochs=epochs)
            value["recipe_profile"] = capacity.TRUSTED_RESEARCH_RECIPE
            admitted = w.ExecutionRequest(d._canonical(value), inputs).to_dict()
            timing = capacity.production_timing(admitted)
            self.assertEqual((timing.training, timing.cpu, timing.heartbeat), (600, 540, 60))
        value, inputs = self.request(cuda=True, epochs=capacity.TRUSTED_RESEARCH_EPOCHS + 1)
        value["recipe_profile"] = capacity.TRUSTED_RESEARCH_RECIPE
        with self.assertRaises(d.TrainingRunError):
            w.ExecutionRequest(d._canonical(value), inputs).to_dict()

    def test_stage_sampling_counts_actual_files_on_each_platform(self):
        budget = SimpleNamespace(staging_bytes=4, staging_inodes=2)
        with tempfile.TemporaryDirectory(prefix="ctl-trusted-test-") as path:
            root = Path(path)
            (root / "one").write_bytes(b"1234")
            self.assertEqual(trusted.scan_stage(root, budget), 4)
            (root / "two").mkdir()
            self.assertEqual(trusted.scan_stage(root, budget), 4)
            (root / "two" / "three").write_bytes(b"")
            with self.assertRaises(d.TrainingRunError) as error:
                trusted.scan_stage(root, budget)
            self.assertEqual(error.exception.code, "provider_quota_exceeded")
            (root / "two" / "three").unlink()
            (root / "one").write_bytes(b"12345")
            with self.assertRaises(d.TrainingRunError):
                trusted.scan_stage(root, budget)

    def test_stage_rejects_multiple_links(self):
        budget = SimpleNamespace(staging_bytes=64, staging_inodes=8)
        with tempfile.TemporaryDirectory(prefix="ctl-trusted-test-") as path:
            root = Path(path)
            (root / "one").write_bytes(b"1")
            os.link(root / "one", root / "two")
            with self.assertRaises(d.TrainingRunError) as error:
                trusted.scan_stage(root, budget)
            self.assertEqual(error.exception.code, "unsafe_path")

    def test_live_sample_checks_remaining_directories_after_one_disappears(self):
        budget = SimpleNamespace(staging_bytes=4, staging_inodes=16)
        with tempfile.TemporaryDirectory(prefix="ctl-trusted-test-") as path:
            root = Path(path)
            retained = root / "retained"
            retained.mkdir()
            (retained / "output").write_bytes(b"12345")
            removed = root / "removed"
            removed.mkdir()
            with os.scandir(root) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name == "removed")
            scan = os.scandir

            def scandir(directory):
                if directory == removed:
                    removed.rmdir()
                return nullcontext(iter(ordered)) if directory == root else scan(directory)

            with patch.object(trusted.os, "scandir", side_effect=scandir):
                with self.assertRaises(d.TrainingRunError) as error:
                    trusted.scan_stage(root, budget, live=True)
            self.assertEqual(error.exception.code, "provider_quota_exceeded")

    def test_participant_reservation_is_exclusive(self):
        with trusted.reserve_slot():
            with self.assertRaises(d.TrainingRunError) as error:
                with trusted.reserve_slot():
                    self.fail("duplicate reservation")
            self.assertEqual(error.exception.code, "provider_quota_exceeded")
        with trusted.reserve_slot():
            pass

    def test_sharing_failure_preserves_staging_and_original_error(self):
        stage = object.__new__(trusted.TrustedStage)
        stage.closed = False
        stage._cleanup_error = None
        stage.owner = SimpleNamespace(uncertain=False, capability=SimpleNamespace(native=None))
        stage.directory, stage._pins = Mock(), Mock()
        stage.path = Path("owned-disposable-test-fixture")
        denied = PermissionError(13, "fixture sharing failure")
        denied.winerror = 32
        with patch.object(trusted.shutil, "rmtree", side_effect=denied) as remove, patch(
                "core.storage.paths.directory_identity", return_value=stage.directory.identity), patch.object(
                trusted.time, "sleep"):
            for _ in range(2):
                with self.assertRaises(d.TrainingRunError) as error:
                    stage.close(require_zero=False)
                self.assertEqual(error.exception.code, "cancellation_requires_intervention")
                self.assertIs(error.exception.__cause__, denied)
            self.assertEqual(remove.call_count, 1 + len(trusted._SHARING_RETRY_DELAYS))
            self.assertFalse(stage.closed)

    def test_sharing_retry_requires_the_original_directory_identity(self):
        stage = object.__new__(trusted.TrustedStage)
        stage.path = Path("owned-disposable-test-fixture")
        stage.directory = SimpleNamespace(identity={"inode": "original"})
        denied = PermissionError(13, "fixture sharing failure")
        denied.winerror = 32
        with patch.object(trusted.shutil, "rmtree", side_effect=denied) as remove, patch(
                "core.storage.paths.directory_identity", return_value={"inode": "replacement"}), patch.object(
                trusted.time, "sleep"):
            with self.assertRaises(d.TrainingRunError) as error:
                stage._remove_owned_stage()
            self.assertEqual(error.exception.code, "ownership_unverified")
            remove.assert_called_once_with(stage.path)

    def test_sharing_retry_can_wait_for_delayed_native_file_release(self):
        stage = object.__new__(trusted.TrustedStage)
        stage.path = Path("owned-disposable-test-fixture")
        stage.directory = SimpleNamespace(identity={"inode": "original"})
        denied = PermissionError(13, "fixture sharing failure")
        denied.winerror = 32
        waited = 0

        def sleep(delay):
            nonlocal waited
            waited += delay

        def remove(path):
            if waited < 2:
                raise denied

        with patch.object(trusted.shutil, "rmtree", side_effect=remove), patch(
                "core.storage.paths.directory_identity", return_value=stage.directory.identity), patch.object(
                trusted.time, "sleep", side_effect=sleep):
            stage._remove_owned_stage()
        self.assertGreaterEqual(waited, 2)
        self.assertLess(waited, 5)

    def test_sharing_retry_recovers_when_the_original_directory_quiesces(self):
        stage = object.__new__(trusted.TrustedStage)
        stage.path = Path("owned-disposable-test-fixture")
        stage.directory = SimpleNamespace(identity={"inode": "original"})
        denied = PermissionError(13, "fixture sharing failure")
        denied.winerror = 32
        with patch.object(trusted.shutil, "rmtree", side_effect=[denied, None]) as remove, patch(
                "core.storage.paths.directory_identity", return_value=stage.directory.identity), patch.object(
                trusted.time, "sleep"):
            stage._remove_owned_stage()
            self.assertEqual(remove.call_count, 2)

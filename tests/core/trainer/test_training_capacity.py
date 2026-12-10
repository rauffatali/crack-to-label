"""Capacity values never replace live supervisor/run/lease authorization."""

import copy
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

from core.trainer import training_capacity as c, training_run as d, training_workspace as w
from tests.core.trainer.test_training_staging_seal import request_and_run, PAYLOADS


CHECKPOINT_BYTES = 528384
STAGING_BYTES = 2101248
ROLES = {"summary": 16384, "metrics": 65536, "checkpoint": CHECKPOINT_BYTES}
APPROVAL = {"schema_version": 1, "roles": ROLES, "aggregate_bytes": sum(ROLES.values()),
            "staging_bytes": STAGING_BYTES, "staging_inodes": 32, "metadata_bytes": 65536}
FIXTURE_PARENT = None


def extended_request():
    request, _ = request_and_run()
    value = request.to_dict()
    value["artifact_policy"].update(schema_version=2, roles=ROLES.copy(), aggregate_bytes=sum(ROLES.values()))
    value["producer_staging"]["capacity_bytes"] = STAGING_BYTES
    return w.ExecutionRequest(d._canonical(value), request.inputs)


def extended_workload(scope, images, epochs, *, profile="trusted-local-v1", device="cpu"):
    from core.trainer import checkpoint_identity, dataset_split_plan
    from tests.core.trainer.test_training_plan import intent_values, rehash_split, split_wire, wire_from_values

    members = [f"{i:064x}" for i in range(1, images + 1)]
    split = dataset_split_plan.dataset_split_plan_from_dict(rehash_split({
        **split_wire(), "train_member_ids": members[:-2], "validation_member_ids": members[-2:],
    }))
    base, _ = request_and_run()
    value = base.to_dict()
    intent = intent_values(split, epochs=epochs)
    intent["checkpoint_identity"] = checkpoint_identity.checkpoint_identity_from_dict(
        value["plan"]["checkpoint_identity"])
    plan = wire_from_values(intent)
    roles = c.PRODUCTION_ROLE_CEILINGS.copy()
    value.update(schema_version=3, plan=plan, recipe=plan["training_config"],
                 recipe_profile=c.EXTENDED_RESEARCH_RECIPE, execution_profile=profile,
                 producer_staging={"schema_version": 1, "capacity_bytes": c.PRODUCTION_STAGING_BYTES,
                                   "inode_limit": c.PRODUCTION_STAGING_INODES})
    value["artifact_policy"].update(schema_version=3, roles=roles, aggregate_bytes=sum(roles.values()))
    value["artifact_policy"]["binding"]["plan_digest"] = plan["plan_digest"]
    if device != "cpu":
        from core.trainer.training_gpu import TRUSTED_PROFILE

        value["accelerator"] = {"kind": "cuda", "device_uuid": device, "profile": TRUSTED_PROFILE}
    body = {"submission_id": uuid.uuid4().hex, "project_scope": scope, "snapshot_id": plan["snapshot_id"],
            "model": "yolov8n.pt", "profile": profile, "device": device,
            "workload": "extended_research", "checkpoint_reference": "managed:" + "a" * 32 + ".pt",
            "epochs": epochs, "batch_size": 2, "training_seed": 7,
            "split": {**split.to_dict()["split_policy"], "train_member_ids": members[:-2],
                      "validation_member_ids": members[-2:]}}
    return body, w.ExecutionRequest(d._canonical(value), base.inputs)


def synthetic_payloads():
    return {**PAYLOADS, "checkpoint": bytes(range(256)) * (CHECKPOINT_BYTES // 256)}


def mock_virtual_memory(**measurements):
    """Supply deterministic memory measurements without requiring psutil in CI."""
    from types import SimpleNamespace

    return patch.dict(sys.modules, {"psutil": SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(**measurements))})


class SchemaTests(unittest.TestCase):
    def test_preparation_resource_diagnostics_preserve_rejection_boundaries(self):
        from types import SimpleNamespace
        from core.trainer.preparation_diagnostics import capture, valid
        from core.trainer.training_gpu import HOST_MEMORY, LOCAL_HOST_RESERVE
        gib = 1 << 30
        values = {"data_bytes": gib//2, "model": "yolov8n.pt", "batch": 2,
                  "image_size": 160, "accelerated": True, "retain_resume": True}
        with tempfile.TemporaryDirectory() as root:
            required_ram = 2*values["data_bytes"] + HOST_MEMORY + LOCAL_HOST_RESERVE
            envelope = c.production_envelope(values["model"])
            required_disk = (2*values["data_bytes"] + envelope.staging + 2*envelope.checkpoint
                             + 3*envelope.file + gib)
            with mock_virtual_memory(available=required_ram-1):
                with self.assertRaises(d.TrainingRunError) as memory:
                    c.local_resource_preflight(root, **values)
            ram = capture(memory.exception)
            self.assertEqual(ram["available_bytes"], required_ram-1)
            self.assertTrue(valid(ram, "local_insufficient_memory"))
            self.assertFalse(valid({**ram, "available_bytes": required_ram}, ram["code"]))
            self.assertFalse(valid({**ram, "available_bytes": True}, ram["code"]))
            self.assertFalse(valid({**ram, "raw_traceback": "private"}, ram["code"]))
            self.assertFalse(valid(ram, "provider_preflight_failed"))
            with mock_virtual_memory(available=required_ram), \
                    patch("shutil.disk_usage", return_value=SimpleNamespace(free=required_disk-1)):
                with self.assertRaises(d.TrainingRunError) as disk:
                    c.local_resource_preflight(root, **values)
            self.assertEqual(capture(disk.exception), {"schema_version": 1,
                "code": "local_insufficient_disk", "kind": "disk",
                "required_bytes": required_disk, "available_bytes": required_disk-1})
            with mock_virtual_memory(available=required_ram), \
                    patch("shutil.disk_usage", return_value=SimpleNamespace(free=required_disk)):
                c.local_resource_preflight(root, **values)
            with mock_virtual_memory(available=required_ram):
                with self.assertRaises(d.TrainingRunError) as dataset:
                    c.local_resource_preflight(root, **{**values, "data_bytes": c.LOCAL_DATA_BYTES+1})
                self.assertEqual(capture(dataset.exception)["limit_bytes"], c.LOCAL_DATA_BYTES)
                with patch("core.trainer.training_gpu.training_working_memory_mib", return_value=8192):
                    with self.assertRaises(d.TrainingRunError) as cpu:
                        c.local_resource_preflight(root, **{**values, "accelerated": False})
                self.assertEqual(capture(cpu.exception)["kind"], "cpu_memory")

    def test_extended_workload_uses_immutable_plan_at_each_core_admission(self):
        from core.trainer.training_submission_intent import validate_intent
        from core.trainer.training_trusted_local import validate_request

        cpu = ("trusted-local-v1", "cpu")
        for images, epochs, (profile, device), accepted in (
            (104, 1, cpu, True), (8, 24, cpu, True), (104, 4, cpu, True), (112, 4, cpu, True),
            (90, 5, cpu, False), (104, 24, cpu, False), (113, 1, cpu, False), (8, 25, cpu, False),
            (8, 1, ("strict-linux-cpu-v1", "cpu"), False),
            (8, 1, ("trusted-local-v1", "GPU-00000000-0000-0000-0000-000000000000"), False),
        ):
            body, request = extended_workload("a" * 64, images, epochs, profile=profile, device=device)
            wire = d._decode(request.encoded, limit=49152, depth=10)
            plan = d._plan.training_plan_from_dict(wire["plan"])
            checks = {"intent": lambda: validate_intent("training", body),
                      "provider": lambda: validate_request(wire, plan), "request": request.to_dict,
                      "budget": lambda: c.production_budget(request), "timing": lambda: c.production_timing(wire)}
            for name, check in checks.items():
                with self.subTest(images=images, epochs=epochs, profile=profile, device=device, boundary=name):
                    if accepted:
                        check()
                    else:
                        with self.assertRaises(d.TrainingRunError):
                            check()

    def test_extended_transfer_budget_is_request_bound_and_caps_metadata_work(self):
        from core.trainer import training_capacity as c

        def execution(files, images, epochs, model="yolov8n.pt"):
            return {"recipe_profile": c.EXTENDED_RESEARCH_RECIPE, "execution_profile": "trusted-local-v1",
                    "plan": {"training_config": {"epochs": epochs},
                             "split_plan": {"train_member_ids": [None] * (images - 2),
                                            "validation_member_ids": [None] * 2}},
                    "model": {"resource_name": model}, "files": [None] * files}

        small = c.production_timing(execution(20, 8, 1))
        large = c.production_timing(execution(212, 104, 4))
        self.assertGreater(large.transfer, small.transfer)
        self.assertEqual((large.training, large.cpu), (1200, 1080))
        self.assertLessEqual(c.production_timing(execution(228, 112, 4, "yolo26x.pt")).transfer, 300)
        self.assertLessEqual(c.production_timing(execution(20, 8, 24, "yolo26x.pt")).transfer, 300)
        with self.assertRaises(d.TrainingRunError):
            c.production_timing({**execution(20, 8, 1), "accelerator": {}})

    def test_strict_cpu_policy_selects_only_allowed_logical_cpus(self):
        from core.trainer import training_cpu_policy as c

        with (
            patch.object(c.sys, "platform", "linux"),
            patch.object(c.os, "sched_getaffinity", create=True, side_effect=[{1, 3, 5, 7}, {1, 3}]),
            patch.object(c.os, "sched_setaffinity", create=True) as apply,
            patch.dict(c.os.environ),
        ):
            self.assertEqual(c.constrain(c.cpu_policy()), 2)
            apply.assert_called_once_with(0, {1, 3})
            self.assertEqual(c.os.environ["NUMEXPR_NUM_THREADS"], "1")

    def test_expanded_profile_keeps_two_serializations_and_retained_checkpoint_bounded(self):
        from core.trainer import training_capacity as c

        for resource, retained, serialized, staging in (
            ("yolov8l-seg.pt", 96, 188, 400), ("yolo26x-seg.pt", 160, 288, 608),
        ):
            profile = c.production_envelope(resource)
            self.assertEqual((profile.checkpoint, profile.file, profile.staging),
                             tuple(x * 1024**2 for x in (retained, serialized, staging)))
            self.assertGreater(profile.staging, 2 * profile.file)
        self.assertEqual(c.production_envelope("yolov8n.pt").checkpoint, 64 * 1024**2)

    def test_medium_temporary_serialization_stays_inside_fixed_staging(self):
        from core.trainer import training_capacity as c

        self.assertEqual(c.production_staged_file_limit("yolo26s-seg.pt"), 64 * 1024**2)
        medium = c.production_staged_file_limit("yolo26m-seg.pt")
        self.assertEqual(medium, 112 * 1024**2)
        self.assertEqual(c.PRODUCTION_STAGING_BYTES - 2 * medium, 32 * 1024**2)
        self.assertEqual(c.PRODUCTION_STAGING_BYTES - 2 * c.production_staged_file_limit("yolo26l-seg.pt"), 8 * 1024**2)
        self.assertEqual(c.production_staged_file_limit("yolov8x.pt"), 288 * 1024**2)
        self.assertEqual(c.production_staged_file_limit("yolov8l.pt"), 188 * 1024**2)

    def test_production_profile_accounts_for_transient_copies_and_preserves_legacy_authority(self):
        from core.trainer import training_capacity as c

        base, _ = request_and_run()
        wire = base.to_dict()
        roles = {"summary": 16384, "metrics": 524288, "checkpoint": 64 * 1024**2}
        wire["artifact_policy"].update(schema_version=3, roles=roles, aggregate_bytes=sum(roles.values()))
        wire["producer_staging"].update(capacity_bytes=256 * 1024**2, inode_limit=256)
        request = w.ExecutionRequest(d._canonical(wire), base.inputs)
        budget = c.production_budget(request)
        self.assertEqual(budget.profile, "yolov8n-detect-cpu-v1")
        self.assertEqual(budget.staging_bytes, 256 * 1024**2)
        self.assertEqual(budget.staging_inodes, 256)
        self.assertEqual(budget.retained_bytes, sum(roles.values()) + 65536)
        self.assertEqual(budget.peak_bytes, budget.staging_bytes + budget.retained_bytes + budget.input_bytes)
        self.assertEqual(budget.stream_buffer_bytes, 64 * 1024)
        self.assertEqual(budget.adapter_buffer_bytes, 16 * roles["metrics"] + 2 * roles["summary"])
        with patch.object(w, "MAX_BYTES", budget.peak_bytes - 1):
            with self.assertRaises(d.TrainingRunError) as caught:
                c.production_budget(request)
        self.assertEqual(caught.exception.code, "provider_quota_exceeded")
        with self.assertRaises(d.TrainingRunError):
            c.resolve(request, None, None)
        from core.trainer import training_producer_staging as staging
        with patch("core.trainer.training_namespace_owner._NamespaceMount") as owner:
            self.assertTrue(staging.prepare(request, request.sha256))
        owner.assert_not_called()
        del wire["producer_staging"]
        incomplete = w.ExecutionRequest(d._canonical(wire), base.inputs)
        with self.assertRaises(d.TrainingRunError) as caught:
            staging.prepare(incomplete, incomplete.sha256)
        self.assertEqual(caught.exception.code, "provider_preflight_failed")

    def test_production_profile_refuses_inflated_dimensions_and_foreign_model(self):
        from core.trainer import training_capacity as c
        from models.ultralytics.train import model_support
        from tests.models.ultralytics.train.test_worker_invocation_plan import request_for

        base, _ = request_and_run()
        wire = base.to_dict()
        wire["artifact_policy"]["schema_version"] = 3
        wire["producer_staging"].update(capacity_bytes=257 * 1024**2, inode_limit=256)
        with self.assertRaises(d.TrainingRunError) as caught:
            c.production_budget(w.ExecutionRequest(d._canonical(wire), base.inputs))
        self.assertEqual(caught.exception.code, "provider_quota_exceeded")

        target = next(item for item in model_support.enumerate_ultralytics_model_targets()
                      if model_support.resolve_model_target(item).resource_name == "yolo11x.pt")
        foreign = request_for(target)
        other = foreign.to_dict()
        other["producer_staging"] = {"schema_version": 1, "capacity_bytes": 256 * 1024**2, "inode_limit": 256}
        other["artifact_policy"] = copy.deepcopy(wire["artifact_policy"])
        other["artifact_policy"]["binding"] = {
            "plan_digest": other["plan"]["plan_digest"], "publication_id": other["publication_id"],
            "manifest_sha256": other["manifest_sha256"],
            "checkpoint_sha256": other["plan"]["checkpoint_identity"]["sha256"]}
        with self.assertRaises(d.TrainingRunError) as caught:
            c.production_budget(w.ExecutionRequest(d._canonical(other), foreign.inputs))
        self.assertEqual(caught.exception.code, "provider_quota_exceeded")

    def test_unissued_object_is_rejected_before_private_field_access(self):
        from core.trainer.training_capacity import CapacityGrant
        forged = object.__new__(CapacityGrant)
        try:
            with self.assertRaises(d.TrainingRunError):forged.check(None, None, None)
        except AttributeError:
            self.fail("unissued grant was not rejected at the authority boundary")
    def test_00_extended_values_are_validated_without_conferring_authority(self):
        try:
            wire = extended_request().to_dict()
        except d.TrainingRunError:
            self.fail("bounded version-two capacity representation is missing")
        self.assertEqual(wire["artifact_policy"]["roles"]["checkpoint"], CHECKPOINT_BYTES)

    def test_legacy_policy_still_rejects_a_larger_checkpoint(self):
        value = extended_request().encoded
        wire = d._decode(value, limit=49152, depth=10)
        wire["artifact_policy"]["schema_version"] = 1
        with self.assertRaises(d.TrainingRunError):
            w.ArtifactPolicy.from_dict(wire["artifact_policy"])

    def test_legacy_staging_preserves_availability_failure_classification(self):
        from core.trainer import training_producer_staging as staging
        request, _ = request_and_run()
        value = request.to_dict();value["producer_staging"]["capacity_bytes"] = STAGING_BYTES
        request = w.ExecutionRequest(d._canonical(value), request.inputs)
        with patch.object(staging, "_DisposableResource", side_effect=AssertionError("allocation")):
            with self.assertRaises(d.TrainingRunError) as caught:
                staging.disposable_test_resource(request, request.sha256, "/synthetic", disposable_process=True)
        self.assertEqual(caught.exception.code, "executor_unavailable")

    def test_transfer_reservation_includes_the_native_pread_buffer(self):
        from core.trainer import training_capacity as c
        request, run = request_and_run()
        wire = run.to_dict();launch = wire["launch"]
        record = {"schema_version":1,"context":"controlled_synthetic_v1","limits":APPROVAL,
            "binding":{"store_id":wire["store_id"],"scope_id":wire["scope_id"],"run_id":run.run_id,
                "launch_nonce":launch["nonce"],"controller_id":launch["controller_id"],
                "worker_identity":launch["worker_identity"],"request_sha256":request.sha256,
                "plan_digest":wire["plan"]["plan_digest"],"admission_revision":run.revision,
                "workspace_identity":{"platform":"linux","device":"1","inode":"2"}},
            "accounting":{"existing_bytes":0,"peak_storage_bytes":STAGING_BYTES+sum(ROLES.values())+65536,
                          "peak_transfer_bytes":4*sum(ROLES.values())+65536}}
        with self.assertRaises(d.TrainingRunError):c.validate_record(record)


@unittest.skipUnless(sys.platform == "linux", "requires Linux retained directory descriptors and broker")
class AuthorizedCapacityTests(unittest.TestCase):
    def setUp(self):
        from tests.core.trainer.test_training_run_finalization import DurableFixture
        self.temp = tempfile.TemporaryDirectory(prefix="capacity-", dir=FIXTURE_PARENT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = DurableFixture(self.root / "fixture", request=extended_request(),
                                     approved_capacity=APPROVAL).__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        for role, data in synthetic_payloads().items():
            (self.fixture.resource.path / role).write_bytes(data)

    def test_real_broker_seal_and_durable_finalization(self):
        from core.trainer import training_run_finalization as finalization
        f = self.fixture
        result = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15).complete().to_dict()
        self.assertTrue(result["success"], result)
        rows = result["verified_seal"]["artifacts"]
        row = next(r for r in rows if r["role"] == "checkpoint")
        data = (f.workspace._directory.path / "artifacts" / "checkpoint.pt").read_bytes()
        self.assertEqual(len(data), CHECKPOINT_BYTES)
        self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
        self.assertEqual(f.store.get(f.run.run_id).state, "SUCCEEDED")
        from core.trainer.training_output_broker import requires_intervention
        self.assertFalse(requires_intervention(f.workspace._directory, f.store.get(f.run.run_id)))

    def test_missing_grant_rejected_before_broker_allocation(self):
        from core.trainer.training_output_broker import OutputBroker
        f = self.fixture
        with self.assertRaises(d.TrainingRunError):OutputBroker(f.workspace, f.request, f.run, f.run.revision)
        self.assertFalse((f.workspace._directory.path / "config" / ".broker.jsonl").exists())

    def test_native_allocation_requires_live_grant(self):
        from core.trainer import training_producer_staging as staging
        f = self.fixture
        with patch.object(staging, "_DisposableResource", side_effect=AssertionError("allocation")) as native:
            for capacity in (None, APPROVAL, f.capacity.to_dict()):
                with self.subTest(capacity=type(capacity).__name__), self.assertRaises(d.TrainingRunError):
                    staging.disposable_test_resource(f.request, f.request.sha256, self.root,
                                                     disposable_process=True, capacity=capacity)
        native.assert_not_called()

    def test_values_and_serialized_record_are_not_capabilities(self):
        from core.trainer.training_output_broker import OutputBroker
        f = self.fixture
        for forged in (APPROVAL, f.capacity.to_dict(), object()):
            with self.subTest(type=type(forged).__name__), self.assertRaises(d.TrainingRunError):
                OutputBroker(f.workspace, f.request, f.run, f.run.revision, capacity=forged)

    def test_immutable_grant_and_modified_record_rejected(self):
        from dataclasses import FrozenInstanceError
        f = self.fixture
        with self.assertRaises(FrozenInstanceError):f.capacity.encoded = b"{}"
        original = f.capacity.encoded
        try:
            object.__setattr__(f.capacity, "encoded", b"{}")
            with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, f.run, f.workspace)
        finally:object.__setattr__(f.capacity, "encoded", original)

    def test_wrong_request_plan_and_admission_rejected(self):
        f = self.fixture
        class RunImpersonator:
            run_id, revision, state = f.run.run_id, f.run.revision, f.run.state
            def to_dict(self):return f.run.to_dict()
            def __eq__(self, other):return True
            def __ne__(self, other):return False
        with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, RunImpersonator(), f.workspace)
        ordinary, ordinary_run = request_and_run()
        with self.assertRaises(d.TrainingRunError):f.capacity.check(ordinary, f.run, f.workspace)
        with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, ordinary_run, f.workspace)
        from core.trainer import training_plan
        other = f.store._create(training_plan.training_plan_from_dict(f.request.to_dict()["plan"]),
                                request_sha256=f.request.sha256)
        with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, other, f.workspace)
        f.store.request_cancel(f.run.run_id, expected_revision=f.run.revision)
        with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, f.run, f.workspace)

    def test_foreign_supervisor_and_caller_rejected(self):
        from core.trainer import training_capacity as c
        f = self.fixture
        with self.assertRaises(d.TrainingRunError):c.authorize_synthetic(object(), f.request, f.run, f.workspace, approved=APPROVAL)
        with patch.object(c.threading, "get_ident", return_value=-1):
            with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, f.run, f.workspace)

    def test_invalid_and_excessive_approvals(self):
        from core.trainer import training_capacity as c
        from core.trainer.training_supervisor import TrainingRunSupervisor
        f = self.fixture
        cases = []
        for bad in (-1, True, 2**64, 0):
            value = copy.deepcopy(APPROVAL);value["staging_bytes"] = bad;cases.append(value)
        for field, bad in (("aggregate_bytes", 1), ("staging_inodes", 33), ("metadata_bytes", 65537),
                           ("staging_bytes", 4198400)):
            value = copy.deepcopy(APPROVAL);value[field] = bad;cases.append(value)
        value = copy.deepcopy(APPROVAL);value["roles"]["checkpoint"] = 1048577;cases.append(value)
        value = copy.deepcopy(APPROVAL);value["roles"]["foreign"] = 1;cases.append(value)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(d.TrainingRunError):
                c.authorize_synthetic(TrainingRunSupervisor(f.store), f.request, f.run, f.workspace, approved=value)

    def broker(self):
        from core.trainer.training_output_broker import OutputBroker
        f = self.fixture
        return OutputBroker(f.workspace, f.request, f.run, f.run.revision, capacity=f.capacity)

    def test_caller_number_cannot_expand_limits_and_reservation_replay_fails(self):
        from core.trainer.training_output_broker import OutputBroker
        f = self.fixture
        with self.assertRaises(d.TrainingRunError):
            OutputBroker(f.workspace, f.request, f.run, f.run.revision,
                         capacity=f.capacity, byte_limit=APPROVAL["aggregate_bytes"]+1)
        with self.broker() as broker:
            begin = {"transaction": 1, "operation": "begin", "value": {
                "role": "checkpoint", "byte_count": CHECKPOINT_BYTES, "sha256": "a"*64}}
            broker.accept(begin)
            with self.assertRaises(d.TrainingRunError):broker.accept(begin)
            self.assertEqual(broker.reserved, CHECKPOINT_BYTES)

    def test_transfer_cannot_exceed_reservation_or_metadata_budget(self):
        with self.broker() as broker:
            broker.accept({"transaction": 1, "operation": "begin", "value": {
                "role": "summary", "byte_count": 1, "sha256": "a"*64}})
            with self.assertRaises(d.TrainingRunError):broker.accept({"transaction": 2,"operation":"chunk","value":{"hex":"6162"}})
            broker.journal_bytes = 65536
            with self.assertRaises(d.TrainingRunError):broker._record("reserved", {})

    def test_aggregate_overcommit_after_real_commit_is_rejected(self):
        from core.trainer.training_output_broker import OutputBroker
        f = self.fixture
        with OutputBroker(f.workspace, f.request, f.run, f.run.revision,
                          capacity=f.capacity, byte_limit=len(PAYLOADS["summary"])) as broker:
            data = PAYLOADS["summary"]
            broker.accept({"transaction":1,"operation":"begin","value":{
                "role":"summary","byte_count":len(data),"sha256":hashlib.sha256(data).hexdigest()}})
            broker.accept({"transaction":2,"operation":"chunk","value":{"hex":data.hex()}})
            broker.accept({"transaction":3,"operation":"commit","value":{}})
            with self.assertRaises(d.TrainingRunError):broker.accept({"transaction":4,"operation":"begin",
                "value":{"role":"metrics","byte_count":1,"sha256":"a"*64}})
            self.assertFalse(broker.sealed)
            self.assertEqual(broker.used, len(data))

    def test_total_storage_and_object_reservations_are_validated_before_issuance(self):
        from core.trainer import training_capacity as c
        record = self.fixture.capacity.to_dict()
        record["accounting"]["existing_bytes"] = w.MAX_BYTES
        limits = record["limits"]
        record["accounting"]["peak_storage_bytes"] = w.MAX_BYTES+limits["staging_bytes"]+limits["aggregate_bytes"]+65536
        with self.assertRaises(d.TrainingRunError):c.validate_record(record)
        from core.trainer.training_supervisor import TrainingRunSupervisor
        f = self.fixture
        with patch.object(f.workspace, "check", return_value=tuple((str(i),0,"a"*64) for i in range(w.MAX_FILES))):
            with self.assertRaises(d.TrainingRunError):
                c.authorize_synthetic(TrainingRunSupervisor(f.store), f.request, f.run, f.workspace, approved=APPROVAL)

    def test_unaccounted_cache_objects_prevent_extended_admission(self):
        from core.trainer import training_capacity as c
        from core.trainer.training_supervisor import TrainingRunSupervisor
        f = self.fixture
        (f.workspace._directory.path / "cache" / "unreserved-directory").mkdir()
        with self.assertRaises(d.TrainingRunError):
            c.authorize_synthetic(TrainingRunSupervisor(f.store), f.request, f.run, f.workspace, approved=APPROVAL)
        with self.assertRaises(d.TrainingRunError):f.capacity.check(f.request, f.run, f.workspace)

    def test_partial_reservation_and_cancellation_never_succeed(self):
        from core.trainer.training_output_broker import OutputBroker
        from core.trainer import training_run_finalization as finalization
        original = OutputBroker.accept
        f = self.fixture
        def cancel(broker, payload):
            result = original(broker, payload)
            if payload["operation"] == "begin":f.store.request_cancel(f.run.run_id, expected_revision=f.run.revision)
            return result
        with patch.object(OutputBroker, "accept", cancel):
            result = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15).complete().to_dict()
        self.assertFalse(result["success"])
        self.assertEqual(f.store.get(f.run.run_id).state, "CANCELLED")

    def test_failure_after_seal_before_terminal_remains_failed(self):
        from core.trainer import training_run_finalization as finalization
        f = self.fixture
        coordinator = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15)
        with patch.object(coordinator, "_verify", side_effect=RuntimeError("readback boundary")):
            result = coordinator.complete().to_dict()
        self.assertFalse(result["success"])
        self.assertEqual(f.store.get(f.run.run_id).state, "FAILED")
        self.assertTrue(f.bridge._broker.sealed)

    def test_wrong_length_and_digest_block_seal_and_success(self):
        from core.trainer import training_run_finalization as finalization
        f = self.fixture
        (f.resource.path / "checkpoint").write_bytes(b"x" * (CHECKPOINT_BYTES+1))
        result = finalization.prepare_synthetic(f.store, f.bridge, deadline=time.monotonic()+15).complete().to_dict()
        self.assertFalse(result["success"])
        self.assertIsNone(f.store.get(f.run.run_id).to_dict()["result"])


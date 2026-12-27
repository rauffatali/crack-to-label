"""Explicit trusted-local execution contract, not an operating-system sandbox.

The worker uses the ordinary account's access. Checkpoint provenance, native
process ownership, bounded requests and verified publication are mandatory.
Staging limits are sampled and checked after exit, not kernel write quotas.
No strict execution request may fall back to this profile.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

from . import training_run as d

PROFILE = "trusted-local-v1"
CONTEXT_PREFIX = PROFILE + ":"
_SHARING_RETRY_DELAYS = (.025, .05, .1, .2, .4, 1, 2)


def is_trusted_local(value):
    return type(value) is dict and value.get("execution_profile") == PROFILE


def validate_request(value, plan, *, historical=False):
    from .training_workspace import RETAINED_POLICY_VERSIONS
    from .training_capacity import (
        SMOKE_RECIPE, RESEARCH_RECIPES, PRODUCTION_STAGING_INODES, TRUSTED_RESEARCH_RECIPE,
        TRUSTED_RESEARCH_EPOCHS, TRUSTED_RESEARCH_BATCH, EXTENDED_RESEARCH_RECIPE, EXTENDED_RESEARCH_EPOCHS,
        validate_extended_plan, LOCAL_RESEARCH_RECIPE, LOCAL_MAX_EPOCHS, LOCAL_MAX_BATCH, validate_local_workload,
    )
    from .training_gpu import validate_request as validate_gpu
    from models.ultralytics.train.model_support import resolve_model_target
    from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS

    target = resolve_model_target(plan.model_identity)
    if (not is_trusted_local(value) or value["schema_version"] != 3
            or value.get("artifact_policy", {}).get("schema_version") not in RETAINED_POLICY_VERSIONS
            or value.get("producer_staging", {}).get("inode_limit") != PRODUCTION_STAGING_INODES
            or value.get("recipe_profile") not in (SMOKE_RECIPE, *RESEARCH_RECIPES)
            or target.resource_name not in CHECKPOINTS
            or value["model"] != {"resource_name": target.resource_name,
                                  "checkpoint_input": target.resource_name}
            or value["recipe"] != plan.training_config.to_dict()):
        d._fail("provider_preflight_failed")
    research = value["recipe_profile"] == TRUSTED_RESEARCH_RECIPE
    extended = value["recipe_profile"] == EXTENDED_RESEARCH_RECIPE
    if extended and not historical:
        validate_extended_plan(plan, profile=value["execution_profile"], accelerated="accelerator" in value)
    elif extended and "accelerator" in value:
        d._fail("provider_preflight_failed")
    local=value["recipe_profile"] == LOCAL_RESEARCH_RECIPE
    if local:
        validate_local_workload(len(plan.split_plan.train_member_ids)+len(plan.split_plan.validation_member_ids),plan.training_config.epochs,plan.training_config.batch_size,profile=value["execution_profile"])
    max_epochs = LOCAL_MAX_EPOCHS if local else EXTENDED_RESEARCH_EPOCHS if extended else TRUSTED_RESEARCH_EPOCHS if research else 3
    if (plan.training_config.epochs > max_epochs
            or plan.training_config.batch_size > (LOCAL_MAX_BATCH if local else TRUSTED_RESEARCH_BATCH if research or extended else 2)):
        d._fail("provider_quota_exceeded")
    if "accelerator" in value:
        validate_gpu(value, plan)


def preflight(request):
    from .training_capacity import production_budget
    from .training_gpu import preflight as gpu_preflight
    from .training_initialization import validate_pinned_origin

    value = request.to_dict()
    if not is_trusted_local(value):
        d._fail("provider_preflight_failed")
    budget = production_budget(request)
    name = value["model"]["resource_name"]
    validate_pinned_origin(value["plan"], name, allow_tensor=True)
    from .evaluation import checkpoint_binding
    size, digest = checkpoint_binding(value)
    if [name, size, digest] not in value["files"]:
        d._fail("provider_preflight_failed")
    if "accelerator" in value:
        gpu_preflight(value)
    return budget


def windows_system_environment():
    """Only standard Windows installation paths needed by the pinned runtime/driver."""
    names = ("SystemRoot", "WINDIR", "SystemDrive", "ProgramData", "ProgramFiles",
             "ProgramFiles(x86)", "ProgramW6432")
    values = {name: os.environ[name] for name in names if name in os.environ}
    values["PATH"] = str(Path(values["SystemRoot"]) / "System32")
    return values


def capacity_context(value, profile):
    from .training_capacity import local_research, LOCAL_CONTEXT_PREFIX
    return LOCAL_CONTEXT_PREFIX + profile if local_research(value) else CONTEXT_PREFIX + profile if is_trusted_local(value) else profile


def base_context(context):
    from .training_capacity import LOCAL_CONTEXT_PREFIX
    if type(context) is str and context.startswith(LOCAL_CONTEXT_PREFIX):
        return context[len(LOCAL_CONTEXT_PREFIX):]
    return context[len(CONTEXT_PREFIX):] if type(context) is str and context.startswith(CONTEXT_PREFIX) else context


def trusted_context(context):
    return type(context) is str and context.startswith(CONTEXT_PREFIX)


def scan_stage(path, budget, *, live=False):
    """Bound logical bytes and objects; reject links/reparse points and special files."""
    total = objects = 0
    root = Path(path)
    root_info = root.lstat()
    if not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, "st_file_attributes", 0) & 0x400:
        d._fail("unsafe_path")
    pending = [root]
    while pending:
        parent = pending.pop()
        try:
            listing = os.scandir(parent)
        except FileNotFoundError:
            if live and parent != root:
                continue
            raise
        with listing as entries:
            for entry in entries:
                try:
                    # Windows DirEntry.stat reports zero device/inode/link count.
                    info = os.lstat(entry.path)
                except FileNotFoundError:
                    if live:
                        continue
                    raise
                objects += 1
                if objects > budget.staging_inodes or info.st_dev != root_info.st_dev:
                    d._fail("provider_quota_exceeded")
                if getattr(info, "st_file_attributes", 0) & 0x400:
                    d._fail("unsafe_path")
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    total += info.st_size
                    if total > budget.staging_bytes:
                        d._fail("provider_quota_exceeded")
                else:
                    d._fail("unsafe_path")
    return total


@contextmanager
def open_stage(descriptor):
    from .training_runtime import _pin
    d._fields(descriptor, ("path", "identity"))
    d._identity(descriptor["identity"])
    path = Path(descriptor["path"])
    if not path.is_absolute() or not path.name.startswith("ctl-trusted-stage-"):
        d._fail("runtime_conflict")
    with _pin(path) as directory:
        if directory.identity != descriptor["identity"]:
            d._fail("ownership_unverified")
        yield directory


class TrustedStage:
    """Supervisor-owned scratch; no hard filesystem quota or hostile-writer isolation."""

    def __init__(self, owner, request):
        from contextlib import ExitStack
        from .training_runtime import _pin
        self.owner, self.request = owner, request
        self.budget = preflight(request)
        self._worker_exit = None
        self._cleanup_error = None
        self.closed = False
        self._pins = ExitStack()
        self.path = Path(tempfile.mkdtemp(prefix="ctl-trusted-stage-"))
        try:
            self.directory = self._pins.enter_context(_pin(self.path))
            if shutil.disk_usage(self.path).free < self.budget.peak_bytes:
                d._fail("provider_quota_exceeded")
        except BaseException:
            self._pins.close()
            self.path.rmdir()
            raise

    def descriptor(self):
        self.directory.check()
        return {"path": str(self.path), "identity": self.directory.identity}

    def sample(self):
        self.directory.check()
        return scan_stage(self.path, self.budget, live=True)

    def verify_quiescent(self):
        child = self.owner.child
        if (self.closed or child is None or not child._closed or child.exit_code != 0
                or self._worker_exit != (child.identity["pid"], 0)
                or self.owner.capability._trusted_stage is not self):
            d._fail("ownership_unverified")
        self.directory.check()

    def revoke(self):
        child = self.owner.child
        if child is None or not child._closed or child.exit_code != 0:
            d._fail("ownership_unverified")
        self._worker_exit = (child.identity["pid"], 0)
        self.verify_quiescent()
        scan_stage(self.path, self.budget)

    @contextmanager
    def retained_directory(self):
        self.verify_quiescent()
        yield self.directory
        self.verify_quiescent()

    def close(self, *, require_zero=True):
        if self.closed:
            return
        if self._cleanup_error is not None:
            raise d.TrainingRunError("cancellation_requires_intervention") from self._cleanup_error
        cap = self.owner.capability
        if self.owner.uncertain or (cap.native is not None and not cap.native.closed):
            d._fail("cancellation_requires_intervention")
        if require_zero:
            self.verify_quiescent()
        operation = "verify staging identity"
        try:
            self.directory.check()
            operation = "release staging pin"
            self._pins.close()
            operation = "remove owned staging"
            self._remove_owned_stage()
            if self.path.exists():
                d._fail("cancellation_requires_intervention")
        except (OSError, d.TrainingRunError) as error:
            error.add_note(operation)
            self._cleanup_error = error
            raise d.TrainingRunError("cancellation_requires_intervention") from error
        self.closed = True

    def _remove_owned_stage(self):
        from core.storage.paths import directory_identity

        for attempt in range(len(_SHARING_RETRY_DELAYS) + 1):
            try:
                if attempt and directory_identity(self.path) != self.directory.identity:
                    d._fail("ownership_unverified")
                shutil.rmtree(self.path)
                return
            except OSError as error:
                if getattr(error, "winerror", None) != 32 or attempt == len(_SHARING_RETRY_DELAYS):
                    raise
                time.sleep(_SHARING_RETRY_DELAYS[attempt])


@contextmanager
def reserve_slot():
    """Serialize participating local Trainers (Linux network namespace / Windows session)."""
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w
        k = c.WinDLL("kernel32", use_last_error=True)
        k.CreateMutexW.argtypes = [w.LPVOID, w.BOOL, w.LPCWSTR]
        k.CreateMutexW.restype = w.HANDLE
        k.CloseHandle.argtypes = [w.HANDLE]
        k.CloseHandle.restype = w.BOOL
        handle = k.CreateMutexW(None, False, "Local\\CrackToLabelTrustedTrainer-v1")
        if not handle:
            d._fail("executor_unavailable")
        try:
            if c.get_last_error() == 183:
                d._fail("provider_quota_exceeded")
            yield
        finally:
            if not k.CloseHandle(handle):
                d._fail("cancellation_requires_intervention")
    else:
        from .training_namespace_owner import _reserve_executor_slot
        with _reserve_executor_slot():
            yield


@contextmanager
def hold_stage(owner, request):
    with reserve_slot():
        stage = TrustedStage(owner, request)
        owner.capability._trusted_stage = stage
        try:
            yield stage
        finally:
            stage.close(require_zero=False)

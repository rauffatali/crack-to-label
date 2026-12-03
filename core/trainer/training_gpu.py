"""Trusted WSL CUDA profile for the pinned framework, driver and checkpoints.

The worker inherits a cgroup, staging quotas and the namespace owner's exclusive
slot. Device-wide samples and the framework allocator limit supplement those
kernel limits. The host driver owns the opaque payloads behind the allowed
command numbers and GPU memory outside the framework allocator.
"""

import os
from pathlib import Path
import re
import stat
import subprocess
import time
import uuid as identifiers

from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS, matches

from . import training_run as d
from .training_capacity import SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE, TRUSTED_RESEARCH_EPOCHS


_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
PROFILE = "wsl-cuda-smoke-v1"
TRUSTED_PROFILE = "trusted-local-cuda-smoke-v1"
MAX_BATCH = 2
MAX_EPOCHS = 3
MIN_FREE_MIB = 4096
MIN_TOTAL_MIB = 6144
HOST_MEMORY = 3 << 30
ADDRESS_SPACE = 24 << 30
TASKS = 32
VRAM_FRACTION = 0.375
RUNTIME_LIBRARIES = ("libcuda.so.1", "libdxcore.so", "libnvidia-ml.so.1")
DXG_COMMANDS = (0xc0044705, 0xc00c4749, 0xc0184709, 0xc0184713, 0xc0184736,
                0xc018473e, 0xc0204707, 0xc020470d, 0xc0284704, 0xc030470b,
                0xc0304718, 0xc038470a, 0xc0384734, 0xc0404702, 0xc0484706,
                0xc0484708, 0xc0604710, 0xc068470c)


def driver_files(*, owner=0):
    """Grant only the host-provided CUDA libraries and their actual dependencies."""
    roots = (Path("/usr/lib/wsl/lib"), Path("/usr/lib/wsl/drivers"))
    paths = [roots[0] / name for name in RUNTIME_LIBRARIES]
    for path in roots[1].glob("nv*.inf_amd64_*/*"):
        if path.name in ("libcuda.so.1.1", "libnvdiagclt.so.1", "libnvdxgdmal.so.1", "libnvidia-ml.so.1"):
            paths.append(path)
    if not any(path.name == "libcuda.so.1.1" for path in paths):
        d._fail("executor_unavailable")
    verified = set()
    for path in paths:
        resolved = path.resolve(strict=True)
        if not any(resolved.is_relative_to(root) for root in roots):
            d._fail("executor_unavailable")
        for item in (resolved, *resolved.parents):
            info = item.stat()
            if info.st_uid != owner or info.st_mode & 0o022:
                d._fail("executor_unavailable")
        if not stat.S_ISREG(resolved.stat().st_mode):
            d._fail("executor_unavailable")
        verified.add(resolved)
    return verified


def verify_device(*, owner=0):
    device = Path("/dev/dxg")
    if not stat.S_ISCHR(device.lstat().st_mode) or device.stat().st_uid != owner:
        d._fail("executor_unavailable")
    return device


def _bus(*arguments):
    return subprocess.run(
        ("/usr/bin/busctl", "--address=unix:path=/run/user/" + str(os.getuid()) + "/bus",
         "--timeout=3s", "call", "org.freedesktop.systemd1", "/org/freedesktop/systemd1",
         "org.freedesktop.systemd1.Manager", *arguments),
        cwd="/", env={"LC_ALL": "C"}, stdin=subprocess.DEVNULL,
        capture_output=True, timeout=4, check=True,
    )


class WorkerScope:
    """Place an owned, blocked helper in a transient cgroup before it forks."""

    def __init__(self):
        self.unit = "ctl-trainer-gpu-" + identifiers.uuid4().hex + ".scope"
        self.directory = None

    def attach(self, pid):
        try:
            _bus("StartTransientUnit", "ssa(sv)a(sa(sv))", self.unit, "fail", "3",
                 "PIDs", "au", "1", str(pid), "MemoryMax", "t", str(HOST_MEMORY),
                 "TasksMax", "t", str(TASKS), "0")
        except (OSError, subprocess.SubprocessError, ValueError):
            d._fail("executor_unavailable")
        # A successfully queued systemd job can precede observable cgroup membership.
        until = time.monotonic() + 1
        while time.monotonic() < until:
            try:
                directory = scope_for(pid)
            except d.TrainingRunError as error:
                if error.code != "ownership_unverified":
                    raise
            else:
                if directory.name == self.unit:
                    self.directory = directory
                    return
            time.sleep(0.01)
        d._fail("ownership_unverified")

    def verify(self, pid):
        if self.directory is None or scope_for(pid) != self.directory:
            d._fail("ownership_unverified")

    def stop_and_verify(self):
        """Stop only this creation-owned scope if descendants remain."""
        try:
            self.verify_empty()
            return
        except d.TrainingRunError:
            pass
        try:
            _bus("StopUnit", "ss", self.unit, "fail")
        except (OSError, subprocess.SubprocessError, ValueError):
            self.verify_empty()
            return
        until = time.monotonic() + 3
        while time.monotonic() < until:
            try:
                self.verify_empty()
                return
            except d.TrainingRunError:
                time.sleep(.05)
        self.verify_empty()

    def verify_empty(self):
        if self.directory is None:
            return
        try:
            events = (self.directory / "cgroup.events").read_text(encoding="ascii").splitlines()
        except FileNotFoundError:
            return
        if "populated 0" not in events:
            d._fail("cancellation_requires_intervention")


def scope_for(pid):
    try:
        row = Path(f"/proc/{pid}/cgroup").read_text(encoding="ascii").strip()
        if not row.startswith("0::/"):
            d._fail("ownership_unverified")
        relative = Path(row[4:])
        if (".." in relative.parts
                or not re.fullmatch(r"ctl-trainer-gpu-[0-9a-f]{32}\.scope", relative.name)):
            d._fail("ownership_unverified")
        directory = Path("/sys/fs/cgroup") / relative
        if (int((directory / "memory.max").read_text(encoding="ascii")) != HOST_MEMORY
                or int((directory / "pids.max").read_text(encoding="ascii")) != TASKS):
            d._fail("ownership_unverified")
        return directory
    except (OSError, ValueError):
        d._fail("ownership_unverified")


def selected_uuid():
    import ctypes as c

    if os.name == "nt":
        driver = c.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"))
    else:
        c.CDLL("/usr/lib/wsl/lib/libdxcore.so", mode=c.RTLD_GLOBAL)
        driver = c.CDLL("/usr/lib/wsl/lib/libcuda.so.1", mode=c.RTLD_GLOBAL)
    device, result = c.c_int(), (c.c_ubyte * 16)()
    for api, args in ((driver.cuInit, (0,)), (driver.cuDeviceGet, (c.byref(device), 0)),
                      (driver.cuDeviceGetUuid, (c.byref(result), device))):
        error = api(*args)
        if error:
            os.write(2, f"cuda-driver {api.__name__} status={error}\n".encode("ascii"))
            raise OSError(error, api.__name__)
    return "GPU-" + str(identifiers.UUID(bytes=bytes(result)))


def validate_request(value, plan):
    from .training_workspace import RETAINED_POLICY_VERSIONS
    """Validate locked profile settings as part of the canonical request digest."""
    from models.ultralytics.train.model_support import resolve_model_target

    choice = value["accelerator"]
    if type(choice) is not dict or choice.keys() != {"kind", "device_uuid", "profile"}:
        d._fail("provider_preflight_failed")
    uuid = choice["device_uuid"]
    from .training_trusted_local import is_trusted_local
    trusted = is_trusted_local(value)
    expected_profile = TRUSTED_PROFILE if trusted else PROFILE
    research = trusted and value.get("recipe_profile") == TRUSTED_RESEARCH_RECIPE
    if (choice["kind"] != "cuda" or choice["profile"] != expected_profile
            or type(uuid) is not str or _UUID.fullmatch(uuid) is None):
        d._fail("provider_preflight_failed")
    target = resolve_model_target(plan.model_identity)
    if (target.resource_name not in CHECKPOINTS
            or (not trusted and target.resource_name not in ("yolov8n.pt", "yolov8n-seg.pt"))
            or value["model"] != {"resource_name": target.resource_name,
                                  "checkpoint_input": target.resource_name}
            or value["recipe"] != plan.training_config.to_dict()
            or value.get("recipe_profile") not in ((SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE) if trusted else (SMOKE_RECIPE,))
            or value.get("artifact_policy", {}).get("schema_version") not in RETAINED_POLICY_VERSIONS):
        d._fail("provider_preflight_failed")
    if (plan.training_config.batch_size > MAX_BATCH
            or plan.training_config.epochs > (TRUSTED_RESEARCH_EPOCHS if research else MAX_EPOCHS)):
        d._fail("provider_quota_exceeded")


def preflight(value):
    """Reject untrusted weights and unavailable devices before allocating a worker."""
    name = value["model"]["resource_name"]
    checkpoint = value["plan"]["checkpoint_identity"]
    from .evaluation import checkpoint_binding
    size, digest = checkpoint_binding(value)
    if (not matches(name, checkpoint["byte_count"], checkpoint["sha256"])
            or [name, size, digest] not in value["files"]):
        d._fail("provider_preflight_failed")
    evaluation = value.get("evaluation")
    if evaluation is None:
        minimum_total, minimum_free = model_memory_requirements(
            name, value["recipe"]["batch_size"], value.get("recipe_profile") == TRUSTED_RESEARCH_RECIPE)
    else:
        minimum_total, minimum_free = evaluation_memory_requirements(name, evaluation, size)
    sample(value["accelerator"]["device_uuid"], minimum_free=minimum_free, minimum_total=minimum_total)


def evaluation_memory_requirements(name, evaluation, checkpoint_size):
    settings = evaluation["settings"]
    mib = 1 << 20
    weights = max(CHECKPOINTS[name].byte_count, checkpoint_size)
    # Reserve for feature maps on the batch's input grid and native-resolution mask logits.
    input_area = settings["image_size"] ** 2 * settings["batch_size"]
    input_mib = (2048 * input_area + mib - 1) // mib
    native_area = evaluation.get("max_image_pixels", 0) * settings["max_detections"]
    mask_mib = (6 * native_area + mib - 1) // mib
    model_mib = 12 * ((weights + mib - 1) // mib)
    working_mib = 1536 + model_mib + 96 * settings["batch_size"] + input_mib + mask_mib
    return max(MIN_TOTAL_MIB, (working_mib * 8 + 2) // 3), max(MIN_FREE_MIB, working_mib + 512)


def model_memory_requirements(name, batch, research):
    """Conservative admission estimates within the configured allocator fraction."""
    mib = 1 << 20
    checkpoint_mib = (CHECKPOINTS[name].byte_count + mib - 1) // mib
    working_mib = 1536 + 12 * checkpoint_mib + 96 * batch + (256 if research else 0)
    return max(MIN_TOTAL_MIB, (working_mib * 8 + 2) // 3), max(MIN_FREE_MIB, working_mib + 512)


def sample(uuid, *, minimum_free, minimum_total=MIN_TOTAL_MIB):
    if type(uuid) is not str or _UUID.fullmatch(uuid) is None:
        d._fail("provider_preflight_failed")
    try:
        (observed, total, free), = _query_devices("--id=" + uuid)
    except (OSError, subprocess.SubprocessError, ValueError):
        d._fail("executor_unavailable")
    if observed != uuid or not 0 <= free <= total or total < minimum_total:
        d._fail("executor_unavailable")
    if free < minimum_free:
        d._fail("provider_quota_exceeded")
    return total - free


def _query_devices(*options):
    command = (str(Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe")
               if os.name == "nt" else "/usr/lib/wsl/lib/nvidia-smi")
    environment = {"LC_ALL": "C"}
    if os.name == "nt":
        from .training_trusted_local import windows_system_environment
        environment.update(windows_system_environment())
    probe = subprocess.run(
        (command, *options, "--query-gpu=uuid,memory.total,memory.free", "--format=csv,noheader,nounits"),
        cwd=str(Path(command).parent) if os.name == "nt" else "/", env=environment,
        stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=True,
    )
    rows = []
    for line in probe.stdout.decode("ascii").splitlines():
        uuid, total, free = (cell.strip() for cell in line.split(","))
        total, free = int(total), int(free)
        if not _UUID.fullmatch(uuid) or not 0 <= free <= total:
            raise ValueError("Invalid GPU telemetry")
        rows.append((uuid, total, free))
    return rows


def discover_devices():
    try:
        return _query_devices()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return []

"""Trusted WSL CUDA profile for the pinned framework, driver and checkpoints.

The worker inherits a cgroup, staging quotas and the namespace owner's exclusive
slot. Device-wide samples and the framework allocator limit supplement those
kernel limits. The host driver owns the opaque payloads behind the allowed
command numbers and GPU memory outside the framework allocator.
"""

import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time
import uuid as identifiers

from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS

from . import training_run as d
from .training_capacity import SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE, TRUSTED_RESEARCH_EPOCHS, LOCAL_RESEARCH_RECIPE, LOCAL_MAX_BATCH, LOCAL_MAX_EPOCHS


_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
PROFILE = "wsl-cuda-smoke-v1"
TRUSTED_PROFILE = "trusted-local-cuda-smoke-v1"
MAX_BATCH = 2
MAX_EPOCHS = 3
MIN_FREE_MIB = 4096
MIN_TOTAL_MIB = 6144
HOST_MEMORY = 3 << 30  # Fixed-profile limit; minimum admission budget for local research.
LOCAL_HOST_RESERVE = 2 << 30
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

    def __init__(self, *, memory_limit=HOST_MEMORY):
        if type(memory_limit) is not int or memory_limit < HOST_MEMORY:
            d._fail("provider_quota_exceeded")
        self.memory_limit = memory_limit
        self.unit = "ctl-trainer-gpu-" + identifiers.uuid4().hex + ".scope"
        self.directory = None

    def attach(self, pid):
        try:
            _bus("StartTransientUnit", "ssa(sv)a(sa(sv))", self.unit, "fail", "3",
                 "PIDs", "au", "1", str(pid), "MemoryMax", "t", str(self.memory_limit),
                 "TasksMax", "t", str(TASKS), "0")
        except (OSError, subprocess.SubprocessError, ValueError):
            d._fail("executor_unavailable")
        # A successfully queued systemd job can precede observable cgroup membership.
        until = time.monotonic() + 1
        while time.monotonic() < until:
            try:
                directory = scope_for(pid, memory_limit=self.memory_limit)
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
        if self.directory is None or scope_for(pid, memory_limit=self.memory_limit) != self.directory:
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


def scope_for(pid, *, memory_limit=HOST_MEMORY):
    """Verify the exact controller bound. None is reserved for an admitted
    adaptive worker, which checks a finite host-sized bound before readiness.
    """
    try:
        row = Path(f"/proc/{pid}/cgroup").read_text(encoding="ascii").strip()
        if not row.startswith("0::/"):
            d._fail("ownership_unverified")
        relative = Path(row[4:])
        if (".." in relative.parts
                or not re.fullmatch(r"ctl-trainer-gpu-[0-9a-f]{32}\.scope", relative.name)):
            d._fail("ownership_unverified")
        directory = Path("/sys/fs/cgroup") / relative
        observed = int((directory / "memory.max").read_text(encoding="ascii"))
        if memory_limit is None:
            physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if not HOST_MEMORY <= observed <= physical:
                d._fail("ownership_unverified")
        elif observed != memory_limit:
            d._fail("ownership_unverified")
        if int((directory / "pids.max").read_text(encoding="ascii")) != TASKS:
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
    local=trusted and value.get("recipe_profile")==LOCAL_RESEARCH_RECIPE
    research = trusted and value.get("recipe_profile") in (TRUSTED_RESEARCH_RECIPE,LOCAL_RESEARCH_RECIPE)
    if (choice["kind"] != "cuda" or choice["profile"] != expected_profile
            or type(uuid) is not str or _UUID.fullmatch(uuid) is None):
        d._fail("provider_preflight_failed")
    target = resolve_model_target(plan.model_identity)
    if (target.resource_name not in CHECKPOINTS
            or (not trusted and target.resource_name not in ("yolov8n.pt", "yolov8n-seg.pt"))
            or value["model"] != {"resource_name": target.resource_name,
                                  "checkpoint_input": target.resource_name}
            or value["recipe"] != plan.training_config.to_dict()
            or value.get("recipe_profile") not in ((SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE, LOCAL_RESEARCH_RECIPE) if trusted else (SMOKE_RECIPE,))
            or value.get("artifact_policy", {}).get("schema_version") not in RETAINED_POLICY_VERSIONS):
        d._fail("provider_preflight_failed")
    if (plan.training_config.batch_size > (LOCAL_MAX_BATCH if local else MAX_BATCH)
            or plan.training_config.epochs > (LOCAL_MAX_EPOCHS if local else TRUSTED_RESEARCH_EPOCHS if research else MAX_EPOCHS)):
        d._fail("provider_quota_exceeded")


def uses_local_cuda_policy(value):
    """Explicit v3 research settings select the new policy, not older records."""
    return (value.get("execution_profile")=="trusted-local-v1"
            and value.get("recipe_profile")==LOCAL_RESEARCH_RECIPE
            and "evaluation" not in value and "accelerator" in value
            and (value.get("plan",{}).get("research_settings") or {}).get("schema_version")==3)


def host_memory_limit(value):
    """Choose the native process-group limit from live host RAM at launch.

    The existing three-GiB admission charge is a minimum for explicit v3
    trusted-local CUDA training, not its maximum. The controller retains
    two GiB of measured available RAM for other host work. Historical and
    restricted profiles, CPU scopes and independent evaluations are unchanged.
    """
    if not uses_local_cuda_policy(value):
        return HOST_MEMORY
    import psutil

    memory = psutil.virtual_memory()
    if not 0 <= memory.available <= memory.total:
        d._fail("provider_quota_exceeded")
    mib = 1 << 20
    limit = ((memory.available - LOCAL_HOST_RESERVE) // mib) * mib
    if limit < HOST_MEMORY:
        d._fail("provider_quota_exceeded")
    return limit


def allocator_fraction(value):
    # The ordinary PyTorch allocator is used for new trusted local training.
    # Older training and independent evaluation retain their original bound.
    return None if uses_local_cuda_policy(value) else VRAM_FRACTION


def local_cuda_estimate_mib(name, batch, image_size):
    """Advisory total free-memory estimate, never a proof of fit.

    Anchor: one-class YOLOv8n FP32 at 320/batch4, RTX3060, torch 2.8,
    312 MiB peak reserved (12 disposable images, two complete epochs,
    validation and checkpoint publication); synthetic probe reserved 266 MiB.
    Double the observed allocator cost, add context/validation headroom
    and a conservative model-size and segmentation adjustment. AMP is
    deliberately not credited with savings across the model catalog; the
    corresponding native AMP run reserved 184 MiB, but other workloads vary.
    """
    mib=1<<20
    weights=CHECKPOINTS[name].byte_count
    scale=max(1., math.sqrt(weights / CHECKPOINTS["yolov8n.pt"].byte_count))
    task=2 if name.endswith("-seg.pt") else 1
    dynamic=2*312 * (batch/4) * (image_size/320)**2 * scale * task
    return 1536 + 12*((weights+mib-1)//mib) + math.ceil(dynamic)


def local_cuda_minimums():
    # A detected device with nonzero available memory can attempt training.
    # Estimates and available memory displayed in Configure are advisory.
    return (1,1)


def preflight(value):
    """Reject untrusted weights and unavailable devices before allocating a worker."""
    name = value["model"]["resource_name"]
    from .training_initialization import validate_pinned_origin
    validate_pinned_origin(value["plan"], name)
    from .evaluation import checkpoint_binding
    size, digest = checkpoint_binding(value)
    if [name, size, digest] not in value["files"]:
        d._fail("provider_preflight_failed")
    evaluation = value.get("evaluation")
    if uses_local_cuda_policy(value):
        minimum_total,minimum_free=local_cuda_minimums()
    elif evaluation is None:
        minimum_total, minimum_free = model_memory_requirements(
            name, value["recipe"]["batch_size"], value.get("recipe_profile") in (TRUSTED_RESEARCH_RECIPE,LOCAL_RESEARCH_RECIPE),
            image_size=_training_size(value))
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


def _training_size(value):
    from .training_research_settings import effective_image_size
    settings = value["plan"].get("research_settings")
    return effective_image_size(settings) if settings and settings["schema_version"] in (2,3) else 160


def training_working_memory_mib(name, batch, research, *, image_size=160):
    """Conservative additional feature-grid charge; native limits remain authoritative."""
    mib = 1 << 20
    checkpoint_mib = (CHECKPOINTS[name].byte_count + mib - 1) // mib
    additional_pixels = max(0, image_size * image_size - 160 * 160) * batch
    grid_mib = (2048 * additional_pixels + mib - 1) // mib
    return 1536 + 12 * checkpoint_mib + 96 * batch + (256 if research else 0) + grid_mib


def model_memory_requirements(name, batch, research, *, image_size=160):
    """Conservative admission estimates within the configured allocator fraction."""
    working_mib = training_working_memory_mib(name, batch, research, image_size=image_size)
    return max(MIN_TOTAL_MIB, (working_mib * 8 + 2) // 3), max(MIN_FREE_MIB, working_mib + 512)


def sample(uuid, *, minimum_free, minimum_total=MIN_TOTAL_MIB):
    if type(uuid) is not str or _UUID.fullmatch(uuid) is None:
        d._fail("provider_preflight_failed")
    try:
        (observed, total, free), = _query_devices("--id=" + uuid)
    except (OSError, subprocess.SubprocessError, ValueError):
        d._fail("executor_unavailable")
    if observed != uuid or not 0 <= free <= total:
        d._fail("executor_unavailable")
    from .preparation_diagnostics import with_failure
    facts = {"required_total_mib": minimum_total, "required_free_mib": minimum_free,
             "total_mib": total, "free_mib": free}
    if total < minimum_total:
        raise with_failure(d.TrainingRunError("executor_unavailable"), "gpu_memory", **facts) from None
    if free < minimum_free:
        raise with_failure(d.TrainingRunError("provider_quota_exceeded"), "gpu_memory", **facts) from None
    return total - free


def _query_devices(*options, include_names=False):
    command = (str(Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe")
               if os.name == "nt" else "/usr/lib/wsl/lib/nvidia-smi")
    environment = {"LC_ALL": "C"}
    if os.name == "nt":
        from .training_trusted_local import windows_system_environment
        environment.update(windows_system_environment())
    fields = "uuid,memory.total,memory.free" + (",name" if include_names else "")
    probe = subprocess.run(
        (command, *options, "--query-gpu=" + fields, "--format=csv,noheader,nounits"),
        cwd=str(Path(command).parent) if os.name == "nt" else "/", env=environment,
        stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=True,
    )
    rows = []
    for line in probe.stdout.decode("ascii").splitlines():
        cells = [cell.strip() for cell in line.split(",", 3)] if include_names else [cell.strip() for cell in line.split(",")]
        uuid, total, free = cells[:3] if include_names else cells
        total, free = int(total), int(free)
        if not _UUID.fullmatch(uuid) or not 0 <= free <= total:
            raise ValueError("Invalid GPU telemetry")
        if include_names:
            name = cells[3] if len(cells) == 4 else ""
            # Presentation only: an unavailable name must not affect admission.
            name = name if 0 < len(name) <= 128 and name.isascii() and name.isprintable() and name != "[N/A]" else None
            rows.append((uuid, total, free, name))
        else:
            rows.append((uuid, total, free))
    return rows


def discover_devices(*, include_names=False):
    if include_names:
        try:
            return _query_devices(include_names=True)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            # Preserve the established numeric telemetry probe if a driver
            # cannot provide descriptive names.
            return [(*row, None) for row in discover_devices()]
    try:
        return _query_devices()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return []

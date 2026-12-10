"""Creation-bound recovery witnesses. No PID-based stop or synthetic exit code."""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import sys
import secrets

from . import training_run as d

RECEIPT = "recovery-cessation.json"


def validate_watch(value):
    if type(value) is not dict:
        d._fail()
    method = value.get("method")
    if method == "windows_job":
        d._fields(value, ("method", "secret_sha256", "receipt_identity", "controller_identity"))
        d._sha(value["secret_sha256"])
        d._identity(value["receipt_identity"])
        d._worker(value["controller_identity"])
        if any(value[key]["platform"] != "windows" for key in ("receipt_identity", "controller_identity")):
            d._fail()
    elif method == "linux_cgroup":
        d._fields(value, ("method", "controller_identity", "scope", "scope_identity",
                          "parent_identity", "root_identity", "cgroup_namespace", "mount_namespace"))
        d._worker(value["controller_identity"])
        for key in ("scope_identity", "parent_identity", "root_identity"):
            d._identity(value[key])
            if value[key]["platform"] != "linux":
                d._fail()
        if value["controller_identity"]["platform"] != "linux":
            d._fail()
        parts = value["scope"]
        if (type(parts) is not list or not 1 <= len(parts) <= 16
                or any(type(part) is not str or not re.fullmatch(r"[A-Za-z0-9_@.-]{1,255}", part)
                       or part in (".", "..") for part in parts)
                or not re.fullmatch(r"ctl-trainer-gpu-[0-9a-f]{32}\.scope", parts[-1])):
            d._fail()
        for key in ("cgroup_namespace", "mount_namespace"):
            d._decimal(value[key], 1, 2**64-1)
    else:
        d._fail()


def watch_digest(run, watch=None):
    launch = run["launch"]
    watch = launch["recovery_watch"] if watch is None else watch
    validate_watch(watch)
    return hashlib.sha256(d._canonical({
        "domain": "ctl-trainer-recovery-watch-v1", "run_id": run["run_id"],
        "store_id": run["store_id"], "scope_id": run["scope_id"],
        "request_sha256": run["executor_identity"]["request_sha256"],
        "nonce": launch["nonce"], "controller_id": launch["controller_id"],
        "worker": launch["worker_identity"], "watch": watch,
    })).hexdigest()


def receipt_bytes(run, secret, watch=None):
    d._sha(secret)
    return d._canonical({"schema_version": 1, "method": "windows_job_empty",
                         "watch_sha256": watch_digest(run, watch), "secret": secret})


def verify_receipt(run, raw):
    """Only the witness receives the unreleased preimage of the commitment."""
    try:
        value = d._decode(raw, limit=1024)
        d._fields(value, ("schema_version", "method", "watch_sha256", "secret"))
        d._sha(value["secret"])
        watch = run["launch"]["recovery_watch"]
        return (hashlib.sha256(bytes.fromhex(value["secret"])).hexdigest() == watch["secret_sha256"]
                and raw == receipt_bytes(run, value["secret"]))
    except (d.TrainingRunError, ValueError, KeyError, TypeError):
        return False


def _linux_namespace(name):
    return str(os.stat("/proc/self/ns/" + name).st_ino)


def _linux_watch(owner, run):
    from . import training_runtime as runtime
    from . import training_process_linux as native
    scope = owner.child._native.scope
    scope.verify(run["launch"]["worker_identity"]["pid"])
    root = Path("/sys/fs/cgroup")
    parts = list(scope.directory.relative_to(root).parts)
    with runtime._pin(root) as directory, ExitStack() as stack:
        parent = directory
        for part in parts[:-1]:
            parent = stack.enter_context(parent.child(part))
        with parent.child(parts[-1]) as group:
            watch = {"method": "linux_cgroup", "controller_identity": native._identity(os.getpid()),
                     "scope": parts, "scope_identity": group.identity, "parent_identity": parent.identity,
                     "root_identity": directory.identity, "cgroup_namespace": _linux_namespace("cgroup"),
                     "mount_namespace": _linux_namespace("mnt")}
    validate_watch(watch)
    return watch


def register(owner, run):
    """Called after verified ready, before worker admission; never adopts a worker."""
    from . import training_runtime as runtime
    owner.capability._check()
    wire = run.to_dict()
    if sys.platform == "linux":
        return _linux_watch(owner, wire)
    if sys.platform != "win32":
        d._fail("executor_unavailable")
    from . import training_recovery_watch_windows as native
    directory = owner.capability._directories[-1]
    with directory.file(RECEIPT, os.O_RDWR | os.O_CREAT | os.O_EXCL) as fd:
        secret = secrets.token_hex(32)
        watch = {"method": "windows_job", "secret_sha256": hashlib.sha256(bytes.fromhex(secret)).hexdigest(),
                 "receipt_identity": runtime._identity(os.fstat(fd)),
                 "controller_identity": native.current_identity()}
        validate_watch(watch)
        watcher = native.start(owner.child._native, wire["launch"]["worker_identity"],
                               fd, receipt_bytes(wire, secret, watch), owner.timing.training + 300)
        owner.stack.callback(native.join, watcher)
    return watch


def observe(store, run):
    """Positive group cessation only, under the caller's existing executor lease."""
    from . import training_runtime as runtime
    wire = run.to_dict()
    watch = wire["launch"].get("recovery_watch")
    if watch is None:
        return False
    validate_watch(watch)
    if watch["method"] == "windows_job":
        if sys.platform != "win32":
            return False
        with runtime._pin(runtime._store(store)) as root, root.child("data") as data, data.child(run.run_id) as directory:
            runtime._owner(directory, wire)
            return verify_receipt(wire, directory.read(RECEIPT, expected_identity=watch["receipt_identity"]))
    if sys.platform != "linux":
        return False
    from . import training_process_linux as native
    if (native._identity(os.getpid())["boot_id"] != watch["controller_identity"]["boot_id"]
            or _linux_namespace("cgroup") != watch["cgroup_namespace"]
            or _linux_namespace("mnt") != watch["mount_namespace"]):
        return False
    with runtime._pin(Path("/sys/fs/cgroup")) as root, ExitStack() as stack:
        if root.identity != watch["root_identity"]:
            return False
        parent = root
        for part in watch["scope"][:-1]:
            parent = stack.enter_context(parent.child(part))
        if parent.identity != watch["parent_identity"]:
            return False
        name = watch["scope"][-1]
        try:
            group = stack.enter_context(parent.child(name))
        except FileNotFoundError:
            # A cgroup can only be removed once empty. The original mount and
            # parent must still be pinned; a changed namespace is not absence.
            parent.check()
            return True
        if group.identity != watch["scope_identity"]:
            return False
        with group.file("cgroup.events", os.O_RDONLY) as fd:
            raw = os.read(fd, 4097)
            if len(raw) > 4096:
                return False
        return raw.splitlines().count(b"populated 0") == 1 and b"populated 1" not in raw.splitlines()

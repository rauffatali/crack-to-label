"""Creation-owned Linux namespace helper and detached staging custody."""

import array
from contextlib import contextmanager
import ctypes
import errno
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import stat
import struct
import sys
import threading
import time

from . import training_run as d
from .training_capacity import (
    EXTENDED_STAGING, PRODUCTION_RUNTIME_LIMIT_SECONDS, PRODUCTION_STAGING_BYTES, PRODUCTION_STAGING_INODES, PRODUCTION_TIMING,
    production_budget,
)


_MOUNT_FLAGS = 2 | 4 | 8  # nosuid, nodev, noexec
_MS_PRIVATE_RECURSIVE = 0x40000 | 0x4000
_MOVE_MOUNT_EMPTY_PATHS = 0x04 | 0x40
STAGING_PATH = "/mnt"
_CREDENTIALS = struct.Struct("=iII")
_HANDOFF_BYTES = 32
# Cross-process exclusion for participants in the same Linux network namespace.
_SLOT_ADDRESS = b"\x00crack-to-label.production-staging.v1"
_TERMINATION_GRACE = PRODUCTION_TIMING.cleanup
_STARTUP_TIMEOUT = 10
_LAUNCH_BYTES = 8192
_EXIT_STATUS = struct.Struct("!i")


def _reserve_executor_slot():
    slot = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        slot.bind(_SLOT_ADDRESS)
    except OSError as error:
        slot.close()
        if error.errno == errno.EADDRINUSE:
            d._fail("provider_quota_exceeded")
        raise
    return slot


def _check_free_capacity(directory_fd, budget):
    disk = os.fstatvfs(directory_fd)
    if disk.f_bavail * disk.f_frsize < budget.retained_bytes or disk.f_favail < 6:
        d._fail("provider_quota_exceeded")
    with open("/proc/meminfo", "rb") as stream:
        encoded = stream.read(16385)
    if len(encoded) > 16384:
        d._fail("executor_unavailable")
    available = [line.split() for line in encoded.splitlines() if line.startswith(b"MemAvailable:")]
    if (len(available) != 1 or len(available[0]) != 3 or available[0][2] != b"kB"
            or not available[0][1].isdigit()):
        d._fail("executor_unavailable")
    memory = budget.staging_bytes + budget.stream_buffer_bytes + budget.adapter_buffer_bytes + budget.process_memory_bytes
    if int(available[0][1]) * 1024 < memory:
        d._fail("provider_quota_exceeded")


@contextmanager
def hold_production_namespace(request, run, workspace, *, deadline, runtime_seconds=7200):
    """Spend a pre-launch runtime's staging authority once."""
    from .training_runtime import VerifiedRuntime
    from .training_workspace import Workspace

    if sys.platform != "linux" or type(workspace) is not Workspace or type(run) is not d.TrainingRun:
        d._fail("executor_unavailable")
    runtime = workspace._runtime
    if type(runtime) is not VerifiedRuntime or runtime.execution_kind != d.PROVIDER_KIND:
        d._fail("runtime_conflict")
    budget = production_budget(request)
    wire = run.to_dict()
    launch = wire["launch"]
    if (run.state != "STARTING" or launch is None or launch["worker_identity"] is not None
            or runtime._used or runtime._namespace_mount is not None
            or runtime.request_sha256 != request.sha256
            or (wire["run_id"], wire["store_id"], wire["scope_id"], launch["nonce"], launch["controller_id"]) !=
               tuple(runtime._binding[key] for key in ("run_id", "store_id", "scope_id", "launch_nonce", "controller_id"))
            or wire["plan"] != request.to_dict()["plan"] or runtime._store.get(run.run_id) != run):
        d._fail("run_conflict")
    rows = workspace.check()
    if any(name != "owner.json" and not name.startswith("inputs/") for name, _, _ in rows):
        d._fail("cancellation_requires_intervention")
    binding = d._canonical({"launch": runtime._binding, "request_sha256": request.sha256,
                            "revision": run.revision, "workspace": workspace._directory.identity,
                            "profile": budget.profile})
    challenge = hashlib.sha256(secrets.token_bytes(32) + binding).digest()
    scope = None
    if "accelerator" in request.to_dict():
        from .training_gpu import WorkerScope
        scope = WorkerScope()
    owner = _NamespaceMount(challenge, deadline, runtime_seconds=runtime_seconds, staging_bytes=budget.staging_bytes,
                            worker_scope=scope,
                            capacity_check=partial(_check_free_capacity, workspace._directory.fd, budget))
    try:
        with owner:
            runtime._namespace_mount = owner
            runtime._check()
            if runtime._store.get(run.run_id) != run:
                d._fail("run_conflict")
            yield owner
    finally:
        if owner._pidfd is not None:
            runtime._namespace_mount = owner


def _namespace_identity(names=("user", "mnt", "pid_for_children")):
    return tuple(os.readlink(f"/proc/self/ns/{name}") for name in names)


def enter_provider(parent):
    """Verify the outside parent and drop namespace powers before accepting input."""
    import fcntl
    from .training_process_linux import _identity, _read

    def worker_pid():
        status = dict(row.split(b":", 1) for row in _read("/proc/self/status", 65536).splitlines()
                      if b":" in row)
        pids = [int(value) for value in status[b"NSpid"].split()]
        if (len(pids) < 2 or pids[-1] != os.getpid() or pids[-1] < 2
                or int(status[b"PPid"]) != parent["pid"] or _identity(parent["pid"]) != parent):
            d._fail("ownership_unverified")
        return pids[0]

    pid = worker_pid()
    mount, quota = os.fstat(5), os.fstatvfs(5)
    named_mount = os.stat(STAGING_PATH, follow_symlinks=False)
    if (not stat.S_ISDIR(mount.st_mode) or stat.S_IMODE(mount.st_mode) != 0o700
            or (mount.st_dev, mount.st_ino) != (named_mount.st_dev, named_mount.st_ino)
            or not fcntl.fcntl(5, fcntl.F_GETFL) & os.O_PATH
            or quota.f_frsize * quota.f_blocks not in (PRODUCTION_STAGING_BYTES, *EXTENDED_STAGING)
            or quota.f_files != PRODUCTION_STAGING_INODES or quota.f_flag & _MOUNT_FLAGS != _MOUNT_FLAGS):
        d._fail("ownership_unverified")
    os.set_inheritable(5, False)
    api = ctypes.CDLL(None, use_errno=True)
    _checked(api.prctl(1, signal.SIGKILL, 0, 0, 0), "parent-death signal")
    _checked(api.prctl(38, 1, 0, 0, 0), "no new privileges")
    _checked(api.prctl(28, 3, 0, 0, 0), "lock root capability semantics")
    _checked(api.prctl(47, 4, 0, 0, 0), "clear ambient capabilities")
    last = int(_read("/proc/sys/kernel/cap_last_cap", 8))
    if not 0 <= last < 64:
        d._fail("executor_unavailable")
    for capability in range(last + 1):
        _checked(api.prctl(24, capability, 0, 0, 0), "drop bounding capability")
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)
    empty = (ctypes.c_uint32 * 6)()
    _checked(api.capset(header, empty), "remove effective, permitted and inheritable capabilities")
    if worker_pid() != pid:
        d._fail("ownership_unverified")
    return _identity(pid)


def _checked(result, action):
    if result < 0:
        raise OSError(ctypes.get_errno(), action)
    return result


def _create_detached_mount(staging_bytes=PRODUCTION_STAGING_BYTES):
    uid, gid = os.geteuid(), os.getegid()
    if sys.platform != "linux" or os.uname().machine != "x86_64" or uid == 0:
        d._fail("executor_unavailable")
    namespaces = ("user", "mnt")
    before = _namespace_identity(namespaces)
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS | os.CLONE_NEWPID)
    for key, value in (("uid_map", f"0 {uid} 1\n"), ("setgroups", "deny\n"), ("gid_map", f"0 {gid} 1\n")):
        with open(f"/proc/self/{key}", "w", encoding="ascii") as stream:
            stream.write(value)
    if any(old == new for old, new in zip(before, _namespace_identity(namespaces), strict=True)):
        d._fail("ownership_unverified")
    api = ctypes.CDLL(None, use_errno=True)
    api.syscall.restype = ctypes.c_long
    config = _checked(api.syscall(430, b"tmpfs", 1), "fsopen")
    try:
        for key, value in ((b"size", str(staging_bytes).encode("ascii")),
                           (b"nr_inodes", str(PRODUCTION_STAGING_INODES).encode("ascii")), (b"mode", b"0700")):
            _checked(api.syscall(431, config, 1, key, value, 0), "fsconfig option")
        _checked(api.syscall(431, config, 6, None, None, 0), "fsconfig create")
        return _checked(api.syscall(432, config, 1, _MOUNT_FLAGS), "fsmount")
    finally:
        os.close(config)


def _attach_staging(mount):
    api = ctypes.CDLL(None, use_errno=True)
    api.syscall.restype = ctypes.c_long
    target = os.fsencode(STAGING_PATH)
    target_fd = os.open(STAGING_PATH, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        # A writable canonical path is needed by framework path normalization.
        _checked(api.mount(None, b"/", None, ctypes.c_ulong(_MS_PRIVATE_RECURSIVE), None), "private mount propagation")
        _checked(api.syscall(429, mount, b"", target_fd, b"", _MOVE_MOUNT_EMPTY_PATHS), "attach private staging")
        expected, attached = os.fstat(mount), os.stat(target, follow_symlinks=False)
        if (expected.st_dev, expected.st_ino) != (attached.st_dev, attached.st_ino):
            d._fail("ownership_unverified")
    finally:
        os.close(target_fd)


@contextmanager
def _hold_namespace_init(channel, mount, runtime_seconds):
    from .training_launch_linux import _PidfdProcess

    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        pid = os.fork()
        if pid == 0:
            code = 2
            try:
                parent.close()
                channel.close()
                os.close(mount)
                child.settimeout(runtime_seconds + _TERMINATION_GRACE)
                if os.getpid() == 1 and child.send(b"1") == 1 and child.recv(1) == b"":
                    code = 0
            finally:
                os._exit(code)
        try:
            pidfd = os.pidfd_open(pid, 0)
        except BaseException:
            # Only the single-threaded helper can reap this direct child.
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            raise
        process = _PidfdProcess(pidfd, None)
        try:
            child.close()
            parent.settimeout(1)
            if parent.recv(2) != b"1":
                d._fail("ownership_unverified")
            yield pidfd
        finally:
            parent.close()
            try:
                status = process.wait(1)
            except TimeoutError:
                try:
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                status = process.wait(1)
            finally:
                os.close(pidfd)
            if status != 0:
                d._fail("cancellation_requires_intervention")


def _helper_main():
    """Run only as the fixed pidfd-spawned helper."""
    from .training_probe_worker import _linux_parent

    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        return 2
    if len(sys.argv) != 7 or sys.argv[1:4] != ["linux", "3", "4"]:
        return 2
    _linux_parent(int(sys.argv[4]), sys.argv[5], sys.argv[6])
    with socket.socket(fileno=3) as channel:
        channel.settimeout(_STARTUP_TIMEOUT)
        if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_SEQPACKET:
            return 2
        with socket.socket(fileno=os.dup(4)) as slot:
            if slot.family != socket.AF_UNIX or slot.type != socket.SOCK_DGRAM or slot.getsockname() != _SLOT_ADDRESS:
                return 2
        packet = channel.recv(_HANDOFF_BYTES + 9)
        if len(packet) != _HANDOFF_BYTES + 8:
            return 2
        challenge = packet[:_HANDOFF_BYTES]
        runtime_seconds, staging_bytes = struct.unpack("!II", packet[_HANDOFF_BYTES:])
        if (not 1 <= runtime_seconds <= PRODUCTION_RUNTIME_LIMIT_SECONDS
                or staging_bytes not in (PRODUCTION_STAGING_BYTES, *EXTENDED_STAGING)):
            return 2
        try:
            mount = _create_detached_mount(staging_bytes)
        except OSError as error:
            channel.send(b"E" + struct.pack("=i", error.errno or errno.EIO))
            return 2
        try:
            with _hold_namespace_init(channel, mount, runtime_seconds) as init:
                rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [mount, init]))]
                if channel.sendmsg([challenge], rights) != len(challenge):
                    return 2
                channel.settimeout(runtime_seconds)
                return _serve_provider(channel, challenge, mount, runtime_seconds)
        finally:
            os.close(mount)


@contextmanager
def _packet(channel, maximum):
    from .training_launch_linux import _close_owned_fds

    width = array.array("i").itemsize
    data, messages, flags, _ = channel.recvmsg(
        maximum, socket.CMSG_SPACE(8 * width) + socket.CMSG_SPACE(_CREDENTIALS.size),
        socket.MSG_CMSG_CLOEXEC)
    fds, credentials = [], []
    invalid = bool(flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC))
    try:
        for level, kind, value in messages:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                complete = len(value) - len(value) % width
                descriptors = array.array("i")
                descriptors.frombytes(value[:complete])
                fds.extend(descriptors)
                invalid |= len(value) != complete
            elif level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and len(value) == _CREDENTIALS.size:
                credentials.append(_CREDENTIALS.unpack(value))
            else:
                invalid = True
        if invalid:
            d._fail("ownership_unverified")
        yield data, fds, credentials
    finally:
        _close_owned_fds(fds)


def _stop_provider(process):
    try:
        signal.pidfd_send_signal(process.pidfd, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(_TERMINATION_GRACE)


def _serve_provider(channel, challenge, mount, runtime_seconds):
    from .training_launch_linux import _atomic_spawn
    from .training_process_linux import _identity

    process = None
    try:
        with _packet(channel, _LAUNCH_BYTES) as (data, fds, credentials):
            if not data and not fds and not credentials:
                return 0
            if data[:_HANDOFF_BYTES] != challenge or credentials or len(fds) != 3:
                d._fail("ownership_unverified")
            command = json.loads(data[_HANDOFF_BYTES:])
            if (type(command) is not list or len(command) != 6
                    or any(type(arg) is not str or "\x00" in arg for arg in command)
                    or command[1:5] != ["-I", "-S", "-B", "-u"]
                    or not all(Path(command[index]).is_absolute() for index in (0, 5))
                    or not os.path.samefile(command[0], sys.executable)
                    or not all(stat.S_ISFIFO(os.fstat(fd).st_mode) for fd in fds)):
                d._fail("ownership_unverified")
            _attach_staging(mount)
            process = _atomic_spawn(command, *fds, _identity(os.getpid()), namespace_mount_fd=mount)
        rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [process.pidfd]))]
        if channel.sendmsg([challenge + b"P"], rights) != _HANDOFF_BYTES + 1:
            d._fail("ownership_unverified")
        readable, _, _ = select.select([process.pidfd, channel], [], [], runtime_seconds)
        if process.pidfd not in readable:
            _stop_provider(process)
            return 0 if channel in readable and channel.recv(1) == b"" else 2
        code = process.wait(_TERMINATION_GRACE)
        channel.sendall(challenge + b"X" + _EXIT_STATUS.pack(code))
        return 0 if channel.recv(1) == b"" else 2
    finally:
        if process is not None:
            try:
                if process.returncode is None:
                    _stop_provider(process)
            finally:
                os.close(process.pidfd)


def _receive_mount(channel, expected, challenge, staging_bytes=PRODUCTION_STAGING_BYTES):
    import fcntl

    with _packet(channel, _HANDOFF_BYTES + 1) as (data, fds, credentials):
        if credentials == [expected] and not fds and len(data) == 5 and data[:1] == b"E":
            raise OSError(struct.unpack("=i", data[1:])[0], "namespace helper mount allocation")
        if credentials != [expected] or len(fds) != 2 or data != challenge:
            d._fail("ownership_unverified")
        fd, init = fds
        info, quota = os.fstat(fd), os.fstatvfs(fd)
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != expected[1]
                or stat.S_IMODE(info.st_mode) != 0o700
                or not fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_PATH or os.get_inheritable(fd)
                or quota.f_frsize * quota.f_blocks != staging_bytes
                or quota.f_files != PRODUCTION_STAGING_INODES
                or quota.f_flag & _MOUNT_FLAGS != _MOUNT_FLAGS):
            d._fail("ownership_unverified")
        from .training_producer_staging import _DisposableResource

        if (os.get_inheritable(init) or os.readlink(f"/proc/self/fd/{init}") != "anon_inode:[pidfd]"
                or _DisposableResource._terminal(init, 0)
                or _DisposableResource._parent_and_namespace_pid(_DisposableResource._pidfd_pid(init))
                   != (expected[0], 1)):
            d._fail("ownership_unverified")
        fds.clear()
        return fd, init


class _ProviderProcess:
    def __init__(self, owner, pidfd, pid):
        self._owner, self.pidfd, self.pid = owner, pidfd, pid
        self.returncode = None

    def wait(self, timeout):
        from .training_launch_linux import _wait_fd

        if self.returncode is None:
            deadline = time.monotonic() + timeout
            _wait_fd(self.pidfd, select.POLLIN, deadline)
            channel = self._owner._channel
            if channel is None:
                d._fail("cancellation_requires_intervention")
            expected = self._owner._challenge + b"X"
            channel.settimeout(max(.001, deadline - time.monotonic()))
            with _packet(channel, len(expected) + _EXIT_STATUS.size) as (data, fds, credentials):
                if (credentials != [self._owner._credentials] or fds or not data.startswith(expected)
                        or len(data) != len(expected) + _EXIT_STATUS.size):
                    d._fail("cancellation_requires_intervention")
                code, = _EXIT_STATUS.unpack(data[len(expected):])
                if not -64 <= code <= 255:
                    d._fail("cancellation_requires_intervention")
                self.returncode = code
                self._owner._worker_exit = (self.pid, code)
        return self.returncode


class _NamespaceMount:
    """Own the helper pidfd and staging fd until the caller closes custody."""

    def __init__(self, challenge, deadline, *, runtime_seconds=7200, capacity_check=None,
                 staging_bytes=PRODUCTION_STAGING_BYTES, worker_scope=None):
        if type(challenge) is not bytes or len(challenge) != _HANDOFF_BYTES:
            d._fail("provider_preflight_failed")
        d._integer(runtime_seconds, 1, PRODUCTION_RUNTIME_LIMIT_SECONDS)
        self._challenge, self._deadline = challenge, deadline
        self._runtime_seconds, self._capacity_check = runtime_seconds, capacity_check
        self._staging_bytes = staging_bytes
        self._thread = threading.get_ident()
        self._worker_scope = worker_scope
        self.process = self._channel = self.mount_fd = None
        self._slot = None
        self._pidfd = self.init_pidfd = None
        self._mounted_identity = None
        self._revoked = False
        self._launch_attempted = False
        self._credentials = None
        self._worker_exit = None

    def __enter__(self):
        from . import training_launch_linux as launch, training_process_linux as identity
        from .training_executor import _deadline, _worker_command

        if self._thread != threading.get_ident() or self.process is not None or sys.platform != "linux":
            d._fail("executor_unavailable")
        _deadline(self._deadline)
        before = _namespace_identity()
        root = str(Path(__file__).resolve(strict=True).parents[2])
        entry = (f"import sys; sys.path.insert(0, {root!r}); "
                 "from core.trainer.training_namespace_owner import _helper_main; "
                 "raise SystemExit(_helper_main())")
        command = _worker_command()[:-1] + ["-c", entry]
        try:
            self._slot = _reserve_executor_slot()
            if self._capacity_check is not None:
                self._capacity_check()
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self._channel = parent
            with child, open(os.devnull, "wb", buffering=0) as diagnostic:
                parent.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
                self.process = launch._atomic_spawn(command, child.fileno(), self._slot.fileno(), diagnostic.fileno(),
                                                    identity._identity(os.getpid()))
                self._pidfd = self.process.pidfd
            if self._worker_scope is not None:
                self._worker_scope.attach(self.process.pid)
            expected = (self.process.pid, os.geteuid(), os.getegid())
            self._credentials = expected
            _deadline(self._deadline)
            parent.settimeout(self._deadline - time.monotonic())
            parent.sendall(self._challenge + struct.pack("!II", self._runtime_seconds, self._staging_bytes))
            self.mount_fd, self.init_pidfd = _receive_mount(parent, expected, self._challenge, self._staging_bytes)
            info = os.fstat(self.mount_fd)
            self._mounted_identity = (info.st_dev, info.st_ino)
            if not identity._alive(self._pidfd) or _namespace_identity() != before:
                d._fail("ownership_unverified")
            return self
        except BaseException:
            self.close(require_zero=False)
            raise

    def launch_provider(self, command, descriptors, deadline):
        from .training_producer_staging import _DisposableResource

        if (self._thread != threading.get_ident() or self._launch_attempted or self._channel is None
                or self.mount_fd is None or self._revoked or time.monotonic() >= deadline):
            d._fail("ownership_unverified")
        packet = self._challenge + d._canonical(command)
        if len(packet) >= _LAUNCH_BYTES:
            d._fail("ownership_unverified")
        self._launch_attempted = True
        channel = self._channel
        channel.settimeout(deadline - time.monotonic())
        rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", descriptors))]
        if channel.sendmsg([packet], rights) != len(packet):
            d._fail("ownership_unverified")
        channel.settimeout(max(.001, deadline - time.monotonic()))
        with _packet(channel, _HANDOFF_BYTES + 1) as (data, fds, credentials):
            if credentials != [self._credentials] or data != self._challenge + b"P" or len(fds) != 1:
                d._fail("ownership_unverified")
            fd, = fds
            pid = _DisposableResource._pidfd_pid(fd)
            parent, inner = _DisposableResource._parent_and_namespace_pid(pid)
            init = _DisposableResource._pidfd_pid(self.init_pidfd)
            if (parent != self._credentials[0] or inner < 2
                    or any(os.readlink(f"/proc/{pid}/ns/{name}") != os.readlink(f"/proc/{init}/ns/{name}")
                           for name in ("user", "mnt", "pid"))):
                d._fail("ownership_unverified")
            if self._worker_scope is not None:
                self._worker_scope.verify(pid)
            fds.clear()
            return _ProviderProcess(self, fd, pid)

    def _reap(self):
        if self._thread != threading.get_ident():
            d._fail("ownership_unverified")
        if self._channel is not None:
            channel, self._channel = self._channel, None
            channel.close()
        if self._pidfd is None:
            return None
        try:
            code = self.process.wait(1)
        except TimeoutError:
            try:
                signal.pidfd_send_signal(self._pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = self.process.wait(1)
        if self.init_pidfd is not None:
            from .training_producer_staging import _DisposableResource

            if not _DisposableResource._terminal(self.init_pidfd, 1000):
                d._fail("cancellation_requires_intervention")
        if self._worker_scope is not None:
            self._worker_scope.verify_empty()
        return code

    def revoke(self):
        if self._reap() != 0:
            d._fail("cancellation_requires_intervention")
        self._revoked = True

    def retained_mount(self):
        if self._thread != threading.get_ident() or not self._revoked or self.mount_fd is None:
            d._fail("ownership_unverified")
        info = os.fstat(self.mount_fd)
        if (info.st_dev, info.st_ino) != self._mounted_identity:
            d._fail("ownership_unverified")
        return self.mount_fd

    @contextmanager
    def retained_directory(self):
        from .training_runtime import _Directory, _identity

        mount = self.retained_mount()
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        expected = _identity(os.fstat(mount))
        fd = os.open(".", flags, dir_fd=mount)
        root = _Directory(Path(f"/proc/self/fd/{fd}"), fd, expected, detached=True)
        try:
            root.check()
            yield root
            root.check()
        finally:
            root.active = False
            os.close(fd)

    def close(self, *, require_zero=True):
        code = self._reap()
        if code is None:
            self._release_slot()
            return
        fd, self._pidfd = self._pidfd, None
        mount, self.mount_fd = self.mount_fd, None
        init, self.init_pidfd = self.init_pidfd, None
        from .training_launch_linux import _close_owned_fds

        try:
            _close_owned_fds(item for item in (mount, init, fd) if item is not None)
        finally:
            self._release_slot()
        if require_zero and code != 0:
            d._fail("cancellation_requires_intervention")

    def _release_slot(self):
        if self._slot is not None:
            slot, self._slot = self._slot, None
            slot.close()

    def __exit__(self, kind, value, traceback):
        self.close()

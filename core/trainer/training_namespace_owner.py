"""Creation-owned Linux namespace helper and detached staging custody."""

import array
from contextlib import ExitStack, contextmanager
import ctypes
from enum import IntEnum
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
_STARTUP_ERROR = struct.Struct("!cBBH")
_STARTUP_CLASSES = (TimeoutError, PermissionError, OSError, d.TrainingRunError,
                    EOFError, ValueError, RuntimeError, Exception)


class _Stage(IntEnum):
    HELPER_SPAWN = 1
    PARENT_IDENTITY = 2
    NAMESPACE_INIT = 3
    UID_MAP = 4
    SETGROUPS = 5
    GID_MAP = 6
    TMPFS_OPEN = 7
    TMPFS_CONFIG = 8
    TMPFS_CREATE = 9
    MOUNT_DESCRIPTOR = 10
    PID1_HANDSHAKE = 11
    MOUNT_HANDOFF = 12
    MOUNT_VALIDATION = 13
    STAGING_TARGET = 14
    MOUNT_PROPAGATION = 15
    STAGING_ATTACH = 16
    PROVIDER_SPAWN = 17
    PROVIDER_HANDOFF = 18
    WORKER_READY = 19
    WORKER_ADMISSION = 20


@contextmanager
def _startup_phase(stage):
    try:
        yield
    except Exception as error:
        if not hasattr(error, "namespace_startup"):
            kind = next(cls for cls in _STARTUP_CLASSES if isinstance(error, cls))
            number = getattr(error, "errno", None)
            if type(number) is not int or not 0 < number <= 4095:
                number = None
            error.namespace_startup = (stage.name, kind.__name__, number)
        raise


def _startup_error_packet(error):
    stage, kind, number = error.namespace_startup
    kinds = tuple(cls.__name__ for cls in _STARTUP_CLASSES)
    return _STARTUP_ERROR.pack(b"E", _Stage[stage], kinds.index(kind), number or 0)


def _raise_startup_error(data, *, mount):
    try:
        tag, stage, kind, number = _STARTUP_ERROR.unpack(data)
        stage, kind = _Stage(stage), _STARTUP_CLASSES[kind]
    except (struct.error, ValueError, IndexError):
        d._fail("ownership_unverified")
    first, last = ((_Stage.PARENT_IDENTITY, _Stage.MOUNT_HANDOFF) if mount else
                   (_Stage.STAGING_TARGET, _Stage.PROVIDER_HANDOFF))
    if tag != b"E" or not first <= stage <= last or number > 4095:
        d._fail("ownership_unverified")
    # Keep the existing distinction between failed mount allocation and failed handoff.
    error = (OSError(number or errno.EIO, "namespace helper mount allocation")
             if mount and _Stage.NAMESPACE_INIT <= stage <= _Stage.MOUNT_DESCRIPTOR
             and issubclass(kind, OSError) else d.TrainingRunError("ownership_unverified"))
    error.namespace_startup = (stage.name, kind.__name__, number or None)
    raise error


def _send_startup_error(channel, error):
    try:
        channel.setblocking(False)
        channel.send(_startup_error_packet(error))
    except OSError:
        # The peer may already have closed its channel.
        pass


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


def _probe_writable_startup_child():
    """Exercise the real allocation and attachment in a disposable process."""
    mount = _create_detached_mount()
    try:
        _attach_staging(mount)
    finally:
        os.close(mount)


def probe_writable_startup():
    """Check writable host prerequisites without confining the application.

    This is availability evidence only; the owned launcher still verifies every
    handoff and repeats all admission checks. No alternative profile is selected.
    """
    import subprocess
    from .training_linux_containment import ContainmentUnavailable, probe
    from .training_executor import _worker_command

    probe()
    root = str(Path(__file__).resolve(strict=True).parents[2])
    entry = (f"import sys; sys.path.insert(0, {root!r}); "
             "from core.trainer.training_namespace_owner import _probe_writable_startup_child; "
             "_probe_writable_startup_child()")
    try:
        result = subprocess.run(
            _worker_command()[:-1] + ["-c", entry], cwd="/", env={},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=3, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ContainmentUnavailable("writable namespace startup unavailable") from error
    if result.returncode != 0:
        raise ContainmentUnavailable("writable namespace startup unavailable")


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
    with _startup_phase(_Stage.NAMESPACE_INIT):
        before = _namespace_identity(namespaces)
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS | os.CLONE_NEWPID)
    for stage, key, value in ((_Stage.UID_MAP, "uid_map", f"0 {uid} 1\n"),
                              (_Stage.SETGROUPS, "setgroups", "deny\n"), (_Stage.GID_MAP, "gid_map", f"0 {gid} 1\n")):
        with _startup_phase(stage):
            with open(f"/proc/self/{key}", "w", encoding="ascii") as stream:
                stream.write(value)
    with _startup_phase(_Stage.NAMESPACE_INIT):
        if any(old == new for old, new in zip(before, _namespace_identity(namespaces), strict=True)):
            d._fail("ownership_unverified")
    api = ctypes.CDLL(None, use_errno=True)
    api.syscall.restype = ctypes.c_long
    with _startup_phase(_Stage.TMPFS_OPEN):
        config = _checked(api.syscall(430, b"tmpfs", 1), "fsopen")
    try:
        with _startup_phase(_Stage.TMPFS_CONFIG):
            for key, value in ((b"size", str(staging_bytes).encode("ascii")),
                               (b"nr_inodes", str(PRODUCTION_STAGING_INODES).encode("ascii")), (b"mode", b"0700")):
                _checked(api.syscall(431, config, 1, key, value, 0), "fsconfig option")
        with _startup_phase(_Stage.TMPFS_CREATE):
            _checked(api.syscall(431, config, 6, None, None, 0), "fsconfig create")
        with _startup_phase(_Stage.MOUNT_DESCRIPTOR):
            return _checked(api.syscall(432, config, 1, _MOUNT_FLAGS), "fsmount")
    finally:
        os.close(config)


def _attach_staging(mount):
    api = ctypes.CDLL(None, use_errno=True)
    api.syscall.restype = ctypes.c_long
    target = os.fsencode(STAGING_PATH)
    with _startup_phase(_Stage.STAGING_TARGET):
        target_fd = os.open(STAGING_PATH, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        # A writable canonical path is needed by framework path normalization.
        with _startup_phase(_Stage.MOUNT_PROPAGATION):
            _checked(api.mount(None, b"/", None, ctypes.c_ulong(_MS_PRIVATE_RECURSIVE), None),
                     "private mount propagation")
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
    with socket.socket(fileno=3) as channel:
        channel.settimeout(_STARTUP_TIMEOUT)
        if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_SEQPACKET:
            return 2
        try:
            with _startup_phase(_Stage.PARENT_IDENTITY):
                _linux_parent(int(sys.argv[4]), sys.argv[5], sys.argv[6])
        except Exception as error:
            _send_startup_error(channel, error)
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
            with _startup_phase(_Stage.NAMESPACE_INIT):
                mount = _create_detached_mount(staging_bytes)
        except Exception as error:
            _send_startup_error(channel, error)
            return 2
        try:
            with ExitStack() as owned:
                try:
                    with _startup_phase(_Stage.PID1_HANDSHAKE):
                        init = owned.enter_context(_hold_namespace_init(channel, mount, runtime_seconds))
                    with _startup_phase(_Stage.MOUNT_HANDOFF):
                        rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [mount, init]))]
                        if channel.sendmsg([challenge], rights) != len(challenge):
                            d._fail("ownership_unverified")
                except Exception as error:
                    _send_startup_error(channel, error)
                    return 2
                channel.settimeout(runtime_seconds)
                try:
                    return _serve_provider(channel, challenge, mount, runtime_seconds)
                except Exception as error:
                    if not hasattr(error, "namespace_startup"):
                        raise
                    _send_startup_error(channel, error)
                    return 2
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
            with _startup_phase(_Stage.STAGING_ATTACH):
                _attach_staging(mount)
            with _startup_phase(_Stage.PROVIDER_SPAWN):
                process = _atomic_spawn(command, *fds, _identity(os.getpid()), namespace_mount_fd=mount)
        with _startup_phase(_Stage.PROVIDER_HANDOFF):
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
    with _startup_phase(_Stage.MOUNT_HANDOFF), _packet(channel, _HANDOFF_BYTES + 1) as (data, fds, credentials):
        if credentials == [expected] and not fds and data[:1] == b"E":
            _raise_startup_error(data, mount=True)
        if credentials != [expected] or len(fds) != 2 or data != challenge:
            d._fail("ownership_unverified")
        with _startup_phase(_Stage.MOUNT_VALIDATION):
            return _validate_mount(fds, expected, staging_bytes)


def _validate_mount(fds, expected, staging_bytes):
    import fcntl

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
            with _startup_phase(_Stage.HELPER_SPAWN), child, open(os.devnull, "wb", buffering=0) as diagnostic:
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
        except BaseException as error:
            self.close(require_zero=False)
            if self.process is not None:
                error.namespace_helper_exit = self.process.returncode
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
        with _startup_phase(_Stage.PROVIDER_HANDOFF), _packet(channel, _HANDOFF_BYTES + 1) as (data, fds, credentials):
            if credentials == [self._credentials] and not fds and data[:1] == b"E":
                _raise_startup_error(data, mount=False)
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

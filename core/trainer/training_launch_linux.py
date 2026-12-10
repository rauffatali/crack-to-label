"""Creation-owned Linux pidfds, explicit pipe inheritance and finite reaping."""

import ctypes as c
import errno
import os
import select
import signal
import sys
import time

from core.trainer import training_run as d
from core.trainer import training_process_linux as identity
from core.trainer.training_capacity import PRODUCTION_TIMING


def _wait_fd(fd, event, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("probe I/O deadline")
    poll = select.poll()
    poll.register(fd, event)
    if not poll.poll(max(1, int(remaining * 1000))):
        raise TimeoutError("probe I/O deadline")


def _close_owned_fds(fds):
    failure = None
    for fd in fds:
        try:
            os.close(fd)
        except OSError as error:
            failure = failure or error
    if failure is not None:
        raise RuntimeError("cancellation_requires_intervention") from failure


class _Child:
    def __init__(self, process, pidfd, incoming, outgoing, errors, *, provider=False, scope=None):
        self.process, self.pidfd = process, pidfd
        self.incoming, self.outgoing, self.errors = incoming, outgoing, errors
        self.identity = identity._identity(process.pid)
        self.error_bytes = 0
        self.closed = False
        self._retired = False
        self.exit_code = None
        self.provider = provider
        self.scope = scope
        self.diagnostic = bytearray()

    def _stderr(self):
        self._require_descriptors()
        while True:
            try:
                chunk = os.read(self.errors, 4096)
            except BlockingIOError:
                return
            if not chunk:
                return
            self.error_bytes += len(chunk)
            if self.error_bytes > 16384:
                raise RuntimeError("probe stderr budget")
            if self.provider:
                self.diagnostic.extend(chunk)

    def verify_worker(self, claim):
        if claim != self.identity or not self.alive():
            d._fail("ownership_unverified")
        if self.scope is not None:
            self.scope.verify(self.process.pid)
        elif self.provider:
            with open(f"/proc/{self.process.pid}/status", "rb") as stream:
                encoded = stream.read(65537)
            if len(encoded) > 65536:
                d._fail("ownership_unverified")
            status = dict(row.split(b":", 1) for row in encoded.splitlines() if b":" in row)
            if (status.get(b"NoNewPrivs", b"").strip() != b"1"
                    or status.get(b"Seccomp", b"").strip() != b"2"
                    or status.get(b"Threads", b"").strip() != b"1"
                    or any(int(status.get(name, b"1"), 16) for name in (b"CapEff", b"CapPrm", b"CapAmb"))):
                d._fail("ownership_unverified")

    def read(self, size, deadline):
        while True:
            self._stderr()
            try:
                return os.read(self.incoming, size)
            except BlockingIOError:
                self._poll_read(deadline)

    def _poll_read(self, deadline):
        try:
            _wait_fd(self.incoming, select.POLLIN, min(deadline, time.monotonic() + .05))
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise

    def write(self, data, deadline):
        view = memoryview(data)
        while view:
            if time.monotonic() >= deadline:
                raise TimeoutError("probe I/O deadline")
            self._stderr()
            try:
                count = os.write(self.outgoing, view)
                if count <= 0:
                    raise BrokenPipeError("probe write")
                view = view[count:]
            except BlockingIOError:
                _wait_fd(self.outgoing, select.POLLOUT, deadline)

    def _require_descriptors(self):
        if self._retired:
            raise RuntimeError("cancellation_requires_intervention")

    def alive(self):
        self._require_descriptors()
        return identity._alive(self.pidfd)

    def wait(self, deadline):
        while self.alive():
            self._stderr()
            try:
                _wait_fd(self.pidfd, select.POLLIN, min(deadline, time.monotonic() + .05))
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
        # An exited, unreaped direct child cannot have its PID recycled.
        self.exit_code = self.process.wait(timeout=max(.001, deadline - time.monotonic()))
        if self.scope is not None and self.exit_code == 0:
            self.scope.verify_empty()
        self._stderr()
        return self.exit_code

    def close(self):
        if self.closed:
            return
        self._require_descriptors()
        grace = PRODUCTION_TIMING.cancellation_grace if self.provider else 1
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not self.alive():
                break
            try:
                signal.pidfd_send_signal(self.pidfd, sig)
            except ProcessLookupError:
                pass
            try:
                self.wait(time.monotonic() + grace)
            except (TimeoutError, RuntimeError):
                pass
        if self.alive():
            raise RuntimeError("cancellation_requires_intervention")
        if self.scope is not None:
            self.exit_code = self.process.wait(timeout=grace)
            self.scope.stop_and_verify()
        try:
            self.exit_code = self.process.wait(timeout=grace)
        finally:
            # Linux can release an fd even when close reports an error.
            self._retired = True
            _close_owned_fds((self.incoming, self.outgoing, self.errors, self.pidfd))
            self.closed = True


class _FileActions(c.Structure):
    # Public glibc spawn.h ABI, including its reserved storage.
    _fields_ = [("allocated", c.c_int), ("used", c.c_int),
                ("actions", c.c_void_p), ("padding", c.c_int * 16)]


def _spawn_api():
    if (sys.platform != "linux" or not hasattr(os, "P_PIDFD")
            or not callable(getattr(os, "waitid", None))
            or not callable(getattr(signal, "pidfd_send_signal", None))):
        d._fail("executor_unavailable")
    try:
        libc = c.CDLL(None, use_errno=True)
        version = libc.gnu_get_libc_version
        version.argtypes, version.restype = [], c.c_char_p
        release = version().decode("ascii")
        parts = tuple(int(part) for part in release.split("."))
        # BZ 31695 is fixed in 2.40; a 2.39 version cannot attest its backport.
        if (len(parts) != 2 or release != ".".join(map(str, parts))
                or parts[0] != 2 or parts < (2, 40)):
            d._fail("executor_unavailable")
        signatures = {
            "pidfd_spawn": ([c.POINTER(c.c_int), c.c_char_p, c.POINTER(_FileActions),
                c.c_void_p, c.POINTER(c.c_char_p), c.POINTER(c.c_char_p)], c.c_int),
            "pidfd_getpid": ([c.c_int], c.c_int),
            "posix_spawn_file_actions_init": ([c.POINTER(_FileActions)], c.c_int),
            "posix_spawn_file_actions_destroy": ([c.POINTER(_FileActions)], c.c_int),
            "posix_spawn_file_actions_adddup2": ([c.POINTER(_FileActions), c.c_int, c.c_int], c.c_int),
            "posix_spawn_file_actions_addopen": ([c.POINTER(_FileActions), c.c_int, c.c_char_p, c.c_int, c.c_uint], c.c_int),
            "posix_spawn_file_actions_addclosefrom_np": ([c.POINTER(_FileActions), c.c_int], c.c_int),
            "posix_spawn_file_actions_addchdir_np": ([c.POINTER(_FileActions), c.c_char_p], c.c_int),
        }
        for name, (args, result) in signatures.items():
            function = getattr(libc, name)
            if not callable(function):
                d._fail("executor_unavailable")
            function.argtypes, function.restype = args, result
    except (AttributeError, OSError, TypeError, ValueError, UnicodeError):
        d._fail("executor_unavailable")
    return libc


def _spawn_checked(error):
    if error:
        if error in (errno.ENOSYS, errno.ENOTSUP):
            d._fail("executor_unavailable")
        raise OSError(error, "native probe creation failed")


class _PidfdProcess:
    def __init__(self, pidfd, libc):
        self.pidfd, self.libc = pidfd, libc
        self.returncode = None

    @property
    def pid(self):
        value = self.libc.pidfd_getpid(self.pidfd)
        if value < 1:
            raise OSError(c.get_errno(), "created process identity unavailable")
        return value

    def wait(self, timeout):
        if self.returncode is not None:
            return self.returncode
        deadline = time.monotonic() + timeout
        while True:
            try:
                result = os.waitid(os.P_PIDFD, self.pidfd, os.WEXITED | os.WNOHANG)
            except ChildProcessError:
                raise RuntimeError("cancellation_requires_intervention: child reaped elsewhere") from None
            if result is not None:
                if result.si_code not in (os.CLD_EXITED, os.CLD_KILLED, os.CLD_DUMPED):
                    raise RuntimeError("cancellation_requires_intervention")
                self.returncode = result.si_status if result.si_code == os.CLD_EXITED else -result.si_status
                return self.returncode
            _wait_fd(self.pidfd, select.POLLIN, deadline)


def _atomic_spawn(command, incoming, outgoing, errors, parent, *, staging=None, namespace_mount_fd=None, trusted=False):
    """glibc performs CLONE_PIDFD and exec entirely in native code."""
    from .training_producer_staging import launch_channels
    channels = launch_channels(incoming, outgoing, errors, staging=staging)
    if namespace_mount_fd is not None:
        channels += ((namespace_mount_fd, 5),)
    import fcntl
    libc = _spawn_api()
    actions = _FileActions()
    _spawn_checked(libc.posix_spawn_file_actions_init(c.byref(actions)))
    duplicated = []
    result = c.c_int(-1)
    failure = None
    try:
        # Sources above all destinations make the child dup actions collision-free.
        for source, _ in channels:
            duplicated.append(fcntl.fcntl(source, fcntl.F_DUPFD_CLOEXEC, 10))
        for source, (_, target) in zip(duplicated, channels, strict=True):
            _spawn_checked(libc.posix_spawn_file_actions_adddup2(c.byref(actions), source, target))
        for target, flags in ((0, os.O_RDONLY), (1, os.O_WRONLY)):
            _spawn_checked(libc.posix_spawn_file_actions_addopen(c.byref(actions), target, b"/dev/null", flags, 0))
        _spawn_checked(libc.posix_spawn_file_actions_addclosefrom_np(c.byref(actions), 6 if namespace_mount_fd is not None else 5))
        _spawn_checked(libc.posix_spawn_file_actions_addchdir_np(c.byref(actions), b"/"))
        platform = "linux-staged" if namespace_mount_fd is not None else "linux-trusted" if trusted else "linux"
        args = command + [platform, "3", "4", str(parent["pid"]), parent["boot_id"], parent["start_ticks"]]
        argv = (c.c_char_p * (len(args) + 1))(*(os.fsencode(arg) for arg in args), None)
        environment = (c.c_char_p * 1)(None)
        _spawn_checked(libc.pidfd_spawn(c.byref(result), os.fsencode(command[0]), c.byref(actions), None, argv, environment))
        if result.value < 0:
            raise RuntimeError("cancellation_requires_intervention")
    except BaseException as error:
        failure = error
    finally:
        for fd in duplicated:
            try:
                os.close(fd)
            except OSError as error:
                failure = failure or error
        try:
            _spawn_checked(libc.posix_spawn_file_actions_destroy(c.byref(actions)))
        except BaseException as error:
            failure = failure or error
    if failure is not None:
        if result.value >= 0:
            try:
                if identity._alive(result.value):
                    try:
                        signal.pidfd_send_signal(result.value, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                _PidfdProcess(result.value, libc).wait(1)
            finally:
                os.close(result.value)
        raise failure
    return _PidfdProcess(result.value, libc)


_PREALLOCATION_TOKEN = object()


class _PreallocationDeadline(TimeoutError):
    def __init__(self, token, runtime, deadline, creation_token):
        if token is not _PREALLOCATION_TOKEN:
            raise TypeError("private deadline outcome required")
        super().__init__("probe creation deadline")
        self._proof = (runtime, deadline, creation_token)


def _is_preallocation_deadline(error, runtime, deadline, creation_token):
    return (type(error) is _PreallocationDeadline and creation_token is not None
            and error._proof[0] is runtime and error._proof[1] == deadline
            and error._proof[2] is creation_token)


def _create(command, deadline, *, runtime, _creation_token=None):
    from core.trainer.training_executor import _authorize_creation
    _authorize_creation(runtime)
    if sys.platform != "linux" or not identity._supported():
        d._fail("executor_unavailable")
    from core.trainer.training_executor import _command_for_runtime
    if command != _command_for_runtime(runtime):
        raise TypeError("fixed worker required")
    if time.monotonic() >= deadline:
        raise _PreallocationDeadline(_PREALLOCATION_TOKEN, runtime, deadline, _creation_token)
    parent = identity._identity(os.getpid())
    fds = []
    process = None
    pidfd = None
    child = None
    try:
        for _ in range(3):
            fds.extend(os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK))
        read_in, write_in, read_out, write_out, read_err, write_err = fds
        namespace = getattr(runtime, "_namespace_mount", None)
        trusted = getattr(runtime, "_trusted_stage", None)
        scope = None
        if trusted is not None:
            from .training_gpu import WorkerScope, host_memory_limit
            scope = WorkerScope(memory_limit=host_memory_limit(trusted.request.to_dict()))
        process = (_atomic_spawn(command, read_in, write_out, write_err, parent, trusted=True)
                   if trusted is not None else _atomic_spawn(command, read_in, write_out, write_err, parent) if namespace is None
                   else namespace.launch_provider(command, (read_in, write_out, write_err), deadline))
        pidfd = process.pidfd
        if scope is not None:
            scope.attach(process.pid)
        for fd in (read_in, write_out, write_err):
            fds.remove(fd)
            _close_owned_fds((fd,))
        options = {"provider": getattr(runtime, "execution_kind", None) == d.PROVIDER_KIND}
        if scope is not None:
            options["scope"] = scope
        child = _Child(process, pidfd, read_out, write_in, read_err, **options)
        runtime.native = child
        return child
    except BaseException:
        if child is not None:
            child.close()
            fds.clear(); pidfd = None
        elif process is not None:
            if identity._alive(pidfd):
                try:
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=1)
            if scope is not None:
                scope.stop_and_verify()
        raise
    finally:
        if child is None:
            if pidfd is not None:
                fds.append(pidfd)
            _close_owned_fds(fds)

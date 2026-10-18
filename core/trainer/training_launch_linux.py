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


def _wait_fd(fd, event, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("probe I/O deadline")
    poll = select.poll()
    poll.register(fd, event)
    if not poll.poll(max(1, int(remaining * 1000))):
        raise TimeoutError("probe I/O deadline")


class _Child:
    def __init__(self, process, pidfd, incoming, outgoing, errors):
        self.process, self.pidfd = process, pidfd
        self.incoming, self.outgoing, self.errors = incoming, outgoing, errors
        self.identity = identity._identity(process.pid)
        self.error_bytes = 0
        self.closed = False
        self.exit_code = None

    def _stderr(self):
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

    def verify_worker(self, claim):
        if claim != self.identity or not self.alive():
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

    def alive(self):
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
        self._stderr()
        return self.exit_code

    def close(self):
        if self.closed:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not self.alive():
                break
            try:
                signal.pidfd_send_signal(self.pidfd, sig)
            except ProcessLookupError:
                pass
            try:
                self.wait(time.monotonic() + 1)
            except (TimeoutError, RuntimeError):
                pass
        if self.alive():
            raise RuntimeError("cancellation_requires_intervention")
        try:
            self.exit_code = self.process.wait(timeout=1)
        finally:
            failures = []
            for fd in (self.incoming, self.outgoing, self.errors, self.pidfd):
                try:
                    os.close(fd)
                except OSError as error:
                    failures.append(error)
            self.closed = not failures
            if failures:
                raise RuntimeError("cancellation_requires_intervention")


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


def _atomic_spawn(command, incoming, outgoing, errors, parent):
    """glibc performs CLONE_PIDFD and exec entirely in native code."""
    import fcntl
    libc = _spawn_api()
    actions = _FileActions()
    _spawn_checked(libc.posix_spawn_file_actions_init(c.byref(actions)))
    duplicated = []
    result = c.c_int(-1)
    failure = None
    try:
        # Sources above all destinations make the child dup actions collision-free.
        for source in (incoming, outgoing, errors):
            duplicated.append(fcntl.fcntl(source, fcntl.F_DUPFD_CLOEXEC, 10))
        for source, target in zip(duplicated, (3, 4, 2), strict=True):
            _spawn_checked(libc.posix_spawn_file_actions_adddup2(c.byref(actions), source, target))
        for target, flags in ((0, os.O_RDONLY), (1, os.O_WRONLY)):
            _spawn_checked(libc.posix_spawn_file_actions_addopen(c.byref(actions), target, b"/dev/null", flags, 0))
        _spawn_checked(libc.posix_spawn_file_actions_addclosefrom_np(c.byref(actions), 5))
        _spawn_checked(libc.posix_spawn_file_actions_addchdir_np(c.byref(actions), b"/"))
        args = command + ["linux", "3", "4", str(parent["pid"]), parent["boot_id"], parent["start_ticks"]]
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
    from core.trainer.training_executor import _worker_command
    if command != _worker_command():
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
        process = _atomic_spawn(command, read_in, write_out, write_err, parent)
        pidfd = process.pidfd
        for fd in (read_in, write_out, write_err):
            os.close(fd); fds.remove(fd)
        child = _Child(process, pidfd, read_out, write_in, read_err)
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
        raise
    finally:
        if child is None:
            for fd in fds:
                os.close(fd)
            if pidfd is not None:
                os.close(pidfd)

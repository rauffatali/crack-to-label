"""Atomic job-contained Windows creation and deadline-bound overlapped pipes."""

import ctypes as c
from ctypes import wintypes as w
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from core.trainer import training_run as d


_UNFINISHED = []


def _api():
    if sys.platform != "win32":
        d._fail("executor_unavailable")
    k = c.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CloseHandle": ([w.HANDLE], w.BOOL),
        "CreateEventW": ([w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR], w.HANDLE),
        "WaitForSingleObject": ([w.HANDLE, w.DWORD], w.DWORD),
        "CreateNamedPipeW": ([w.LPCWSTR, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.DWORD, w.LPVOID], w.HANDLE),
        "CreateFileW": ([w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE], w.HANDLE),
        "ConnectNamedPipe": ([w.HANDLE, w.LPVOID], w.BOOL),
        "ReadFile": ([w.HANDLE, w.LPVOID, w.DWORD, w.LPVOID, w.LPVOID], w.BOOL),
        "WriteFile": ([w.HANDLE, w.LPVOID, w.DWORD, w.LPVOID, w.LPVOID], w.BOOL),
        "CancelIoEx": ([w.HANDLE, w.LPVOID], w.BOOL),
        "GetOverlappedResult": ([w.HANDLE, w.LPVOID, w.LPVOID, w.BOOL], w.BOOL),
        "PeekNamedPipe": ([w.HANDLE, w.LPVOID, w.DWORD, w.LPVOID, w.LPVOID, w.LPVOID], w.BOOL),
        "CreateJobObjectW": ([w.LPVOID, w.LPCWSTR], w.HANDLE),
        "SetInformationJobObject": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD], w.BOOL),
        "QueryInformationJobObject": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPVOID], w.BOOL),
        "IsProcessInJob": ([w.HANDLE, w.HANDLE, w.LPVOID], w.BOOL),
        "InitializeProcThreadAttributeList": ([w.LPVOID, w.DWORD, w.DWORD, w.LPVOID], w.BOOL),
        "UpdateProcThreadAttribute": ([w.LPVOID, w.DWORD, c.c_size_t, w.LPVOID, c.c_size_t, w.LPVOID, w.LPVOID], w.BOOL),
        "DeleteProcThreadAttributeList": ([w.LPVOID], None),
        "CreateProcessW": ([w.LPCWSTR, w.LPWSTR, w.LPVOID, w.LPVOID, w.BOOL, w.DWORD, w.LPVOID, w.LPCWSTR, w.LPVOID, w.LPVOID], w.BOOL),
        "GetProcessId": ([w.HANDLE], w.DWORD),
        "OpenProcess": ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
        "GetProcessTimes": ([w.HANDLE, w.LPVOID, w.LPVOID, w.LPVOID, w.LPVOID], w.BOOL),
        "GetExitCodeProcess": ([w.HANDLE, w.LPVOID], w.BOOL),
        "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
        "GetHandleInformation": ([w.HANDLE, w.LPVOID], w.BOOL),
    }
    try:
        for name, (args, result) in signatures.items():
            function = getattr(k, name)
            function.argtypes, function.restype = args, result
    except AttributeError:
        d._fail("executor_unavailable")
    return k


class _Overlapped(c.Structure):
    _fields_ = [("internal", c.c_size_t), ("internal_high", c.c_size_t),
                ("offset", w.DWORD), ("offset_high", w.DWORD), ("event", w.HANDLE)]


class _Security(c.Structure):
    _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]


class _Startup(c.Structure):
    _fields_ = [("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR),
        ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD), ("xsize", w.DWORD),
        ("ysize", w.DWORD), ("xchars", w.DWORD), ("ychars", w.DWORD),
        ("fill", w.DWORD), ("flags", w.DWORD), ("show", w.WORD),
        ("reserved_size", w.WORD), ("reserved_data", w.LPVOID),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE)]


class _StartupEx(c.Structure):
    _fields_ = [("startup", _Startup), ("attributes", w.LPVOID)]


class _ProcessInfo(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class _BasicLimit(c.Structure):
    _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
        ("flags", w.DWORD), ("minimum", c.c_size_t), ("maximum", c.c_size_t),
        ("active", w.DWORD), ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]


class _JobLimit(c.Structure):
    _fields_ = [("basic", _BasicLimit), ("io", c.c_ulonglong * 6),
        ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
        ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]


class _JobAccounting(c.Structure):
    _fields_ = [("user", c.c_longlong), ("kernel", c.c_longlong),
        ("period_user", c.c_longlong), ("period_kernel", c.c_longlong),
        ("faults", w.DWORD), ("total", w.DWORD), ("active", w.DWORD), ("terminated", w.DWORD)]


def _job_active(job):
    value = _JobAccounting()
    _checked(_api().QueryInformationJobObject(job, 1, c.byref(value), c.sizeof(value), None))
    return value.active


def _wait_job_empty(job, deadline):
    while _job_active(job):
        if time.monotonic() >= deadline:
            raise RuntimeError("cancellation_requires_intervention")
        time.sleep(min(.005, max(0, deadline-time.monotonic())))


def _checked(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok


def _handle(value):
    if value in (None, 0, c.c_void_p(-1).value):
        raise c.WinError(c.get_last_error())
    return value


def _milliseconds(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("probe deadline")
    return min(0xfffffffe, max(1, math.ceil(remaining * 1000)))


class _PendingIO:
    """Retain every kernel reference until completion and event release."""

    def __init__(self, pipe, buffer, event):
        self.pipe, self.buffer, self.event = pipe, buffer, event
        self.overlapped = _Overlapped(event=event)
        self.complete = False


class _Pipe:
    def __init__(self, handle):
        self.handle = handle
        self.pending = False
        self._pending_io = None

    def _completion(self, record):
        count = w.DWORD()
        k = _api()
        done = k.GetOverlappedResult(self.handle, c.byref(record.overlapped), c.byref(count), False)
        error = c.get_last_error() if not done else 0
        if not done and error not in (995, 109, 232):
            raise c.WinError(error)
        record.complete = True
        return count.value if done else 0, error

    def _cancel_pending(self, record):
        if record.complete:
            return 0, 0
        k = _api()
        cancelled = k.CancelIoEx(self.handle, c.byref(record.overlapped))
        error = c.get_last_error() if not cancelled else 0
        if k.WaitForSingleObject(record.event, 1000) != 0:
            raise RuntimeError("cancellation_requires_intervention")
        result = self._completion(record)
        if error not in (0, 1168):
            raise c.WinError(error)
        return result

    def _release_pending(self, record):
        if not record.complete:
            raise RuntimeError("cancellation_requires_intervention")
        _checked(_api().CloseHandle(record.event))
        record.event = None
        self._pending_io = None
        self.pending = False
        if record in _UNFINISHED:
            _UNFINISHED.remove(record)

    def _preserve_pending(self, record):
        if record not in _UNFINISHED:
            _UNFINISHED.append(record)

    def _io(self, operation, buffer, size, deadline):
        k = _api()
        if self._pending_io is not None:
            raise RuntimeError("cancellation_requires_intervention")
        _milliseconds(deadline)
        event = _handle(k.CreateEventW(None, True, False, None))
        record = _PendingIO(self, buffer, event)
        self._pending_io = record
        count = w.DWORD()
        self.pending = True
        try:
            success = operation(self.handle, buffer, size, c.byref(count), c.byref(record.overlapped))
            error = c.get_last_error() if not success else 0
            if not success and error in (535, 109, 232):
                record.complete = True
                return 0
            if not success and error != 997:
                record.complete = True
                raise c.WinError(error)
            if not success:
                status = k.WaitForSingleObject(event, max(0, math.ceil((deadline - time.monotonic()) * 1000)))
                if status != 0:
                    count, error = self._cancel_pending(record)
                    if error == 995:
                        raise TimeoutError("probe I/O deadline")
                    return count
            count, error = self._completion(record)
            if error == 995:
                raise TimeoutError("probe I/O cancelled")
            return count
        except BaseException as original:
            if not record.complete:
                try:
                    self._cancel_pending(record)
                except BaseException:
                    self._preserve_pending(record)
                    raise RuntimeError("cancellation_requires_intervention") from original
            raise
        finally:
            if record.complete:
                try:
                    self._release_pending(record)
                except BaseException as error:
                    self._preserve_pending(record)
                    raise RuntimeError("cancellation_requires_intervention") from error

    def read(self, size, deadline):
        buffer = c.create_string_buffer(size)
        count = self._io(_api().ReadFile, buffer, size, deadline)
        return buffer.raw[:count]

    def write(self, data, deadline):
        while data:
            buffer = c.create_string_buffer(data)
            count = self._io(_api().WriteFile, buffer, len(data), deadline)
            if count == 0:
                raise BrokenPipeError("probe write")
            data = data[count:]

    def available(self):
        value = w.DWORD()
        k = _api()
        if not k.PeekNamedPipe(self.handle, None, 0, None, c.byref(value), None):
            if c.get_last_error() in (109, 232):
                return 0
            raise c.WinError(c.get_last_error())
        return value.value

    def close(self):
        if self.pending:
            record = self._pending_io
            try:
                self._cancel_pending(record)
                self._release_pending(record)
            except BaseException as error:
                self._preserve_pending(record)
                raise RuntimeError("cancellation_requires_intervention") from error
        if self.handle is not None:
            _checked(_api().CloseHandle(self.handle))
            self.handle = None


def _pipe_pair(*, synchronous_client=False):
    k = _api()
    name = "\\\\.\\pipe\\ctl-probe-" + secrets.token_hex(24)
    # First instance, byte mode, remote rejection, overlapped parent endpoint.
    server = _handle(k.CreateNamedPipeW(name, 3 | 0x40000000 | 0x80000,
        8, 1, 4096, 4096, 0, None))
    client = None
    pipe = None
    try:
        security = _Security(c.sizeof(_Security), None, True)
        client = _handle(k.CreateFileW(name, 0xc0000000, 0, c.byref(security),
            3, 0 if synchronous_client else 0x40000000, None))
        # The local endpoint is already connected, so no pending connect survives.
        pipe = _Pipe(server)
        pipe._io(lambda handle, buffer, size, count, overlapped:
            k.ConnectNamedPipe(handle, overlapped), c.create_string_buffer(1), 0,
            time.monotonic() + 2)
        return pipe, client
    except BaseException:
        if client is not None:
            _checked(k.CloseHandle(client))
        if pipe is not None:
            pipe.close()
        else:
            _checked(k.CloseHandle(server))
        raise


def _identity(handle):
    k = _api()
    created, exited, kernel, user = (c.c_ulonglong() for _ in range(4))
    _checked(k.GetProcessTimes(handle, c.byref(created), c.byref(exited), c.byref(kernel), c.byref(user)))
    pid = k.GetProcessId(handle)
    _checked(pid)
    value = {"platform": "windows", "pid": pid, "creation_filetime": str(created.value)}
    d._worker(value)
    return value


class _Child:
    def __init__(self, process, job, pipe, errors, *, trusted=False):
        self.process, self.job, self.pipe, self.errors = process, job, pipe, errors
        self.trusted = trusted
        self.worker_handle = None
        self.diagnostic = bytearray()
        self.identity = _identity(process)
        self.error_bytes = 0
        self.exit_code = None
        self.closed = False

    def verify_worker(self, claim):
        d._worker(claim)
        if claim["platform"] != "windows":
            d._fail("ownership_unverified")
        k = _api()
        # A Windows venv redirector can create the interpreter inside our job.
        # This query handle grants observation only; all stop authority stays in job.
        observed = _handle(k.OpenProcess(0x1000 | 0x100000, False, claim["pid"]))
        try:
            member = w.BOOL()
            _checked(k.IsProcessInJob(observed, self.job, c.byref(member)))
            if (not member.value or _identity(observed) != claim
                    or k.WaitForSingleObject(observed, 0) != 258 or not self.alive()):
                d._fail("ownership_unverified")
            if self.trusted:
                if self.worker_handle is not None:
                    d._fail("ownership_unverified")
                self.worker_handle, observed = observed, None
        finally:
            if observed is not None:
                _checked(k.CloseHandle(observed))

    def _stderr(self):
        while self.errors.available():
            chunk = self.errors.read(min(4096, self.errors.available()), time.monotonic() + 1)
            self.error_bytes += len(chunk)
            if self.error_bytes > 16384:
                raise RuntimeError("probe stderr budget")
            if getattr(self, "trusted", False):
                self.diagnostic.extend(chunk)

    def read(self, size, deadline):
        while True:
            self._stderr()
            try:
                return self.pipe.read(size, min(deadline, time.monotonic() + .05))
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def write(self, data, deadline):
        self._stderr()
        self.pipe.write(data, deadline)

    def alive(self):
        status = _api().WaitForSingleObject(self.process, 0)
        if status not in (0, 258):
            raise c.WinError(c.get_last_error())
        return status == 258

    def wait(self, deadline):
        while self.alive():
            self._stderr()
            status = _api().WaitForSingleObject(self.process, min(50, _milliseconds(deadline)))
            if status not in (0, 258):
                raise c.WinError(c.get_last_error())
        value = w.DWORD()
        _checked(_api().GetExitCodeProcess(self.process, c.byref(value)))
        self.exit_code = value.value
        if self.trusted and self.worker_handle is not None:
            _wait_job_empty(self.job, deadline)
            if _api().WaitForSingleObject(self.worker_handle, 0) != 0:
                d._fail("ownership_unverified")
            _checked(_api().GetExitCodeProcess(self.worker_handle, c.byref(value)))
            self.exit_code = value.value
        self._stderr()
        return self.exit_code

    def close(self):
        if self.closed:
            return
        k = _api()
        deadline = time.monotonic() + 2
        if self.alive() or _job_active(self.job):
            _checked(k.TerminateJobObject(self.job, 1))
            if k.WaitForSingleObject(self.process, _milliseconds(deadline)) != 0:
                raise RuntimeError("cancellation_requires_intervention")
        _wait_job_empty(self.job, deadline)
        value = w.DWORD()
        _checked(k.GetExitCodeProcess(self.worker_handle or self.process, c.byref(value)))
        self.exit_code = value.value
        self._stderr()
        if self.worker_handle is not None:
            _checked(k.CloseHandle(self.worker_handle)); self.worker_handle = None
        self.pipe.close(); self.errors.close()
        _checked(k.CloseHandle(self.process)); self.process = None
        _checked(k.CloseHandle(self.job)); self.job = None
        self.closed = True


_NATIVE_CHILD_TYPE = _Child
_PREALLOCATION_TOKEN = object()


class _PreallocationDeadline(TimeoutError):
    def __init__(self, token, runtime, deadline, creation_token):
        if token is not _PREALLOCATION_TOKEN:
            raise TypeError("private deadline outcome required")
        super().__init__("probe deadline")
        self._proof = (runtime, deadline, creation_token)


def _is_preallocation_deadline(error, runtime, deadline, creation_token):
    return (type(error) is _PreallocationDeadline and creation_token is not None
            and error._proof[0] is runtime and error._proof[1] == deadline
            and error._proof[2] is creation_token)


class _PreallocationQuota(d.TrainingRunError):
    def __init__(self, token, runtime, deadline, creation_token):
        if token is not _PREALLOCATION_TOKEN:
            raise TypeError("private quota outcome required")
        super().__init__("provider_quota_exceeded")
        self._proof = (runtime, deadline, creation_token)


def _is_preallocation_quota(error, runtime, deadline, creation_token):
    return (type(error) is _PreallocationQuota and creation_token is not None
            and error._proof[0] is runtime and error._proof[1] == deadline
            and error._proof[2] is creation_token)


def _job_limits(trusted):
    limits = _JobLimit()
    limits.basic.flags = 0x2000
    if trusted is not None:
        from .training_capacity import production_timing
        from .training_gpu import host_memory_limit
        execution = trusted.request.to_dict()
        limits.basic.flags |= 0x200 | 0x8 | 0x4
        limits.basic.active = 8
        limits.basic.job_time = production_timing(execution).cpu * 10_000_000
        limits.job_memory = (host_memory_limit(execution) if "accelerator" in execution
                             else trusted.budget.process_memory_bytes)
    return limits


def _create(command, deadline, *, runtime, _creation_token=None):
    from core.trainer.training_executor import _command_for_runtime, _authorize_creation
    _authorize_creation(runtime)
    if command != _command_for_runtime(runtime):
        raise TypeError("fixed worker required")
    try:
        _milliseconds(deadline)
    except TimeoutError:
        raise _PreallocationDeadline(_PREALLOCATION_TOKEN, runtime, deadline, _creation_token) from None
    trusted = getattr(runtime, "_trusted_stage", None)
    try:
        limits = _job_limits(trusted)
    except d.TrainingRunError as error:
        if error.code != "provider_quota_exceeded":
            raise
        # A refusal here precedes allocation of any Windows job or process.
        raise _PreallocationQuota(_PREALLOCATION_TOKEN, runtime, deadline, _creation_token) from error
    k = _api()
    job = pipe = errors = attrs = None
    handles = []
    info = _ProcessInfo()
    transferred = False
    try:
        job = _handle(k.CreateJobObjectW(None, None))
        flags = w.DWORD()
        _checked(k.GetHandleInformation(job, c.byref(flags)))
        if flags.value & 1:
            d._fail("ownership_unverified")
        if trusted is not None:
            execution = trusted.request.to_dict()
        _checked(k.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
        if trusted is not None:
            observed_limits = _JobLimit()
            _checked(k.QueryInformationJobObject(job, 9, c.byref(observed_limits), c.sizeof(observed_limits), None))
            if ((observed_limits.basic.flags & limits.basic.flags) != limits.basic.flags
                    or observed_limits.basic.active != limits.basic.active
                    or observed_limits.basic.job_time != limits.basic.job_time
                    or observed_limits.job_memory != limits.job_memory):
                d._fail("ownership_unverified")
        pipe, endpoint = _pipe_pair(); handles.append(endpoint)
        errors, error_endpoint = _pipe_pair(synchronous_client=True); handles.append(error_endpoint)
        security = _Security(c.sizeof(_Security), None, True)
        null = _handle(k.CreateFileW("NUL", 0xc0000000, 3, c.byref(security), 3, 0, None)); handles.append(null)
        size = c.c_size_t()
        k.InitializeProcThreadAttributeList(None, 2, 0, c.byref(size))
        if not size.value:
            d._fail("executor_unavailable")
        buffer = c.create_string_buffer(size.value)
        _checked(k.InitializeProcThreadAttributeList(buffer, 2, 0, c.byref(size)))
        attrs = buffer
        jobs = (w.HANDLE * 1)(job)
        inherited = (w.HANDLE * len(handles))(*handles)
        _checked(k.UpdateProcThreadAttribute(attrs, 0, 0x2000D, jobs, c.sizeof(jobs), None, None))
        _checked(k.UpdateProcThreadAttribute(attrs, 0, 0x20002, inherited, c.sizeof(inherited), None, None))
        startup = _StartupEx(); startup.startup.cb = c.sizeof(startup)
        startup.startup.flags = 0x100
        startup.startup.stdin = null; startup.startup.stdout = null; startup.startup.stderr = error_endpoint
        startup.attributes = c.cast(attrs, w.LPVOID)
        args = command + ["windows-trusted" if trusted is not None else "windows", str(endpoint)]
        commandline = c.create_unicode_buffer(subprocess.list2cmdline(args))
        environment = c.create_unicode_buffer("\0\0")
        if trusted is not None:
            from .training_trusted_local import windows_system_environment
            values = {**windows_system_environment(),
                      "TEMP": str(trusted.path), "TMP": str(trusted.path), "USERPROFILE": str(trusted.path),
                      "APPDATA": str(trusted.path), "LOCALAPPDATA": str(trusted.path),
                      "CUDA_VISIBLE_DEVICES": execution.get("accelerator", {}).get("device_uuid", "-1")}
            environment = c.create_unicode_buffer("\0".join(f"{key}={value}" for key, value in sorted(values.items(), key=lambda pair: pair[0].lower())) + "\0\0")
        _checked(k.CreateProcessW(command[0], commandline, None, None, True,
            0x80000 | 0x400 | 0x08000000, environment, str(Path(command[0]).parent),
            c.byref(startup), c.byref(info)))
        _checked(k.CloseHandle(info.thread)); info.thread = None
        member = w.BOOL()
        _checked(k.IsProcessInJob(info.process, job, c.byref(member)))
        if not member.value:
            d._fail("ownership_unverified")
        child = (_Child(info.process, job, pipe, errors, trusted=True) if trusted is not None
                 else _Child(info.process, job, pipe, errors))
        runtime.native = child
        transferred = True
        return child
    finally:
        failures = []

        def cleanup(action):
            try:
                action()
            except BaseException as exc:
                failures.append(exc)

        if attrs is not None:
            cleanup(lambda: k.DeleteProcThreadAttributeList(attrs))
        if not transferred:
            deadline = time.monotonic() + 2
            if job is not None:
                if info.process:
                    cleanup(lambda: _checked(k.TerminateJobObject(job, 1)))
                    cleanup(lambda: _wait_job_empty(job, deadline))
                cleanup(lambda: _checked(k.CloseHandle(job)))
            if info.process:
                def wait_created():
                    timeout = max(0, math.ceil((deadline - time.monotonic()) * 1000))
                    if k.WaitForSingleObject(info.process, timeout) != 0:
                        raise RuntimeError("cancellation_requires_intervention")
                cleanup(wait_created)
                cleanup(lambda: _checked(k.CloseHandle(info.process)))
            if info.thread:
                cleanup(lambda: _checked(k.CloseHandle(info.thread)))
            for endpoint in (pipe, errors):
                if endpoint is not None:
                    cleanup(endpoint.close)
        for handle in handles:
            cleanup(lambda handle=handle: _checked(k.CloseHandle(handle)))
        if failures:
            if transferred:
                cleanup(child.close)
            raise RuntimeError("cancellation_requires_intervention") from None

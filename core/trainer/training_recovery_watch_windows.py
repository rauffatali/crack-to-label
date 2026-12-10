"""Narrow native job witness with creation-owned handles, not a new Trainer launcher.

A second process retains the job until it observes its group empty. On loss of
the controller it terminates that exact job, never a PID or a named object.
The job still has KILL_ON_JOB_CLOSE if both owners disappear. No path, model,
dataset, registry or arbitrary command is accepted by the witness process.
"""
import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve(strict=True).parents[2]))

from core.trainer import training_launch_windows as n
from core.trainer import training_run as d

_QUERY = 0x1000 | 0x100000
_JOB_QUERY_TERMINATE = 0x0004 | 0x0008


def _api():
    k = n._api()
    k.GetCurrentProcess.argtypes = []
    k.GetCurrentProcess.restype = w.HANDLE
    k.DuplicateHandle.argtypes = [w.HANDLE, w.HANDLE, w.HANDLE, c.POINTER(w.HANDLE),
                                  w.DWORD, w.BOOL, w.DWORD]
    k.DuplicateHandle.restype = w.BOOL
    return k


def current_identity():
    return n._identity(_api().GetCurrentProcess())


def _limits(k, job):
    limits = n._JobLimit()
    n._checked(k.QueryInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits), None))
    if not limits.basic.flags & 0x2000 or limits.basic.flags & (0x0800 | 0x1000):
        d._fail("ownership_unverified")


def _member(k, process, job):
    member = w.BOOL()
    n._checked(k.IsProcessInJob(process, job, c.byref(member)))
    if not member.value:
        d._fail("ownership_unverified")


def _duplicate(k, target, source, access=None):
    handle = w.HANDLE()
    n._checked(k.DuplicateHandle(k.GetCurrentProcess(), source, target, c.byref(handle),
                                  access or 0, False, 2 if access is None else 0))
    return int(handle.value)


def start(child, worker, fd, receipt, seconds):
    import msvcrt
    if (type(child) is not n._NATIVE_CHILD_TYPE or not child.trusted or child.closed
            or child.worker_handle is None or not child.alive()):
        d._fail("ownership_unverified")
    k = _api()
    _limits(k, child.job)
    if n._identity(child.worker_handle) != worker:
        d._fail("ownership_unverified")
    _member(k, child.worker_handle, child.job)
    _member(k, child.process, child.job)
    # Launch a fixed, isolated interpreter. Duplicate *into* its creation
    # handle, with no inheritable job/process handles and no name lookup.
    executable = Path(sys._base_executable).resolve(strict=True)
    script = Path(__file__).resolve(strict=True)
    from .training_trusted_local import windows_system_environment
    watcher = subprocess.Popen([str(executable), "-I", "-S", "-B", "-u", str(script)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        close_fds=True, cwd=str(executable.parent), env=windows_system_environment(),
        creationflags=0x08000000)
    try:
        target = int(watcher._handle)
        handles = {
            "job": _duplicate(k, target, child.job, _JOB_QUERY_TERMINATE),
            "controller": _duplicate(k, target, k.GetCurrentProcess(), _QUERY),
            "launcher": _duplicate(k, target, child.process, _QUERY),
            "worker": _duplicate(k, target, child.worker_handle, _QUERY),
            "receipt": _duplicate(k, target, msvcrt.get_osfhandle(fd)),
        }
        payload = {"handles": handles, "worker": worker, "controller": current_identity(),
                   "receipt": receipt.hex(), "seconds": int(seconds)}
        watcher.stdin.write(d._canonical(payload) + b"\n")
        watcher.stdin.flush()
        watcher.stdin.close()
        deadline = time.monotonic() + 10
        pipe = msvcrt.get_osfhandle(watcher.stdout.fileno())
        available = w.DWORD()
        while time.monotonic() < deadline and watcher.poll() is None:
            if k.PeekNamedPipe(pipe, None, 0, None, c.byref(available), None) and available.value >= 2:
                if watcher.stdout.read(2) == b"OK":
                    watcher.stdout.close()
                    return watcher
                break
            time.sleep(.025)
        d._fail("ownership_unverified")
    except BaseException:
        join(watcher, abort=True)
        raise


def join(watcher, *, abort=False):
    try:
        if abort and watcher.poll() is None:
            watcher.terminate()
        try:
            watcher.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Normal owner has already stopped its job before releasing us.
            watcher.terminate()
            watcher.wait(timeout=5)
    finally:
        for stream in (watcher.stdin, watcher.stdout):
            if stream is not None:
                stream.close()


def _serve():
    import msvcrt
    if sys.platform != "win32" or not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        return 2
    raw = sys.stdin.buffer.readline(8193)
    if not raw.endswith(b"\n") or len(raw) > 8192 or sys.stdin.buffer.read(1):
        return 2
    value = d._decode(raw[:-1], limit=8192)
    d._fields(value, ("handles", "worker", "controller", "receipt", "seconds"))
    handles = value["handles"]
    d._fields(handles, ("job", "controller", "launcher", "worker", "receipt"))
    for handle in handles.values():
        d._integer(handle, 1, 2**64-1)
    if len(set(handles.values())) != len(handles):
        return 2
    d._worker(value["worker"]); d._worker(value["controller"])
    d._integer(value["seconds"], 1, 24*3600+300)
    receipt = bytes.fromhex(value["receipt"])
    evidence = d._decode(receipt, limit=1024)
    d._fields(evidence, ("schema_version", "method", "watch_sha256", "secret"))
    d._sha(evidence["secret"])
    d._integer(evidence["schema_version"], 1, 1)
    d._sha(evidence["watch_sha256"])
    if evidence["method"] != "windows_job_empty" or receipt != d._canonical(evidence):
        return 2
    k = _api()
    job, controller, launcher, worker = (handles[key] for key in ("job", "controller", "launcher", "worker"))
    fd = msvcrt.open_osfhandle(handles["receipt"], os.O_WRONLY | os.O_BINARY)
    try:
        _limits(k, job)
        _member(k, worker, job); _member(k, launcher, job)
        if (n._identity(worker) != value["worker"] or n._identity(controller) != value["controller"]
                or k.WaitForSingleObject(controller, 0) != 258
                or k.WaitForSingleObject(worker, 0) != 258 or os.fstat(fd).st_size != 0):
            return 2
        sys.stdout.buffer.write(b"OK"); sys.stdout.buffer.flush()
        deadline = time.monotonic() + value["seconds"]
        while time.monotonic() < deadline:
            parent = k.WaitForSingleObject(controller, 100)
            if parent not in (0, 258):
                return 2
            if parent == 0 and n._job_active(job):
                n._checked(k.TerminateJobObject(job, 1))
                n._wait_job_empty(job, time.monotonic() + 5)
            if n._job_active(job) == 0:
                if any(k.WaitForSingleObject(handle, 5000) != 0 for handle in (launcher, worker)):
                    return 2
                if n._job_active(job) != 0:
                    return 2
                if os.write(fd, receipt) != len(receipt):
                    return 2
                os.fsync(fd)
                return 0
        return 2
    finally:
        os.close(fd)
        for handle in (worker, launcher, controller, job):
            n._checked(k.CloseHandle(handle))


if __name__ == "__main__":
    try:
        status = _serve()
    except BaseException:
        status = 2
    sys.exit(status)

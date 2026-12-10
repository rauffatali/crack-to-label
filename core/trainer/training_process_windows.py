"""Windows identity and pinned filesystem handles; no process launcher."""

from contextlib import contextmanager
import os
import sys

from core.trainer import training_run as d


def _api():
    if sys.platform != "win32":
        d._fail("executor_unavailable")
    import ctypes as c
    from ctypes import wintypes as w
    k = c.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateFileW": ([w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE], w.HANDLE),
        "CloseHandle": ([w.HANDLE], w.BOOL),
        "GetFileInformationByHandleEx": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD], w.BOOL),
        "SetFileInformationByHandle": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD], w.BOOL),
        "OpenProcess": ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
        "GetProcessTimes": ([w.HANDLE, w.LPVOID, w.LPVOID, w.LPVOID, w.LPVOID], w.BOOL),
        "GetProcessId": ([w.HANDLE], w.DWORD),
        "WaitForSingleObject": ([w.HANDLE, w.DWORD], w.DWORD),
        "CreateJobObjectW": ([w.LPVOID, w.LPCWSTR], w.HANDLE),
        "SetInformationJobObject": ([w.HANDLE, c.c_int, w.LPVOID, w.DWORD], w.BOOL),
        "InitializeProcThreadAttributeList": ([w.LPVOID, w.DWORD, w.DWORD, w.LPVOID], w.BOOL),
        "UpdateProcThreadAttribute": ([w.LPVOID, w.DWORD, c.c_size_t, w.LPVOID, c.c_size_t, w.LPVOID, w.LPVOID], w.BOOL),
        "DeleteProcThreadAttributeList": ([w.LPVOID], None),
    }
    try:
        getattr(k, "CreateProcessW")
        for name, (args, result) in signatures.items():
            f = getattr(k, name)
            f.argtypes, f.restype = args, result
    except AttributeError:
        d._fail("executor_unavailable")
    return c, w, k


def _close(handle):
    c, _, k = _api()
    if not k.CloseHandle(handle):
        raise c.WinError(c.get_last_error())


def _file_identity(handle):
    c, _, k = _api()
    class FileId(c.Structure):
        _fields_ = [("volume", c.c_ulonglong), ("identifier", c.c_ubyte * 16)]
    value = FileId()
    if not k.GetFileInformationByHandleEx(handle, 18, c.byref(value), c.sizeof(value)):
        raise c.WinError(c.get_last_error())
    return int(value.volume), int.from_bytes(bytes(value.identifier), "little")


def _attributes(handle):
    c, w, k = _api()
    class Attribute(c.Structure):
        _fields_ = [("attributes", w.DWORD), ("tag", w.DWORD)]
    value = Attribute()
    if not k.GetFileInformationByHandleEx(handle, 9, c.byref(value), c.sizeof(value)):
        raise c.WinError(c.get_last_error())
    return value.attributes


@contextmanager
def _pin_directory(path):
    c, _, k = _api()
    # Denying write/delete sharing prevents reparse modification and replacement.
    handle = k.CreateFileW(str(path), 0x80000020, 1, None, 3, 0x02200000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        if _attributes(handle) & 0x400 or not _attributes(handle) & 0x10:
            d._fail("unsafe_path")
        yield (*_file_identity(handle), handle)
    finally:
        _close(handle)


def _open_file(path, flags):
    c, _, k = _api()
    import msvcrt
    access = 0x80000000
    if flags & (os.O_RDWR | os.O_WRONLY):
        access |= 0x40000000
    disposition = 1 if flags & os.O_EXCL else 3
    handle = k.CreateFileW(str(path), access, 3, None, disposition, 0x00200000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        if _attributes(handle) & (0x400 | 0x10):
            d._fail("unsafe_path")
        fd = msvcrt.open_osfhandle(handle, (flags & (os.O_RDWR | os.O_WRONLY)) | os.O_BINARY)
    except BaseException:
        _close(handle)
        raise
    return fd


def _native_files():
    c, w, _ = _api()
    class Status(c.Structure):
        _fields_ = [("status_or_pointer", c.c_void_p), ("information", c.c_size_t)]
    try:
        n = c.WinDLL("ntdll", use_last_error=True)
        n.NtCreateFile.argtypes = [c.POINTER(w.HANDLE), w.ULONG, w.LPVOID,
            c.POINTER(Status), w.LPVOID, w.ULONG, w.ULONG, w.ULONG, w.ULONG, w.LPVOID, w.ULONG]
        n.NtCreateFile.restype = w.LONG
        n.NtSetInformationFile.argtypes = [w.HANDLE, c.POINTER(Status), w.LPVOID, w.ULONG, c.c_int]
        n.NtSetInformationFile.restype = w.LONG
        n.RtlNtStatusToDosError.argtypes = [w.LONG]
        n.RtlNtStatusToDosError.restype = w.ULONG
    except (AttributeError, OSError):
        d._fail("executor_unavailable")
    return c, w, n, Status


def _native_result(status, c, n):
    # Synchronous handles must complete here; pending/informational results are ambiguous.
    if status != 0:
        if status >= 0:
            d._fail("runtime_conflict")
        raise c.WinError(n.RtlNtStatusToDosError(status))


def _marker_name(name):
    if name == "owner.json":
        return
    if type(name) is not str or not name.startswith(".owner.") or not name.endswith(".pending"):
        d._fail("unsafe_path")
    d._uuid(name[7:-8])


def _open_marker(directory_handle, name, flags, *, delete=False, _artifact=False):
    """Open a fixed marker or broker pending leaf through the retained directory."""
    if _artifact:
        import re
        if not re.fullmatch(r"\.broker-[1-9][0-9]{0,5}", name):
            d._fail("unsafe_path")
    else:
        _marker_name(name)
    return _open_relative_file(directory_handle, name, flags, delete=delete)


def _open_relative_file(directory_handle, name, flags, *, delete=False):
    from .training_runtime import _name
    _name(name)
    c, w, n, Status = _native_files()
    import msvcrt
    class Unicode(c.Structure):
        _fields_ = [("length", w.USHORT), ("maximum", w.USHORT), ("buffer", w.LPWSTR)]
    class Attributes(c.Structure):
        _fields_ = [("length", w.ULONG), ("root", w.HANDLE), ("name", c.POINTER(Unicode)),
            ("attributes", w.ULONG), ("security", w.LPVOID), ("qos", w.LPVOID)]
    text = Unicode(len(name.encode("utf-16-le")), (len(name) + 1) * 2, name)
    attributes = Attributes(c.sizeof(Attributes), directory_handle, c.pointer(text), 0x40, None, None)
    access = 0x80100000 | (0x10000 if delete else 0)
    if flags & (os.O_WRONLY | os.O_RDWR):
        access |= 0x40000000
    handle, status = w.HANDLE(), Status()
    result = n.NtCreateFile(c.byref(handle), access, c.byref(attributes), c.byref(status),
        None, 0x80, 3, 2 if flags & os.O_EXCL else 1, 0x200060, None, 0)
    _native_result(result, c, n)
    try:
        if _attributes(handle.value) & (0x400 | 0x10):
            d._fail("unsafe_path")
        return msvcrt.open_osfhandle(handle.value, (flags & (os.O_WRONLY | os.O_RDWR)) | os.O_BINARY)
    except BaseException:
        _close(handle.value)
        raise


def _publish(directory_handle, pending, target, identity):
    """Publish within the captured source directory without reopening its pathname."""
    from .training_workspace import ARTIFACT_ROLES, SCIENTIFIC_CHECKPOINT_ROLES, RESUME_ARTIFACT_ROLE
    artifact = any(target == name for _, name, _ in (*ARTIFACT_ROLES, *SCIENTIFIC_CHECKPOINT_ROLES, RESUME_ARTIFACT_ROLE))
    if not artifact:
        _marker_name(pending)
        if pending == "owner.json" or target != "owner.json":
            d._fail("unsafe_path")
    fd = _open_marker(directory_handle, pending, os.O_RDONLY, delete=True, _artifact=artifact)
    _rename_open_file(fd, target, identity)


def _rename_open_file(fd, target, identity, *, replace=False):
    try:
        from .training_runtime import _name
        _name(target)
        info = os.fstat(fd)
        if info.st_nlink != 1 or (info.st_dev, info.st_ino) != identity:
            d._fail("unsafe_path")
        c, w, n, Status = _native_files()
        import msvcrt

        class Rename(c.Structure):
            _fields_ = [("replace", c.c_ubyte), ("root", w.HANDLE),
                        ("length", w.DWORD), ("name", w.WCHAR * (len(target) + 1))]

        value = Rename()
        # A NULL root renames within the source handle's pinned parent.
        value.replace, value.root = replace, None
        value.length, value.name = len(target.encode("utf-16-le")), target
        status = Status()
        result = n.NtSetInformationFile(msvcrt.get_osfhandle(fd), c.byref(status),
            c.byref(value), c.sizeof(value), 10)
        _native_result(result, c, n)
    finally:
        os.close(fd)


def _identity(handle):
    c, _, k = _api()
    times = [c.c_ulonglong() for _ in range(4)]
    if not k.GetProcessTimes(handle, *(c.byref(t) for t in times)):
        raise c.WinError(c.get_last_error())
    return {"platform": "windows", "pid": int(k.GetProcessId(handle)),
            "creation_filetime": str(times[0].value)}


def _alive(handle):
    _, _, k = _api()
    result = k.WaitForSingleObject(handle, 0)
    if result not in (0, 258):
        d._fail("ownership_unverified")
    return result == 258


def _open_verified(expected):
    c, _, k = _api()
    handle = k.OpenProcess(0x1000 | 0x100000, False, expected["pid"])
    if not handle:
        d._fail("ownership_unverified")
    try:
        if _identity(handle) != expected or not _alive(handle):
            d._fail("ownership_unverified")
        return handle
    except BaseException:
        _close(handle)
        raise


def _supported():
    """Check JOB_LIST support without creating a child or claiming containment."""
    try:
        c, w, k = _api()
        job = k.CreateJobObjectW(None, None)
        if not job:
            return False
        try:
            class Basic(c.Structure):
                _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
                    ("flags", w.DWORD), ("minimum", c.c_size_t), ("maximum", c.c_size_t),
                    ("active", w.DWORD), ("affinity", c.c_size_t),
                    ("priority", w.DWORD), ("scheduling", w.DWORD)]
            class Limits(c.Structure):
                _fields_ = [("basic", Basic), ("io", c.c_ulonglong * 6),
                    ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
                    ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]
            limits = Limits()
            limits.basic.flags = 0x2000
            if not k.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
                return False
            size = c.c_size_t()
            k.InitializeProcThreadAttributeList(None, 1, 0, c.byref(size))
            if not 0 < size.value <= 65536:
                return False
            buffer = c.create_string_buffer(size.value)
            if not k.InitializeProcThreadAttributeList(buffer, 1, 0, c.byref(size)):
                return False
            try:
                value = w.HANDLE(job)
                return bool(k.UpdateProcThreadAttribute(buffer, 0, 0x0002000D,
                    c.byref(value), c.sizeof(value), None, None))
            finally:
                k.DeleteProcThreadAttributeList(buffer)
        finally:
            _close(job)
    except (OSError, d.TrainingRunError):
        return False

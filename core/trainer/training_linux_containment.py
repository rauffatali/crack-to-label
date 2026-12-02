"""Single-threaded Linux provider bootstrap; no application import or launch authority."""

import ctypes as c
import errno
import os
from pathlib import Path
import platform
import stat
import sys


SUPPORTED_ABIS = frozenset(range(3, 9))
MAX_MEMORY = 512 * 1024 * 1024
FRAMEWORK_MEMORY = 6 * 1024**3
FRAMEWORK_TASK_LIMIT = 64
MAX_FDS = 64


class ContainmentUnavailable(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class _Rules(c.Structure):
    _fields_ = [("filesystem", c.c_uint64)]


class _PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [("access", c.c_uint64), ("fd", c.c_int32)]


class _Filter(c.Structure):
    _fields_ = [("code", c.c_ushort), ("jt", c.c_ubyte), ("jf", c.c_ubyte), ("value", c.c_uint32)]


class _Program(c.Structure):
    _fields_ = [("length", c.c_ushort), ("filters", c.POINTER(_Filter))]


def _checked(value):
    if value < 0:
        raise ContainmentUnavailable("Linux containment unavailable: errno=" + str(c.get_errno()))
    return value


def probe():
    """Read capability evidence without changing the calling process's policy."""
    if sys.platform != "linux" or platform.machine() != "x86_64" or os.geteuid() == 0:
        raise ContainmentUnavailable("unsupported provider platform or identity")
    return _landlock_api()


def _landlock_api():
    api = c.CDLL(None, use_errno=True)
    api.syscall.restype = c.c_long
    api.prctl.restype = c.c_int
    abi = _checked(api.syscall(444, None, 0, 1))
    if abi not in SUPPORTED_ABIS:
        raise ContainmentUnavailable("unqualified Landlock ABI")
    return api, abi


def _runtime_reads():
    # Exclude installed third-party packages from the trusted interpreter grant.
    library = Path(os.__file__).resolve(strict=True).parent
    roots = {path.resolve(strict=True) for path in library.iterdir()
             if path.name not in {"site-packages", "dist-packages", "__pycache__"}
             and (path.is_dir() or path.suffix in {".py", ".so"})}
    with open("/proc/self/maps", "rb") as stream:
        encoded = stream.read(1024 * 1024 + 1)
    if len(encoded) > 1024 * 1024:
        raise ContainmentUnavailable("runtime map exceeded bound")
    for line in encoded.splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5].startswith(b"/"):
            path = Path(os.fsdecode(fields[5])).resolve(strict=True)
            if not path.is_file():
                raise ContainmentUnavailable("unverified runtime image")
            roots.add(path)
    return roots


# Native x86-64 only. Every unlisted or future syscall is denied.
_READ_ONLY_CALLS = frozenset({
    0, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23, 24, 25, 28,
    35, 39, 60, 63, 79, 89, 96, 97, 98, 100, 102, 104, 107, 108, 110, 115,
    118, 120, 121, 124, 127, 130, 131, 186, 201, 204, 217, 219, 228, 229, 230,
    231, 262, 267, 270, 271, 318,
})


def _filter(api, *, writable=False, framework=False, gpu=False):
    allow, deny, kill = 0x7fff0000, 0x50000 | errno.EPERM, 0x80000000
    rows = [_Filter(0x20, 0, 0, 4), _Filter(0x15, 1, 0, 0xc000003e),
            _Filter(0x06, 0, 0, kill), _Filter(0x20, 0, 0, 0),
            _Filter(0x45, 0, 1, 0x40000000), _Filter(0x06, 0, 0, kill)]

    def dispatch(number, body):
        rows.append(_Filter(0x15, 0, len(body), number))
        rows.extend(_Filter(*row) for row in body)

    def choices(offset, values):
        return [(0x20, 0, 0, offset), *[(0x15, len(values) - i, 0, value)
                for i, value in enumerate(values)], (0x06, 0, 0, deny), (0x06, 0, 0, allow)]

    if not writable:
        for number in (1, 20):
            dispatch(number, choices(16, (2, 4)))
        for number, offset in ((2, 24), (257, 32)):
            dispatch(number, [(0x20, 0, 0, offset), (0x45, 0, 1, 0x400643),
                              (0x06, 0, 0, deny), (0x06, 0, 0, allow)])
    # Shared writable mappings bypass write syscalls; private mappings remain available.
    dispatch(9, [(0x20, 0, 0, 40), (0x45, 0, 3, 1), (0x20, 0, 0, 32),
                 (0x45, 0, 1, 2), (0x06, 0, 0, deny), (0x06, 0, 0, allow)])
    dispatch(157, choices(16, (39, 21)))
    # Python's local locks need private futexes, never cross-process shared futexes.
    dispatch(202, [(0x20, 0, 0, 24), (0x45, 1, 0, 128),
                   (0x06, 0, 0, deny), (0x06, 0, 0, allow)])
    if framework:
        # glibc must fall back to clone so seccomp can inspect flags directly.
        dispatch(435, [(0x06, 0, 0, 0x50026)])  # Linux ENOSYS, including when generated on Windows.
        dispatch(56, [(0x20, 0, 0, 20), (0x15, 1, 0, 0), (0x06, 0, 0, deny),
                      *choices(16, (0x3d0f00,))])
        dispatch(334, choices(32, (0, 1)))
        dispatch(72, choices(24, (0, 1, 2, 3, 1030)))  # Descriptor-local duplication, flags and inspection.
        dispatch(138, choices(16, (5,)))  # Read the owned staging filesystem's allocation.
    if gpu:
        from .training_gpu import DXG_COMMANDS
        dispatch(16, choices(24, DXG_COMMANDS))
    # Landlock mediates these staged-only filesystem operations. No writable host
    # file descriptor survives bootstrap and the only writable tree is quota bound.
    staged_calls = {1, 2, 20, 74, 75, 77, 82, 83, 84, 87, 257, 258, 263, 264, 316}
    framework_calls = {32} if framework else set()
    for number in sorted(_READ_ONLY_CALLS | (staged_calls if writable else set()) | framework_calls):
        dispatch(number, [(0x06, 0, 0, allow)])
    rows.append(_Filter(0x06, 0, 0, deny))
    filters = (_Filter * len(rows))(*rows)
    program = _Program(len(filters), filters)
    _checked(api.prctl(22, 2, c.byref(program), 0, 0))


def enforce(*, inputs, code, pipes=(2, 3, 4), seconds=60, staging=None, _namespace_staging=False,
            _framework_site=None, _cpu_seconds=None, _staged_file_bytes=None, _framework_memory=FRAMEWORK_MEMORY,
            _gpu=False):
    """Apply only in the creation-owned worker, before provider code or threads."""
    if staging is not None and not _namespace_staging:
        from .training_producer_staging import require_native
        require_native(staging)
    import resource
    import threading

    if _namespace_staging and staging != 5:
        raise ContainmentUnavailable("unverified staging descriptor")
    api, abi = _landlock_api() if _namespace_staging else probe()
    if _gpu:
        from .training_gpu import ADDRESS_SPACE, driver_files, scope_for, verify_device
        if not _namespace_staging or _framework_site is None or abi < 5:
            raise ContainmentUnavailable("unverified GPU containment")
        scope_for("self")
    if (len(threading.enumerate()) != 1 or tuple(pipes) != (2, 3, 4)
            or type(seconds) is not int or not 1 <= seconds <= (240 if _namespace_staging else 120)):
        raise ContainmentUnavailable("invalid bootstrap state")
    with open("/proc/self/status", "rb") as stream:
        status = stream.read(65537)
    fields = (b"CapEff:", b"CapPrm:", b"CapAmb:")
    if _namespace_staging:
        fields += (b"CapInh:", b"CapBnd:")
    status_rows = {row.split()[0]: row.split()[1] for row in status.splitlines()
                   if row.startswith(fields) and len(row.split()) == 2}
    if len(status) > 65536 or set(status_rows) != set(fields) or any(int(value, 16) for value in status_rows.values()):
        raise ContainmentUnavailable("privileged bootstrap")
    grants = {path: (4 | 8 | 1 if path.is_dir() else 4 | 1) for path in _runtime_reads()}
    for path in code:
        path = Path(path).resolve(strict=True)
        grants[path] = 4 | 8 if path.is_dir() else 4
    path = Path(inputs)
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ContainmentUnavailable("unverified input root")
    grants[path] = 4 | 8
    if _namespace_staging:
        grants[Path("/proc/self/status").resolve(strict=True)] = 4
    if _namespace_staging and _framework_site is not None:
        # FileFinder must list the stdlib directory to discover individually granted modules.
        grants[Path(os.__file__).resolve(strict=True).parent] = 8
        grants[_framework_site] = 4 | 8
        grants[Path("/usr/lib/x86_64-linux-gnu").resolve(strict=True)] = 4 | 8
        grants[Path("/dev/urandom")] = 4
        grants[Path("/proc/cpuinfo")] = 4
        grants[Path("/etc/os-release").resolve(strict=True)] = 4
    if _gpu:
        # Host root is outside the worker's single-UID user namespace.
        mapped_owner = int(Path("/proc/sys/kernel/overflowuid").read_text(encoding="ascii"))
        if mapped_owner == os.geteuid():
            raise ContainmentUnavailable("unverified GPU resource owner")
        device = verify_device(owner=mapped_owner)
        grants[device] = 4 | 2 | (1 << 15)
        grants[Path("/etc/ld.so.cache").resolve(strict=True)] = 4
        for driver in driver_files(owner=mapped_owner):
            grants[driver] = 4
    if len(grants) > 256:
        raise ContainmentUnavailable("read grant budget")
    for number in pipes:
        if not stat.S_ISFIFO(os.fstat(number).st_mode):
            raise ContainmentUnavailable("non-pipe inherited channel")
    ceiling = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if not 5 <= ceiling <= 1048576:
        raise ContainmentUnavailable("unbounded descriptor inventory")
    os.closerange(0, 2)
    os.closerange(6 if _namespace_staging else 5, ceiling)
    if _namespace_staging:
        from .training_capacity import MAX_FRAMEWORK_MEMORY, MAX_STAGING_BYTES
        if (type(_staged_file_bytes) is not int or not 1 <= _staged_file_bytes <= MAX_STAGING_BYTES // 2
                or _framework_memory not in (FRAMEWORK_MEMORY, MAX_FRAMEWORK_MEMORY)):
            raise ContainmentUnavailable("unverified staging file allowance")
        file_limit = _staged_file_bytes
    else:
        file_limit = 0
    framework = _framework_site is not None
    for kind, value in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, file_limit),
                        (resource.RLIMIT_NOFILE, MAX_FDS),
                        (resource.RLIMIT_NPROC, FRAMEWORK_TASK_LIMIT if framework else 1),
                        (resource.RLIMIT_AS, ADDRESS_SPACE if _gpu else
                         _framework_memory if _framework_site is not None else MAX_MEMORY)):
        resource.setrlimit(kind, (value, value))
    cpu = seconds if _cpu_seconds is None else _cpu_seconds
    if type(cpu) is not int or not 1 <= cpu <= seconds:
        raise ContainmentUnavailable("invalid CPU allowance")
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    _checked(api.prctl(38, 1, 0, 0, 0))
    handled = (1 << 15) - 1 | ((1 << 15) if abi >= 5 else 0)
    attribute = _Rules(handled)
    rules = _checked(api.syscall(444, c.byref(attribute), c.sizeof(attribute), 0))
    try:
        for path, access in sorted(grants.items(), key=lambda item: str(item[0])):
            descriptor = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                row = _PathRule(access, descriptor)
                _checked(api.syscall(445, rules, 1, c.byref(row), 0))
            finally:
                os.close(descriptor)
        if _namespace_staging:
            access = sum(1 << bit for bit in (1, 2, 3, 4, 5, 7, 8, 13, 14))
            row = _PathRule(access, staging)
            _checked(api.syscall(445, rules, 1, c.byref(row), 0))
        _checked(api.syscall(446, rules, 0))
    finally:
        os.close(rules)
    if _gpu:
        _filter(api, writable=True, framework=True, gpu=True)
    else:
        _filter(api, writable=_namespace_staging, framework=framework)
    if api.prctl(39, 0, 0, 0, 0) != 1 or api.prctl(21, 0, 0, 0, 0) != 2:
        raise ContainmentUnavailable("policy verification failed")
    return {"landlock_abi": abi, "no_new_privs": True, "seccomp": True}

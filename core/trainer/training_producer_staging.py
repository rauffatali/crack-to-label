"""Closed production admission and a disposable-process Linux staging engine."""

from dataclasses import dataclass
import hashlib

from core.trainer import training_run as d
from .training_workspace import RETAINED_POLICY_VERSIONS


@dataclass(frozen=True, slots=True)
class StagingIntent:
    """Requested kernel capacity, not a mount, writable descriptor or capability."""

    capacity_bytes: int
    inode_limit: int

    def __post_init__(self):
        d._integer(self.capacity_bytes, 1, 2 ** 63 - 1)
        d._integer(self.inode_limit, 1, 2 ** 31 - 1)

    @classmethod
    def from_dict(cls, value):
        d._fields(value, ("schema_version", "capacity_bytes", "inode_limit"))
        d._integer(value["schema_version"], 1, 1)
        return cls(value["capacity_bytes"], value["inode_limit"])


def _unavailable():
    # No backend may grant writes before mount identity, quotas and revocation are qualified.
    d._fail("executor_unavailable")


def prepare(request, admitted_sha256):
    """Validate intent before the supervisor acquires native resources."""
    from .training_workspace import ExecutionRequest
    d._sha(admitted_sha256)
    if type(request) is not ExecutionRequest or request.sha256 != admitted_sha256:
        d._fail("provider_preflight_failed")
    execution = request.to_dict()
    if "producer_staging" not in execution:
        return
    StagingIntent.from_dict(execution["producer_staging"])
    if execution.get("artifact_policy", {}).get("schema_version") in RETAINED_POLICY_VERSIONS:
        from .training_capacity import production_budget
        production_budget(request)
        return True
    _unavailable()


def receive(request, *, namespace_staging=False):
    """Check the authenticated wire commitment against the native launch mode."""
    d._fields(request, ("request_sha256", "binding", "epochs", "duration_seconds", "workspace", "execution"))
    d._sha(request["request_sha256"])
    execution = request["execution"]
    if type(execution) is not dict:
        d._fail("provider_preflight_failed")
    if hashlib.sha256(d._canonical(execution)).hexdigest() != request["request_sha256"]:
        d._fail("provider_preflight_failed")
    policy = execution.get("artifact_policy")
    if type(policy) is dict and policy.get("schema_version") in RETAINED_POLICY_VERSIONS and "producer_staging" not in execution:
        d._fail("provider_preflight_failed")
    if "producer_staging" not in execution:
        if namespace_staging:
            d._fail("provider_preflight_failed")
        return
    intent = StagingIntent.from_dict(execution["producer_staging"])
    if namespace_staging and type(policy) is dict and policy.get("schema_version") in RETAINED_POLICY_VERSIONS:
        import os
        from .training_capacity import PRODUCTION_STAGING_INODES, production_envelope
        envelope = production_envelope(execution["model"]["resource_name"])
        quota = os.fstatvfs(5)
        if ((intent.capacity_bytes, intent.inode_limit) != (envelope.staging, PRODUCTION_STAGING_INODES)
                or quota.f_frsize * quota.f_blocks != envelope.staging or quota.f_files != intent.inode_limit):
            d._fail("provider_quota_exceeded")
        return
    _unavailable()


def launch_channels(incoming, outgoing, errors, *, staging=None):
    """Keep the legacy pipe slots closed to unqualified staging descriptors."""
    if staging is not None:
        _unavailable()
    channels = (incoming, outgoing, errors)
    for descriptor in channels:
        d._integer(descriptor, 0, 2 ** 31 - 1)
    if len(set(channels)) != 3:
        d._fail("provider_preflight_failed")
    return tuple(zip(channels, (3, 4, 2), strict=True))


def require_native(staging):
    """No caller-supplied object can stand in for native mount/quota authority."""
    _unavailable()


def disposable_test_resource(request, admitted_sha256, parent, *, disposable_process=False, capacity=None):
    """Create native test storage; the caller irreversibly enters private namespaces.

    This is deliberately separate from production admission and never launches
    provider code. The caller must be a dedicated, single-threaded test process.
    """
    from .training_workspace import ExecutionRequest
    d._sha(admitted_sha256)
    if (disposable_process is not True or type(request) is not ExecutionRequest
            or request.sha256 != admitted_sha256):
        d._fail("provider_preflight_failed")
    value = request.to_dict()
    if "producer_staging" not in value:
        d._fail("provider_preflight_failed")
    intent = StagingIntent.from_dict(value["producer_staging"])
    from .training_capacity import resolve, CapacityGrant
    if capacity is not None and type(capacity) is not CapacityGrant:
        d._fail("provider_preflight_failed")
    resolve(request, capacity._run if capacity is not None else None,
            capacity._workspace if capacity is not None else None, capacity)
    keywords = {"capacity": capacity} if capacity is not None else {}
    return _DisposableResource(intent, admitted_sha256, parent, **keywords)


class _DisposableResource:
    """Creation-owned tmpfs and read custody, confined to a disposable controller."""

    def __init__(self, intent, request_sha256, parent, *, capacity=None):
        import ctypes
        import os
        from pathlib import Path
        import secrets
        import stat
        import sys
        import threading

        from .training_capacity import resolve, CapacityGrant
        if capacity is not None and type(capacity) is not CapacityGrant:
            d._fail("provider_preflight_failed")
        limits = (resolve(capacity._request, capacity._run, capacity._workspace, capacity)
                  if capacity is not None else {"staging_bytes": 2*1024*1024, "staging_inodes": 32})
        if (capacity is not None and (request_sha256 != capacity._request.sha256
                or intent.capacity_bytes != limits["staging_bytes"] or intent.inode_limit != limits["staging_inodes"])):
            d._fail("provider_preflight_failed")
        if (sys.platform != "linux" or os.geteuid() == 0
                or len(threading.enumerate()) != 1
                or intent.capacity_bytes > limits["staging_bytes"] or intent.inode_limit > limits["staging_inodes"]
                or intent.capacity_bytes % os.sysconf("SC_PAGE_SIZE")):
            d._fail("executor_unavailable")
        parent = Path(parent)
        if not parent.is_absolute() or parent != parent.resolve(strict=True):
            d._fail("unsafe_path")
        self.request_sha256, self.intent = request_sha256, intent
        self._capacity = capacity
        self._owner = os.getpid()
        self._mounted = self._closed = False
        self._init_pid = self._init_fd = None
        self._writers, self._artifacts = [], {}
        self._family_admitted = self._reaped = self._revoked = False
        self._directory_fd = self._mount_fd = None
        self._api = ctypes.CDLL(None, use_errno=True)
        self._api.unshare.argtypes = [ctypes.c_int]
        self._api.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                                    ctypes.c_ulong, ctypes.c_char_p]
        self._api.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(parent_fd)
            if info.st_uid != os.geteuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                d._fail("unsafe_path")
            leaf = "native-staging-" + secrets.token_hex(12)
            os.mkdir(leaf, 0o700, dir_fd=parent_fd)
            self.root = parent / leaf
            self._directory_fd = os.open(leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                          | os.O_CLOEXEC, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
        self._root_identity = self._identity(os.fstat(self._directory_fd))
        self.path = self.root / "quota"
        uid, gid = os.geteuid(), os.getegid()
        original_mount = os.readlink("/proc/self/ns/mnt")
        try:
            self._checked(self._api.unshare(0x10000000 | 0x20000 | 0x20000000), "unshare")
            for name, value in (("uid_map", f"0 {uid} 1\n"), ("setgroups", "deny\n"),
                                ("gid_map", f"0 {gid} 1\n")):
                with open("/proc/self/" + name, "w", encoding="ascii") as stream:
                    stream.write(value)
            if os.readlink("/proc/self/ns/mnt") == original_mount:
                raise RuntimeError("private mount namespace missing")
            self._checked(self._api.mount(None, b"/", None, (1 << 14) | (1 << 18), None),
                          "private propagation")
            with open("/proc/self/mountinfo", encoding="utf-8") as stream:
                if any(any(word.startswith(("shared:", "master:", "propagate_from:"))
                           for word in line.split(" - ")[0].split()[6:]) for line in stream):
                    raise RuntimeError("shared mount propagation")
            os.mkdir("quota", 0o700, dir_fd=self._directory_fd)
            self._verify_root()
            options = f"size={intent.capacity_bytes},nr_inodes={intent.inode_limit},mode=0700"
            self._checked(self._api.mount(b"tmpfs", os.fsencode(self.path), b"tmpfs",
                                         2 | 4 | 8, options.encode("ascii")), "mount tmpfs")
            self._mounted = True
            self._mount_fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                     | os.O_CLOEXEC)
            self._mount_identity = self._identity(os.fstat(self._mount_fd))
            space = os.fstatvfs(self._mount_fd)
            if (space.f_blocks * space.f_frsize != intent.capacity_bytes
                    or space.f_files != intent.inode_limit):
                raise RuntimeError("kernel quota dimensions differ")
            with open("/proc/self/mountinfo", encoding="utf-8") as stream:
                rows = [line for line in stream if line.split()[4] == str(self.path)]
            if len(rows) != 1 or " - tmpfs " not in rows[0]:
                raise RuntimeError("tmpfs mount identity missing")
            self.mount_evidence = rows[0].strip()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _identity(info):
        return info.st_dev, info.st_ino

    @staticmethod
    def _checked(result, operation):
        import ctypes
        import os
        if result < 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), operation)
        return result

    def _owner_only(self):
        import os
        if os.getpid() != self._owner or self._closed:
            raise RuntimeError("resource owner or lifetime mismatch")

    def _verify_root(self):
        import os
        self._owner_only()
        if (self._identity(os.stat(self.root, follow_symlinks=False)) != self._root_identity
                or self._identity(os.fstat(self._directory_fd)) != self._root_identity):
            raise RuntimeError("creation-owned directory replaced")

    def create_artifact(self, name):
        """Pin a newly created read-only file before any producer exists."""
        import os
        import re
        if (type(name) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
                or name in self._artifacts or self._init_pid is not None):
            raise ValueError("closed artifact name or admission order")
        self._verify_root()
        fd = os.open(name, os.O_RDONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=self._mount_fd)
        info = os.fstat(fd)
        if info.st_dev != self._mount_identity[0]:
            os.close(fd)
            raise RuntimeError("artifact escaped owned mount")
        self._artifacts[name] = fd, self._identity(info)

    def test_writer_grant(self):
        """Metadata for the trusted test bootstrap, never production admission."""
        self._verify_root()
        return {"request_sha256": self.request_sha256, "path": str(self.path),
                "device": self._mount_identity[0], "inode": self._mount_identity[1],
                "capacity_bytes": self.intent.capacity_bytes, "inode_limit": self.intent.inode_limit}

    def start_init(self, entry, *, inherited_fds=()):
        """Fork exactly one namespace init; only named bootstrap channels survive."""
        import os
        self._verify_root()
        if self._init_pid is not None or not callable(entry):
            raise RuntimeError("init already created or entry missing")
        if (type(inherited_fds) is not tuple or len(inherited_fds) != 1
                or any(type(fd) is not int or fd < 3 or fd >= 64 for fd in inherited_fds)):
            raise ValueError("invalid bootstrap descriptors")
        _unix_bootstrap(inherited_fds[0])
        pid = os.fork()
        if pid == 0:
            try:
                for fd in range(3, 64):
                    if fd not in inherited_fds:
                        try:
                            os.close(fd)
                        except OSError as error:
                            import errno
                            if error.errno != errno.EBADF:
                                raise
                if os.getpid() != 1:
                    raise RuntimeError("created child is not namespace PID1")
                entry()
            except BaseException as error:
                import json
                import traceback
                record = {"event": "error", "phase": "init_entry", "pid": os.getpid(),
                          "type": type(error).__name__, "errno": getattr(error, "errno", None),
                          "error": str(error), "traceback": traceback.format_exc(limit=5)[-2200:]}
                try:
                    import socket
                    with socket.socket(family=socket.AF_UNIX, type=socket.SOCK_SEQPACKET,
                                       fileno=os.dup(inherited_fds[0])) as channel:
                        channel.send(json.dumps(record).encode())
                except BaseException:
                    os.write(2, (json.dumps(record) + "\n").encode())
            finally:
                os._exit(121)
        self._init_pid = pid
        try:
            self._init_fd = os.pidfd_open(pid, 0)
        except BaseException:
            # This PID is our unreaped direct child, so it cannot have been reused.
            import signal
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            self._reaped = True
            raise
        return pid

    @staticmethod
    def _pidfd_pid(fd):
        import os
        if os.readlink(f"/proc/self/fd/{fd}") != "anon_inode:[pidfd]":
            raise ValueError("pidfd required")
        with open(f"/proc/self/fdinfo/{fd}", encoding="ascii") as stream:
            return int(next(line for line in stream if line.startswith("Pid:")).split()[1])

    @staticmethod
    def _parent_and_namespace_pid(pid):
        with open(f"/proc/{pid}/status", encoding="ascii") as stream:
            rows = stream.read(65536).splitlines()
        return (int(next(row for row in rows if row.startswith("PPid:")).split()[1]),
                int(next(row for row in rows if row.startswith("NSpid:")).split()[-1]))

    def bind_test_writers(self, writer_pidfd, descendant_pidfd):
        """Retain pidfds from the owned bootstrap after verifying live parentage."""
        import os
        self._owner_only()
        if self._init_fd is None or self._family_admitted:
            raise RuntimeError("invalid family admission order")
        copies = []
        try:
            for fd in (writer_pidfd, descendant_pidfd):
                copies.append(os.dup(fd))
            writer, descendant = map(self._pidfd_pid, copies)
            if (self._parent_and_namespace_pid(self._init_pid)[1] != 1
                    or self._parent_and_namespace_pid(writer) != (self._init_pid, 2)
                    or self._parent_and_namespace_pid(descendant) != (writer, 3)
                    or any(self._terminal(fd, 0) for fd in copies)):
                raise RuntimeError("unbound or terminated writer family")
            self._writers = copies
            self._family_admitted = True
            return writer, descendant
        except BaseException:
            for fd in copies:
                os.close(fd)
            raise

    @staticmethod
    def _terminal(fd, timeout_ms):
        import select
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        rows = poll.poll(timeout_ms)
        if any(mask & select.POLLNVAL for _, mask in rows):
            raise RuntimeError("invalid lifetime descriptor")
        return bool(rows)

    def revoke(self):
        """Kill owned PID1, poll non-child lifetimes and reap only our child."""
        import os
        import signal
        self._owner_only()
        if self._init_fd is None:
            if self._init_pid is not None and not self._reaped:
                raise RuntimeError("init custody lost")
            return
        if not self._terminal(self._init_fd, 0):
            signal.pidfd_send_signal(self._init_fd, signal.SIGKILL)
        for fd in [self._init_fd, *self._writers]:
            if not self._terminal(fd, 1500):
                raise RuntimeError("writer termination unverified")
        if not self._reaped:
            pid, status = os.waitpid(self._init_pid, 0)
            if pid != self._init_pid:
                raise RuntimeError("wrong direct child reaped")
            self.init_wait_status = status
            self._reaped = True
        self._revoked = self._family_admitted

    def read_artifact(self, name):
        """Read pinned opaque bytes only after every admitted writer is terminal."""
        import os
        self._owner_only()
        if not self._revoked or not all(self._terminal(fd, 0) for fd in self._writers):
            raise RuntimeError("writers not revoked")
        fd, identity = self._artifacts[name]
        info = os.fstat(fd)
        if self._identity(info) != identity or info.st_size > self.intent.capacity_bytes:
            raise RuntimeError("artifact identity or quota changed")
        data = os.pread(fd, self.intent.capacity_bytes + 1, 0)
        if len(data) != info.st_size:
            raise RuntimeError("artifact readback changed")
        return data

    def close(self):
        """Never release the mount while a writer lifetime remains uncertain."""
        import os
        if self._closed:
            return
        self._owner_only()
        self.revoke()
        for fd, identity in self._artifacts.values():
            if self._identity(os.fstat(fd)) != identity:
                raise RuntimeError("artifact custody lost; descriptor must not be closed")
        for fd, _ in self._artifacts.values():
            os.close(fd)
        self._artifacts.clear()
        for fd in self._writers:
            os.close(fd)
        self._writers.clear()
        if self._init_fd is not None:
            os.close(self._init_fd)
            self._init_fd = None
        if self._mount_fd is not None:
            os.close(self._mount_fd)
            self._mount_fd = None
        if self._mounted:
            self._verify_root()
            self._checked(self._api.umount2(os.fsencode(self.path), 0), "unmount tmpfs")
            self._mounted = False
        if self._directory_fd is not None:
            os.close(self._directory_fd)
            self._directory_fd = None
        self._closed = True

    def __enter__(self):
        self._owner_only()
        return self

    def __exit__(self, kind, value, traceback):
        self.close()


def _unix_bootstrap(fd):
    import os
    import socket
    import stat
    if not stat.S_ISSOCK(os.fstat(fd).st_mode):
        raise RuntimeError("bootstrap must not transfer filesystem authority")
    with socket.socket(family=socket.AF_UNIX, type=socket.SOCK_SEQPACKET,
                       fileno=os.dup(fd)) as channel:
        if (channel.getsockopt(socket.SOL_SOCKET, socket.SO_DOMAIN) != socket.AF_UNIX
                or channel.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_SEQPACKET):
            raise RuntimeError("private Unix bootstrap socket required")


def confine_disposable_writer(grant, request_sha256, *, diagnostic_fds, bootstrap_fd):
    """Landlock confinement for the dedicated native test bootstrap only.

    Existing writable descriptors are authority, so audit before creating rules.
    The bootstrap must close its explicitly named socket before producing bytes.
    """
    import ctypes
    import fcntl
    import os
    import platform
    import stat
    import sys

    d._sha(request_sha256)
    d._fields(grant, ("request_sha256", "path", "device", "inode", "capacity_bytes", "inode_limit"))
    if (grant["request_sha256"] != request_sha256 or sys.platform != "linux"
            or platform.machine() != "x86_64" or type(diagnostic_fds) is not tuple
            or type(bootstrap_fd) is not int or bootstrap_fd < 3
            or set(diagnostic_fds) != {1, 2}):
        d._fail("provider_preflight_failed")
    _unix_bootstrap(bootstrap_fd)
    expected = {0, 1, 2, bootstrap_fd}
    present = set()
    for fd in range(64):
        try:
            info = os.fstat(fd)
        except OSError as error:
            import errno
            if error.errno != errno.EBADF:
                raise
            continue
        present.add(fd)
        mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
        valid = ((fd == 0 and stat.S_ISCHR(info.st_mode) and mode == os.O_RDONLY)
                 or (fd in diagnostic_fds and stat.S_ISFIFO(info.st_mode) and mode == os.O_WRONLY)
                 or (fd == bootstrap_fd and stat.S_ISSOCK(info.st_mode)))
        if not valid:
            raise RuntimeError("unapproved inherited authority")
    if present != expected:
        raise RuntimeError("inherited descriptor inventory mismatch")
    api = ctypes.CDLL(None, use_errno=True)
    api.syscall.restype = ctypes.c_long
    checked = _DisposableResource._checked
    abi = checked(api.syscall(444, None, 0, 1), "Landlock ABI")
    if abi not in range(5, 9):
        raise RuntimeError("unqualified Landlock ABI")

    class Rules(ctypes.Structure):
        _fields_ = [("filesystem", ctypes.c_uint64)]

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int)]

    path = os.open(grant["path"], os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    rules = None
    try:
        if _DisposableResource._identity(os.fstat(path)) != (grant["device"], grant["inode"]):
            raise RuntimeError("staging mount replaced")
        space = os.fstatvfs(path)
        if (space.f_blocks * space.f_frsize != grant["capacity_bytes"]
                or space.f_files != grant["inode_limit"]):
            raise RuntimeError("staging quota identity mismatch")
        handled = (1 << 16) - 1
        attribute = Rules(handled)
        rules = checked(api.syscall(444, ctypes.byref(attribute), ctypes.sizeof(attribute), 0),
                        "Landlock create")
        row = PathRule(handled, path)
        checked(api.syscall(445, rules, 1, ctypes.byref(row), 0), "Landlock grant")
        checked(api.prctl(38, 1, 0, 0, 0), "no_new_privs")
        checked(api.syscall(446, rules, 0), "Landlock enforce")
    finally:
        os.close(path)
        if rules is not None:
            os.close(rules)
    return {"landlock_abi": abi, "request_sha256": request_sha256}

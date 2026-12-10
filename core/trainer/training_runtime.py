"""Explicit owned runtime foundations; no lifecycle facts, launch or cleanup."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
import math
import os
from pathlib import Path
import stat
import sys
import threading
import time

from core.trainer import training_run as d
from core.trainer import training_run_paths as p


_OWNER_FIELDS = ("schema_version", "store_id", "scope_id", "run_id", "launch_nonce", "directory_identity")
_TOKEN = object()


def _decode_owner(encoded):
    try:
        if type(encoded) is not bytes:
            d._fail()
        value = d._decode(encoded, limit=8192, depth=4)
        d._fields(value, _OWNER_FIELDS)
        d._integer(value["schema_version"], 1, 1)
        for field in ("store_id", "run_id", "launch_nonce"):
            d._uuid(value[field])
        d._sha(value["scope_id"])
        d._identity(value["directory_identity"])
        if d._canonical(value) != encoded:
            d._fail()
        return value
    except d.TrainingRunError:
        d._fail("runtime_conflict")


def _name(name):
    if type(name) is not str or not name or name in (".", "..") or any(c in name for c in "/\\:\0"):
        d._fail("unsafe_path")


def _identity(info):
    return {"platform": p.paths.platform_name(), "device": str(info.st_dev), "inode": str(info.st_ino)}


class _Directory:
    def __init__(self, path, fd, identity, windows_handle=None, *, detached=False, parent=None, name=None):
        self.path, self.fd, self.identity = path, fd, identity
        self.windows_handle = windows_handle
        self.active = True
        self._detached, self._parent, self._name = detached, parent, name

    def check(self):
        if not self.active:
            d._fail("unsafe_path")
        if self._detached:
            if _identity(os.fstat(self.fd)) != self.identity:
                d._fail("unsafe_path")
            if self._parent is not None:
                self._parent.check()
                named = os.stat(self._name, dir_fd=self._parent.fd, follow_symlinks=False)
                if not stat.S_ISDIR(named.st_mode) or _identity(named) != self.identity:
                    d._fail("unsafe_path")
        elif p.paths.directory_identity(self.path) != self.identity:
            d._fail("unsafe_path")

    @contextmanager
    def child(self, name, *, create=False, existing=False):
        _name(name)
        self.check()
        path = self.path / name
        if create:
            try:
                if sys.platform == "win32":
                    path.mkdir(mode=0o700)
                else:
                    os.mkdir(name, mode=0o700, dir_fd=self.fd)
            except FileExistsError:
                if not existing:
                    d._fail("runtime_conflict")
        with _pin(path, parent=self, name=name) as child:
            yield child
            child.check()
        self.check()

    @contextmanager
    def file(self, name, flags):
        _name(name)
        self.check()
        if sys.platform == "win32":
            from .training_process_windows import _open_file, _open_marker
            fd = (_open_marker(self.windows_handle, name, flags)
                  if name == "owner.json" or name.startswith(".owner.")
                  else _open_file(self.path / name, flags))
        else:
            fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                         0o600, dir_fd=self.fd)
        try:
            self.same_file(name, fd)
            yield fd
            self.same_file(name, fd)
        finally:
            os.close(fd)

    def same_file(self, name, fd):
        self.check()
        before = os.fstat(fd)
        if sys.platform == "win32":
            after = p._regular(self.path / name)
        else:
            after = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or after.st_nlink != 1
                or (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)):
            d._fail("unsafe_path")
        return before

    def read(self, name, *, expected_identity=None):
        with self.file(name, os.O_RDONLY) as fd:
            before = os.fstat(fd)
            if expected_identity is not None and _identity(before) != expected_identity:
                d._fail("unsafe_path")
            if before.st_size > 8192:
                d._fail("runtime_conflict")
            encoded = bytearray()
            while len(encoded) <= 8192:
                part = os.read(fd, 8193 - len(encoded))
                if not part:
                    break
                encoded.extend(part)
            if len(encoded) > 8192 or p._file_state(os.fstat(fd)) != p._file_state(before):
                d._fail("runtime_conflict")
            return bytes(encoded)

    def publish(self, pending, target, *, identity=None):
        self.check()
        if sys.platform == "win32":
            from .training_process_windows import _publish
            _publish(self.windows_handle, pending, target,
                     (int(identity["device"]), int(identity["inode"])))
        elif sys.platform == "linux":
            import ctypes as c
            libc = c.CDLL(None, use_errno=True)
            rename = getattr(libc, "renameat2", None)
            if rename is None:
                d._fail("executor_unavailable")
            rename.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_char_p, c.c_uint]
            rename.restype = c.c_int
            if rename(self.fd, pending.encode("ascii"), self.fd, target.encode("ascii"), 1):
                code = c.get_errno()
                raise OSError(code, "Runtime marker publication failed.")
        else:
            d._fail("executor_unavailable")
        if self.fd is not None:
            os.fsync(self.fd)
        self.check()


@contextmanager
def _pin(path, *, parent=None, name=None):
    with ExitStack() as stack:
        if sys.platform == "win32":
            from .training_process_windows import _pin_directory
            components = [path] if parent is not None else list(reversed(path.parents)) + [path]
            for ordinal, component in enumerate(components, 1):
                try:
                    device, inode, handle = stack.enter_context(_pin_directory(component))
                except OSError as error:
                    role = ("volume-root" if component == Path(path.anchor) else
                            "target-directory" if component == path else "ancestor")
                    error._ctl_pin_context = (ordinal, len(components), role)
                    raise
            identity = {"platform": "windows", "device": str(device), "inode": str(inode)}
            fd = None
        elif sys.platform == "linux":
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            if parent is None:
                fd = os.open(path.anchor, flags)
                stack.callback(os.close, fd)
                for component in path.parts[1:]:
                    fd = os.open(component, flags, dir_fd=fd)
                    stack.callback(os.close, fd)
            else:
                fd = os.open(name, flags, dir_fd=parent.fd)
                stack.callback(os.close, fd)
            identity = _identity(os.fstat(fd))
        else:
            d._fail("executor_unavailable")
        detached = parent is not None and parent._detached
        value = _Directory(path, fd, identity, handle if sys.platform == "win32" else None,
                           detached=detached, parent=parent if detached else None, name=name)
        try:
            value.check()
            yield value
            value.check()
        finally:
            value.active = False


def _store(store):
    from .training_run_store import TrainingRunStore
    if type(store) is not TrainingRunStore or not store._writable:
        d._fail("run_store_read_only")
    return p._root(store._project)


@contextmanager
def _guard_errors():
    try:
        yield
    except OSError:
        d._fail("runtime_conflict")


@contextmanager
def _observation_lock(root):
    """Coordinate through an existing lock without initialization or repair."""
    with _guard_errors(), _pin(root) as directory, directory.file(".storage.lock", os.O_RDWR) as fd:
        if os.fstat(fd).st_size != 1:
            d._fail("run_store_unavailable")
        acquired = False
        deadline = time.monotonic() + 5
        try:
            while True:
                try:
                    _native_lock(fd, True)
                    acquired = True
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        d._fail("run_store_busy")
                    time.sleep(min(.01, max(0, deadline - time.monotonic())))
            if os.fstat(fd).st_size != 1:
                d._fail("run_store_unavailable")
            yield
        finally:
            if acquired:
                _native_lock(fd, False)


def _prepare_lease(store, *, create=True):
    """Prepare a persistent lock under the short run lock, without acquiring it."""
    from .training_run_store import _verify_recovery_binding
    if type(create) is not bool:
        d._fail("runtime_conflict")
    root = _store(store)
    retained = None
    try:
        with p._mutex(root), (p._lock(root) if create else _observation_lock(root)), _guard_errors():
            p._verify(store._project, root, store._marker, coordinated=True)
            _verify_recovery_binding(root, store._marker)
            with _pin(root) as directory:
                flags = os.O_RDWR
                missing = p._regular(root / ".executor.lock", required=False) is None
                if missing and not create:
                    d._fail("runtime_missing")
                if missing:
                    flags |= os.O_CREAT | os.O_EXCL
                with directory.file(".executor.lock", flags) as fd:
                    if missing:
                        if os.write(fd, b"\0") != 1:
                            d._fail("runtime_conflict")
                        os.fsync(fd)
                    if os.fstat(fd).st_size != 1:
                        d._fail("runtime_conflict")
                    retained = os.dup(fd)
        prepared = _PreparedLease(_TOKEN, store, retained)
        retained = None  # Ownership transfers only after all enclosing contexts exit.
        return prepared
    finally:
        if retained is not None:
            os.close(retained)


class _PreparedLease:
    def __init__(self, token, store, fd):
        if token is not _TOKEN:
            d._fail("runtime_conflict")
        self.store, self.fd, self.locked = store, fd, False

    def close(self):
        if self.locked:
            d._fail("runtime_conflict")
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @contextmanager
    def acquire(self, *, timeout=1.0):
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 <= timeout <= 5
                or self.locked or self.fd is None):
            d._fail("runtime_conflict")
        with _guard_errors(), _pin(_store(self.store)) as directory:
            directory.same_file(".executor.lock", self.fd)
            if os.fstat(self.fd).st_size != 1:
                d._fail("runtime_conflict")
            deadline = time.monotonic() + timeout
            while True:
                try:
                    _native_lock(self.fd, True)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        d._fail("run_store_busy")
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))
            self.locked = True
            lease = _ExecutorLease(_TOKEN, self)
            try:
                directory.same_file(".executor.lock", self.fd)
                yield lease
                directory.same_file(".executor.lock", self.fd)
            finally:
                lease.active = False
                try:
                    _native_lock(self.fd, False)
                finally:
                    self.locked = False


def _native_lock(fd, acquire):
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)
    elif sys.platform == "linux":
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN)
    else:
        d._fail("executor_unavailable")


class _ExecutorLease:
    def __init__(self, token, prepared):
        if token is not _TOKEN:
            d._fail("runtime_conflict")
        self.prepared, self.active, self.thread = prepared, True, threading.get_ident()

    def check(self, store):
        if (not self.active or not self.prepared.locked or self.prepared.store is not store
                or self.thread != threading.get_ident()):
            d._fail("runtime_conflict")


def _claim(connection, store, run_id, nonce):
    from .training_run_store import _load, _validate_store
    d._uuid(run_id)
    d._uuid(nonce)
    _validate_store(connection, store._marker)
    value = _load(connection, run_id, store._marker).to_dict()
    if value["launch"] is None or value["launch"]["nonce"] != nonce:
        d._fail("run_conflict")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeBinding:
    _encoded: bytes

    def to_dict(self):
        return _decode_owner(self._encoded)


def _owner(directory, value, *, expected_identity=None):
    encoded = directory.read("owner.json", expected_identity=expected_identity)
    marker = _decode_owner(encoded)
    expected = {"schema_version": 1, "store_id": value["store_id"], "scope_id": value["scope_id"],
        "run_id": value["run_id"], "launch_nonce": value["launch"]["nonce"],
        "directory_identity": directory.identity}
    if marker != expected or (value["launch"]["runtime_identity"] is not None
                              and value["launch"]["runtime_identity"] != directory.identity):
        d._fail("runtime_conflict")
    if sys.platform == "win32":
        names = {entry.name for entry in directory.path.iterdir()}
    else:
        names = set(os.listdir(directory.fd))
    expected_names = {"owner.json"}
    watch = value["launch"].get("recovery_watch")
    if watch is not None and watch["method"] == "windows_job":
        from .training_recovery_watch import RECEIPT
        expected_names.add(RECEIPT)
        with directory.file(RECEIPT, os.O_RDONLY) as fd:
            if _identity(os.fstat(fd)) != watch["receipt_identity"]:
                d._fail("runtime_conflict")
    if names != expected_names:
        d._fail("runtime_conflict")
    return RuntimeBinding(encoded)


def _provision(store, run_id, *, nonce, lease):
    if type(lease) is not _ExecutorLease:
        d._fail("runtime_conflict")
    lease.check(store)
    root = _store(store)
    with store._session() as connection, _guard_errors():
        value = _claim(connection, store, run_id, nonce)
        if value["state"] != "STARTING" or value["launch"]["runtime_identity"] is not None:
            d._fail("run_conflict")
        with _pin(root) as directory, directory.child("data", create=True, existing=True) as data:
            with data.child(run_id, create=True) as runtime:
                encoded = d._canonical({"schema_version": 1, "store_id": value["store_id"],
                    "scope_id": value["scope_id"], "run_id": run_id, "launch_nonce": nonce,
                    "directory_identity": runtime.identity})
                _decode_owner(encoded)
                pending = f".owner.{nonce}.pending"
                with runtime.file(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as fd:
                    identity = _identity(os.fstat(fd))
                    offset = 0
                    while offset < len(encoded):
                        written = os.write(fd, encoded[offset:])
                        if not written:
                            d._fail("runtime_conflict")
                        offset += written
                    os.fsync(fd)
                runtime.publish(pending, "owner.json", identity=identity)
                result = _owner(runtime, value, expected_identity=identity)
                if result._encoded != encoded:
                    d._fail("runtime_conflict")
                lease.check(store)
                return result


def _verify_runtime(store, run_id, *, nonce):
    root = _store(store)
    with store._session() as connection, _guard_errors():
        value = _claim(connection, store, run_id, nonce)
        with _pin(root) as directory, directory.child("data") as data, data.child(run_id) as runtime:
            return _owner(runtime, value)


class VerifiedRuntime:
    """Thread-bound, single-creation authority retaining physical runtime pins."""

    def __init__(self, token, store, lease, directories, marker_fd, marker, value):
        if token is not _TOKEN:
            d._fail("runtime_conflict")
        self._store, self._lease = store, lease
        self._directories, self._marker_fd = directories, marker_fd
        self._marker, self._marker_identity = marker, _identity(os.fstat(marker_fd))
        self._binding = {"store_id": value["store_id"], "scope_id": value["scope_id"],
                         "run_id": value["run_id"], "launch_nonce": value["launch"]["nonce"],
                         "controller_id": value["launch"]["controller_id"]}
        self.execution_kind = value["execution_kind"]
        self.request_sha256 = value["executor_identity"].get("request_sha256")
        self._active, self._used, self._pending = True, False, False
        self.child = self.native = None
        self._namespace_mount = None
        self._trusted_stage = None

    def _check(self):
        if not self._active:
            d._fail("runtime_conflict")
        self._lease.check(self._store)
        with _guard_errors():
            for directory in self._directories:
                directory.check()
            directory = self._directories[-1]
            directory.same_file("owner.json", self._marker_fd)
            if directory.read("owner.json", expected_identity=self._marker_identity) != self._marker:
                d._fail("runtime_conflict")
            root = self._directories[0]
            root.same_file(".executor.lock", self._lease.prepared.fd)

    def _consume(self, bootstrap):
        self._check()
        if self._used:
            d._fail("runtime_conflict")
        from .training_executor_protocol import Bootstrap, ProviderBootstrap
        expected = ProviderBootstrap if self.execution_kind == d.PROVIDER_KIND else Bootstrap
        if type(bootstrap) is not expected:
            raise TypeError("Bootstrap required")
        wire = d._decode(expected.decode(bootstrap._encoded)._encoded)
        if expected is ProviderBootstrap and wire["request"]["request_sha256"] != self.request_sha256:
            d._fail("run_conflict")
        if any(wire.get(k) != v for k, v in self._binding.items()):
            d._fail("runtime_conflict")
        self._used = self._pending = True

    def _authorize_creation(self):
        self._check()
        if not self._used or not self._pending:
            d._fail("runtime_conflict")
        self._pending = False


@contextmanager
def _hold_runtime(store, run_id, *, nonce, lease):
    if type(lease) is not _ExecutorLease:
        d._fail("runtime_conflict")
    lease.check(store)
    root = _store(store)
    with ExitStack() as pins, _guard_errors():
        with store._session() as connection:
            value = _claim(connection, store, run_id, nonce)
            if value["state"] != "STARTING" or value["launch"]["runtime_identity"] is None:
                d._fail("run_conflict")
            directory = pins.enter_context(_pin(root))
            data = pins.enter_context(directory.child("data"))
            runtime = pins.enter_context(data.child(run_id))
            fd = pins.enter_context(runtime.file("owner.json", os.O_RDONLY))
            marker = _owner(runtime, value, expected_identity=_identity(os.fstat(fd)))
            capability = VerifiedRuntime(_TOKEN, store, lease, (directory, data, runtime),
                                         fd, marker._encoded, value)
            capability._check()
        try:
            yield capability
        finally:
            capability._active = False

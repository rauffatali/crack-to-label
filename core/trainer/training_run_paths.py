"""Subordinate run-registry bindings; application/project ownership remains authoritative."""

from contextlib import contextmanager
import os
import stat
import threading
import time

from core.storage import ProjectStorage, StorageError, ownership, paths
from core.trainer.paths import TrainerPathError, resolve_training_root
from core.trainer import training_run as domain


_MARKER_FIELDS = ("schema_version", "database_schema_version", "store_id", "application_id",
                  "scope_id", "platform", "root_path", "directory_identity")
_NAMES = frozenset((".storage.lock", "store.json", "runs.sqlite3", "runs.sqlite3-wal", "runs.sqlite3-shm",
                    ".executor.lock", ".submission.lock", "data", "work"))
_MUTEXES = {}
_MUTEX_GUARD = threading.Lock()


def _root(project):
    if type(project) is not ProjectStorage:
        domain._fail()
    try:
        trainer = resolve_training_root(project=project)
    except TrainerPathError:
        domain._fail("unsafe_path")
    return trainer / "runs" / "v1"


def _regular(path, *, required=True, limit=None):
    info = paths.inspect_path(path)
    if info is None:
        if required:
            domain._fail("run_store_unavailable")
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        domain._fail("unsafe_path")
    if limit is not None and info.st_size > limit:
        domain._fail("store_binding_mismatch")
    return info


def _file_state(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def _read_file(path, limit):
    info = _regular(path, limit=limit)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                     | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if _file_state(os.fstat(stream.fileno())) != _file_state(info):
                domain._fail("unsafe_path")
            encoded = stream.read(limit + 1)
            if _file_state(os.fstat(stream.fileno())) != _file_state(info):
                domain._fail("unsafe_path")
        after = _regular(path, limit=limit)
        if _file_state(after) != _file_state(info):
            domain._fail("unsafe_path")
        return encoded
    except OSError:
        domain._fail("run_store_unavailable")


def _decode_marker(encoded):
    try:
        value = domain._decode(encoded, limit=16384, depth=4)
        if type(value) is not dict:
            domain._fail()
        for name in ("schema_version", "database_schema_version"):
            domain._integer(value.get(name), 0, 2 ** 63 - 1)
            if value[name] != 1:
                domain._fail("unsupported_run_store_schema")
        domain._fields(value, _MARKER_FIELDS)
        domain._uuid(value["store_id"])
        domain._uuid(value["application_id"])
        domain._sha(value["scope_id"])
        domain._identity(value["directory_identity"])
        if value["platform"] not in ("windows", "linux") or type(value["root_path"]) is not str:
            domain._fail()
        if (paths.canonical_path_text(value["root_path"], value["platform"]) != value["root_path"]
                or value["directory_identity"]["platform"] != value["platform"]
                or domain._canonical(value) != encoded):
            domain._fail()
        return value
    except domain.TrainingRunError as exc:
        if exc.code == "unsupported_run_store_schema":
            raise
        domain._fail("store_binding_mismatch")
    except StorageError:
        domain._fail("store_binding_mismatch")


def _verify(project, root, expected=None, *, coordinated=False):
    if _root(project) != root:
        domain._fail("store_binding_mismatch")
    if paths.inspect_path(root) is None:
        domain._fail("run_store_not_found")
    physical = paths.directory_identity(root)
    if coordinated:
        try:
            names = {entry.name for entry in root.iterdir()}
        except OSError:
            domain._fail("run_store_unavailable")
        if names - _NAMES:
            domain._fail("store_binding_mismatch")
        for name in names:
            if name in ("data", "work"):
                info = paths.inspect_path(root / name)
                if info is None or not stat.S_ISDIR(info.st_mode):
                    domain._fail("unsafe_path")
            else:
                info = _regular(root / name)
                if name in {".executor.lock", ".submission.lock"} and info.st_size != 1:
                    domain._fail("run_store_unavailable")
    lock = _regular(root / ".storage.lock")
    if lock.st_size != 1:
        domain._fail("run_store_unavailable")
    _regular(root / "runs.sqlite3")
    encoded = _read_file(root / "store.json", 16384)
    marker = _decode_marker(encoded)
    if marker["scope_id"] != project.scope_id:
        domain._fail("run_scope_mismatch")
    project_marker = project.to_dict()
    if (marker["application_id"] != project_marker["application_id"]
            or marker["platform"] != project_marker["platform"]
            or marker["root_path"] != paths.canonical_path_text(str(root), marker["platform"])
            or marker["directory_identity"] != physical
            or (expected is not None and encoded != expected)):
        domain._fail("store_binding_mismatch")
    return encoded


@contextmanager
def _mutex(root):
    with _MUTEX_GUARD:
        lock = _MUTEXES.setdefault(os.path.normcase(str(root)), threading.RLock())
    if not lock.acquire(timeout=5.0):
        domain._fail("run_store_busy")
    try:
        yield
    finally:
        lock.release()


@contextmanager
def _lock(root, *, create=False):
    try:
        with ownership.initialization_lock(root, create=create, passive=not create):
            yield
    except StorageError as exc:
        mapping = {"storage_busy": "run_store_busy", "storage_unavailable": "run_store_unavailable",
                   "application_binding_mismatch": "store_binding_mismatch", "unsafe_path": "unsafe_path"}
        domain._fail(mapping.get(exc.code, "run_store_unavailable"))


def _publish(root, encoded):
    _decode_marker(encoded)
    pending, target = root / ".store.json.pending", root / "store.json"
    if paths.inspect_path(pending) is not None or paths.inspect_path(target) is not None:
        domain._fail("run_store_unavailable")
    physical = paths.directory_identity(root)
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if paths.directory_identity(root) != physical or paths.inspect_path(target) is not None:
            domain._fail("unsafe_path")
        os.replace(pending, target)
        ownership.sync_directory(root)
    except OSError:
        domain._fail("run_store_unavailable")


@contextmanager
def _initialization(project):
    root = _root(project)
    with _mutex(root):
        paths.ensure_directory(root)
        try:
            eligible = next(root.iterdir(), None) is None
        except OSError:
            domain._fail("run_store_unavailable")
        physical = paths.directory_identity(root)
        deadline = time.monotonic() + 5.0
        while True:
            if not eligible and _regular(root / ".storage.lock").st_size == 0:
                if time.monotonic() >= deadline:
                    domain._fail("run_store_unavailable")
                time.sleep(0.01)
                continue
            with _lock(root, create=eligible):
                if paths.directory_identity(root) != physical or _root(project) != root:
                    domain._fail("unsafe_path")
                if paths.inspect_path(root / "store.json") is not None:
                    yield root, _verify(project, root, coordinated=True)
                    return
                current = {entry.name for entry in root.iterdir()}
                if current - (_NAMES | {".store.json.pending"}):
                    domain._fail("store_binding_mismatch")
                if current != {".storage.lock"}:
                    domain._fail("run_store_unavailable")
                if eligible:
                    yield root, None
                    return
            if time.monotonic() >= deadline:
                domain._fail("run_store_unavailable")
            time.sleep(0.01)


def _clean_wal(root):
    info = _regular(root / "runs.sqlite3-wal", required=False)
    if info is not None and info.st_size:
        domain._fail("run_store_unavailable")


@contextmanager
def _verification_snapshot(root):
    """Capture read-only source bytes; verification has no filesystem destination."""
    originals = {}
    encoded = {}
    for name in ("runs.sqlite3", "runs.sqlite3-wal"):
        source = root / name
        before = _regular(source)
        encoded[name] = _read_file(source, before.st_size)
        if _file_state(_regular(source)) != _file_state(before):
            domain._fail("unsafe_path")
        originals[name] = before
    yield encoded["runs.sqlite3"], encoded["runs.sqlite3-wal"]
    for name, before in originals.items():
        if _file_state(_regular(root / name)) != _file_state(before):
            domain._fail("unsafe_path")

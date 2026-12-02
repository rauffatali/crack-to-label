"""Project-bound immutable dataset publications; a commit marker controls visibility.

An exclusively created ID directory is an uncommitted reservation until owner.json
is atomically published. Collisions and crash leftovers are never reused or repaired.
Readers verify every asset through retained directory handles. No run authority is
created here, and no cleanup operation accepts an arbitrary filesystem root.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
import re
import uuid
from functools import wraps

from core.storage import ProjectStorage
from core.storage import paths, ownership, StorageError
from core.trainer import training_runtime as native
from core.trainer.training_run import TrainingRunError


_TOKEN = object()
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_LEAF = re.compile(r"[a-z0-9][a-z0-9_.-]{0,100}\Z")
# Entire reservations are charged before payload writes, including failed and
# committed reservations. This is application accounting, not a filesystem quota.
MAX_BYTES = 16 * 1024 * 1024
RESEARCH_BYTES = 48 * 1024 * 1024
RESEARCH_IMAGES = 96
RESEARCH_FILES = 2 * RESEARCH_IMAGES + 3
MAX_RESERVATIONS = 4
MAX_TOTAL_BYTES = MAX_RESERVATIONS * MAX_BYTES + 1
RESEARCH_TOTAL_BYTES = MAX_RESERVATIONS * RESEARCH_BYTES + 1
MAX_FILES = 128
MAX_METADATA_BYTES = 64 * 1024


class PublicationError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _fail(code="unsafe_publication"):
    raise PublicationError(code) from None


def _errors(method):
    @wraps(method)
    def guarded(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except PublicationError:
            raise
        except (OSError, StorageError, TrainingRunError, KeyError, TypeError,
                AttributeError, UnicodeError, json.JSONDecodeError):
            _fail()
    return guarded


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class DatasetDestination:
    _seal: object
    _project: object
    _marker: bytes
    _root: object
    _identity: object

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use ProjectStorage.provider_dataset_destination().")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Destination capabilities cannot be subclassed.")


@_errors
def _destination(project):
    if type(project) is not ProjectStorage:
        _fail("invalid_destination")
    root = project.trainer_root
    identity = paths.directory_identity(root)
    value = object.__new__(DatasetDestination)
    for name, item in (("_seal", _TOKEN), ("_project", project),
                       ("_marker", project.to_json().encode("utf-8")),
                       ("_root", root), ("_identity", identity)):
        object.__setattr__(value, name, item)
    return value


@_errors
def validate_destination(destination):
    if (type(destination) is not DatasetDestination or
            getattr(destination, "_seal", None) is not _TOKEN):
        _fail("invalid_destination")
    project = destination._project
    if (type(project) is not ProjectStorage or project.trainer_root != destination._root
            or project.to_json().encode("utf-8") != destination._marker
            or paths.directory_identity(destination._root) != destination._identity):
        _fail("invalid_destination")
    return project


def _id(value):
    if type(value) is not str or not _SHA.fullmatch(value):
        _fail("invalid_publication_id")


@contextmanager
def _namespace(destination, *, create=False):
    validate_destination(destination)
    with ExitStack() as stack:
        directory = stack.enter_context(native._pin(destination._root))
        if directory.identity != destination._identity:
            _fail("invalid_destination")
        for name in ("provider_datasets", "v1", "ultralytics"):
            directory = stack.enter_context(directory.child(name, create=create, existing=create))
        validate_destination(destination)
        yield directory
        validate_destination(destination)


def _state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink


def read_file(directory, name, *, limit=MAX_BYTES):
    """Consume only bytes checked on the same retained handle, never a stale path."""
    with directory.file(name, os.O_RDONLY) as fd:
        before = os.fstat(fd)
        if before.st_size > limit:
            _fail("publication_too_large")
        value = bytearray()
        while len(value) <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - len(value)))
            if not chunk:
                break
            value.extend(chunk)
        if len(value) > limit or _state(before) != _state(os.fstat(fd)):
            _fail("publication_changed")
        return bytes(value)


def _write(directory, name, encoded, owned):
    if type(encoded) is not bytes or len(encoded) > RESEARCH_BYTES:
        _fail("publication_too_large")
    with directory.file(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as fd:
        owned[name] = _state(os.fstat(fd))[:2]
        offset = 0
        while offset < len(encoded):
            count = os.write(fd, encoded[offset:])
            if not count:
                _fail("publication_write_failed")
            offset += count
        os.fsync(fd)
        identity = native._identity(os.fstat(fd))
    return identity


def _entries(directory):
    directory.check()
    return set(os.listdir(directory.fd if directory.fd is not None else directory.path))


def _record(directory, publication_id, scope_id):
    encoded = read_file(directory, "reservation.json", limit=MAX_METADATA_BYTES)
    value = json.loads(encoded)
    if (canonical(value) != encoded or set(value) != {
            "schema_version", "scope_id", "publication_id", "charge", "files"}
            or value["schema_version"] != 1 or value["scope_id"] != scope_id
            or value["publication_id"] != publication_id
            or type(value["charge"]) is not int or value["charge"] not in (MAX_BYTES, RESEARCH_BYTES)
            or type(value["files"]) is not list
            or len(value["files"]) > (RESEARCH_FILES if value["charge"] == RESEARCH_BYTES else MAX_FILES) + 3
            or len(set(value["files"])) != len(value["files"])):
        _fail("budget_unknown")
    for name in value["files"]:
        if type(name) is not str or not _LEAF.fullmatch(name):
            # A pending marker is a single strictly formed UUID leaf.
            if (type(name) is not str or not re.fullmatch(
                    r"\.owner\.[0-9a-f]{32}\.pending", name)):
                _fail("budget_unknown")
    actual = _entries(directory)
    if not actual <= {"reservation.json", *value["files"]}:
        _fail("budget_unknown")
    size = 0
    for name in actual:
        with directory.file(name, os.O_RDONLY) as fd:
            size += os.fstat(fd).st_size
    if size > value["charge"]:
        _fail("budget_unknown")
    return size, value["charge"]


def _account(parent, scope_id):
    entries = _entries(parent)
    if ".storage.lock" not in entries:
        _fail("budget_unknown")
    with parent.file(".storage.lock", os.O_RDONLY) as fd:
        if os.fstat(fd).st_size != 1:
            _fail("budget_unknown")
    ids = sorted(entries - {".storage.lock"})
    if len(ids) > MAX_RESERVATIONS:
        _fail("budget_unknown")
    used, charged, committed = 1, 1, 0
    expanded = False
    for publication_id in ids:
        _id(publication_id)
        with parent.child(publication_id) as directory:
            size, charge = _record(directory, publication_id, scope_id)
            used += size
            charged += charge
            expanded |= charge == RESEARCH_BYTES
            committed += "owner.json" in _entries(directory)
    return {"reservations": len(ids), "committed_markers": committed,
            "uncommitted": len(ids) - committed, "observed_bytes": used,
            "charged_bytes": charged, "reservation_limit": MAX_RESERVATIONS,
            "byte_limit": RESEARCH_TOTAL_BYTES if expanded else MAX_TOTAL_BYTES}


@_errors
def diagnose(destination):
    """Noncreating local accounting; never repairs or exposes host paths."""
    project = validate_destination(destination)
    try:
        with _namespace(destination) as parent:
            with ownership.initialization_lock(parent.path, passive=True):
                return _account(parent, project.scope_id)
    except FileNotFoundError:
        return {"reservations": 0, "committed_markers": 0, "uncommitted": 0,
                "observed_bytes": 0, "charged_bytes": 0,
                "reservation_limit": MAX_RESERVATIONS, "byte_limit": MAX_TOTAL_BYTES}


@dataclass(frozen=True, slots=True)
class PublishedDataset:
    publication_id: str
    manifest: bytes
    assets: tuple


@_errors
def publish(destination, publication_id, *, provenance, assets, research=False):
    """Publish bounded immutable bytes. Repeated IDs always conflict."""
    project = validate_destination(destination)
    _id(publication_id)
    charge, file_limit = (RESEARCH_BYTES, RESEARCH_FILES) if research else (MAX_BYTES, MAX_FILES)
    if type(assets) is not tuple or not 1 <= len(assets) <= file_limit:
        _fail("invalid_assets")
    names = []
    total = 0
    for pair in assets:
        if type(pair) is not tuple or len(pair) != 2:
            _fail("invalid_assets")
        name, encoded = pair
        if (type(name) is not str or not _LEAF.fullmatch(name) or
                name in {"owner.json", "manifest.json", "reservation.json"}
                or name.startswith(".") or type(encoded) is not bytes):
            _fail("invalid_assets")
        names.append(name)
        total += len(encoded)
    if len(set(names)) != len(names) or total > charge:
        _fail("invalid_assets")
    metadata = canonical({"schema_version": 1, "provider": "ultralytics",
        "scope_id": project.scope_id, "publication_id": publication_id,
        "provenance": provenance, "files": [
            {"name": name, "size": len(data), "sha256": digest(data)}
            for name, data in sorted(assets)]})
    pending = ".owner." + uuid.uuid4().hex + ".pending"
    marker = canonical({"schema_version": 1, "scope_id": project.scope_id,
        "publication_id": publication_id, "manifest_sha256": digest(metadata)})
    reservation = canonical({"schema_version": 1, "scope_id": project.scope_id,
        "publication_id": publication_id, "charge": charge,
        "files": sorted([*names, "manifest.json", "owner.json", pending])})
    if (len(metadata) > MAX_METADATA_BYTES or len(reservation) > MAX_METADATA_BYTES
            or total + len(metadata) + len(marker) + len(reservation) > charge):
        _fail("publication_too_large")
    with _namespace(destination, create=True) as parent:
        # The shared native lock serializes admission and durable charging across
        # processes. A crash before its record is complete blocks later admission.
        try:
            with ExitStack() as pins:
                with ownership.initialization_lock(parent.path, create=True):
                    budget = _account(parent, project.scope_id)
                    if publication_id in _entries(parent):
                        _fail("publication_conflict")
                    if (budget["reservations"] >= MAX_RESERVATIONS
                            or budget["charged_bytes"] + charge >
                            (RESEARCH_TOTAL_BYTES if research else budget["byte_limit"])):
                        _fail("publication_capacity")
                    stage = pins.enter_context(parent.child(publication_id, create=True))
                    owned = {}
                    _write(stage, "reservation.json", reservation, owned)
                    if parent.fd is not None:
                        os.fsync(parent.fd)
                # Copying does not hold the admission lock.
                # Every write was included in this reservation's upfront charge.
                try:
                    for name, encoded in sorted(assets):
                        _write(stage, name, encoded, owned)
                    _write(stage, "manifest.json", metadata, owned)
                    for name, encoded in assets:
                        if read_file(stage, name, limit=len(encoded)) != encoded:
                            _fail("publication_changed")
                    if read_file(stage, "manifest.json", limit=MAX_METADATA_BYTES) != metadata:
                        _fail("publication_changed")
                    identity = _write(stage, pending, marker, owned)
                    validate_destination(destination)
                    if _entries(stage) != set(owned):
                        _fail("publication_changed")
                    # Accounting enumerates pending names under this same lock;
                    # their rename must not race its pinned file opens.
                    with ownership.initialization_lock(parent.path):
                        try:
                            stage.publish(pending, "owner.json", identity=identity)
                        except OSError:
                            # A lost completion response is success only if an exact
                            # nonmutating readback proves our already committed bytes.
                            if read_file(stage, "owner.json", limit=8192) != marker:
                                raise
                finally:
                    # No name-based deletion, retry, repair or quota release.
                    pass
        except TrainingRunError as error:
            if error.code == "runtime_conflict":
                _fail("publication_conflict")
            raise
    return read_publication(destination, publication_id, expected_assets=assets)


@_errors
def read_publication(destination, publication_id, *, expected_assets=None):
    """Incomplete reservations are absent; committed corruption is an error."""
    project = validate_destination(destination)
    _id(publication_id)
    try:
        with _namespace(destination) as parent, parent.child(publication_id) as directory:
            if paths.inspect_path(directory.path / "owner.json") is None:
                return None
            marker_bytes = read_file(directory, "owner.json", limit=8192)
            marker = json.loads(marker_bytes)
            _, charge = _record(directory, publication_id, project.scope_id)
            metadata = read_file(directory, "manifest.json", limit=MAX_METADATA_BYTES)
            if marker != {"schema_version": 1, "scope_id": project.scope_id,
                          "publication_id": publication_id, "manifest_sha256": digest(metadata)}:
                _fail("publication_corrupt")
            manifest = json.loads(metadata)
            if (canonical(manifest) != metadata or manifest["scope_id"] != project.scope_id
                    or manifest["publication_id"] != publication_id):
                _fail("publication_corrupt")
            assets = []
            total = 0
            expected = dict(expected_assets) if expected_assets is not None else None
            if not 1 <= len(manifest["files"]) <= (RESEARCH_FILES if charge == RESEARCH_BYTES else MAX_FILES):
                _fail("publication_corrupt")
            for item in manifest["files"]:
                name = item["name"]
                if type(name) is not str or not _LEAF.fullmatch(name):
                    _fail("publication_corrupt")
                data = read_file(directory, name, limit=charge)
                total += len(data)
                if total > charge or len(data) != item["size"] or digest(data) != item["sha256"]:
                    _fail("publication_corrupt")
                if expected is not None:
                    original = expected.get(name)
                    if original != data:
                        _fail("publication_changed")
                    data = original
                assets.append((name, data))
            if (_entries(directory) != {"owner.json", "manifest.json", "reservation.json", *(n for n, _ in assets)}
                    or len({n for n, _ in assets}) != len(assets)
                    or expected is not None and len(expected) != len(assets)):
                _fail("publication_corrupt")
            return PublishedDataset(publication_id, metadata, tuple(assets))
    except FileNotFoundError:
        return None

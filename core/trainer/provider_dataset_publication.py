"""Project-bound immutable dataset publications; a commit marker controls visibility.

An exclusively created ID directory is an uncommitted reservation until owner.json
is atomically published. An explicit resume can reuse verified bytes from a matching
resumable reservation.
Readers verify every asset through retained directory handles. No run authority is
created here, and no cleanup operation accepts an arbitrary filesystem root.
"""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import json
import os
import re
import uuid
from functools import wraps
from typing import Callable

from core.storage import ProjectStorage
from core.storage import paths, ownership, StorageError
from core.trainer import training_runtime as native
from core.trainer.training_run import TrainingRunError, _uuid
from core.trainer.training_capacity import EXTENDED_RESEARCH_IMAGES


_TOKEN = object()
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_LEAF = re.compile(r"[a-z0-9][a-z0-9_.-]{0,100}\Z")
# Entire reservations are charged before payload writes, including failed and
# committed reservations. This is application accounting, not a filesystem quota.
MAX_BYTES = 16 * 1024 * 1024
RESEARCH_BYTES = 48 * 1024 * 1024
RESEARCH_IMAGES = 96
RESEARCH_FILES = 2 * EXTENDED_RESEARCH_IMAGES + 3
MAX_RESERVATIONS = 4
MAX_RECLAIMED = 128
MAX_TOTAL_BYTES = MAX_RESERVATIONS * MAX_BYTES + 1
RESEARCH_TOTAL_BYTES = MAX_RESERVATIONS * RESEARCH_BYTES + 1
MAX_FILES = 128
MAX_METADATA_BYTES = 64 * 1024
_STAGE_LOCK = ".storage.lock"
_ASSET_PENDING = ".asset.pending"
RECLAMATION = ".reclaim.json"
RECLAIMED = ".reclaimed.json"
RECLAMATION_PENDING = ".reclaim.pending"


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


def reclamation_marker(directory, publication_id, scope_id):
    metadata = read_file(directory, "manifest.json", limit=MAX_METADATA_BYTES)
    owner = read_file(directory, "owner.json", limit=8192)
    sha = digest(metadata)
    if owner != canonical({"schema_version": 1, "scope_id": scope_id, "publication_id": publication_id,
                           "manifest_sha256": sha}):
        _fail("publication_corrupt")
    return canonical({"schema_version": 1, "scope_id": scope_id, "publication_id": publication_id,
                      "manifest_sha256": sha, "directory": directory.identity})


def _record(directory, publication_id, scope_id):
    encoded = read_file(directory, "reservation.json", limit=MAX_METADATA_BYTES)
    value = json.loads(encoded)
    fields = {"schema_version", "scope_id", "publication_id", "charge", "files"}
    resumable = value.get("schema_version") == 2
    if resumable:
        fields.add("manifest_sha256")
    if (canonical(value) != encoded or set(value) != fields
            or type(value["schema_version"]) is not int or value["schema_version"] not in (1, 2)
            or value["scope_id"] != scope_id
            or value["publication_id"] != publication_id
            or type(value["charge"]) is not int or value["charge"] not in (MAX_BYTES, RESEARCH_BYTES)
            or type(value["files"]) is not list
            or len(value["files"]) > (RESEARCH_FILES if value["charge"] == RESEARCH_BYTES else MAX_FILES) + 3 + 2 * resumable
            or len(set(value["files"])) != len(value["files"])):
        _fail("budget_unknown")
    if resumable and (type(value["manifest_sha256"]) is not str
                      or not _SHA.fullmatch(value["manifest_sha256"])
                      or not {_STAGE_LOCK, _ASSET_PENDING} <= set(value["files"])):
        _fail("budget_unknown")
    for name in value["files"]:
        if resumable and name in (_STAGE_LOCK, _ASSET_PENDING):
            continue
        if type(name) is not str or not _LEAF.fullmatch(name):
            # A pending marker is a single strictly formed UUID leaf.
            if (type(name) is not str or not re.fullmatch(
                    r"\.owner\.[0-9a-f]{32}\.pending", name)):
                _fail("budget_unknown")
    actual = _entries(directory)
    reclamation = actual & {RECLAMATION, RECLAIMED, RECLAMATION_PENDING}
    if not actual <= {"reservation.json", *value["files"], *reclamation}:
        _fail("budget_unknown")
    if reclamation:
        marker = reclamation_marker(directory, publication_id, scope_id)
        if RECLAIMED in reclamation and RECLAMATION not in reclamation or any(
                read_file(directory, name, limit=8192) != marker for name in reclamation):
            _fail("budget_unknown")
        if RECLAIMED in reclamation:
            kept = {"reservation.json", "manifest.json", "owner.json", RECLAMATION, RECLAIMED}
            if resumable:
                kept.add(_STAGE_LOCK)
            if actual != kept:
                _fail("budget_unknown")
        value["reclamation"] = "reclaimed" if RECLAIMED in reclamation else "interrupted"
    size = 0
    for name in actual:
        with directory.file(name, os.O_RDONLY) as fd:
            size += os.fstat(fd).st_size
    if size > value["charge"]:
        _fail("budget_unknown")
    return size, value


def _account(parent, scope_id):
    entries = _entries(parent)
    if ".storage.lock" not in entries:
        _fail("budget_unknown")
    with parent.file(".storage.lock", os.O_RDONLY) as fd:
        if os.fstat(fd).st_size != 1:
            _fail("budget_unknown")
    ids = sorted(entries - {".storage.lock"})
    if len(ids) > MAX_RESERVATIONS + MAX_RECLAIMED:
        _fail("budget_unknown")
    used, charged, committed, reclaimed = 1, 1, 0, 0
    expanded = False
    for publication_id in ids:
        _id(publication_id)
        with parent.child(publication_id) as directory:
            size, reservation = _record(directory, publication_id, scope_id)
            charge = reservation["charge"]
            used += size
            if reservation.get("reclamation") == "reclaimed":
                reclaimed += 1
                continue
            charged += charge
            expanded |= charge == RESEARCH_BYTES
            committed += "owner.json" in _entries(directory) and "reclamation" not in reservation
    reservations = len(ids) - reclaimed
    if reservations > MAX_RESERVATIONS or reclaimed > MAX_RECLAIMED:
        _fail("budget_unknown")
    return {"reservations": reservations, "committed_markers": committed,
            "uncommitted": reservations - committed, "reclaimed": reclaimed, "observed_bytes": used,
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


@dataclass(frozen=True, slots=True)
class AssetSource:
    byte_count: int
    sha256: str
    read: Callable[[], bytes]


def asset_fact(asset):
    if type(asset) is bytes:
        return len(asset), digest(asset)
    if (type(asset) is not AssetSource or type(asset.byte_count) is not int
            or not 0 <= asset.byte_count <= RESEARCH_BYTES or type(asset.sha256) is not str
            or not _SHA.fullmatch(asset.sha256) or not callable(asset.read)):
        _fail("invalid_assets")
    return asset.byte_count, asset.sha256


def _manifest(scope_id, publication_id, provenance, facts):
    return canonical({"schema_version": 1, "provider": "ultralytics",
        "scope_id": scope_id, "publication_id": publication_id,
        "provenance": provenance, "files": [
            {"name": name, "size": size, "sha256": sha}
            for name, (size, sha) in sorted(facts.items())]})


def _matches_reclaimed(destination, scope_id, original_id, provenance, assets):
    try:
        with _namespace(destination) as parent, parent.child(original_id) as stage:
            with ownership.initialization_lock(parent.path, passive=True):
                if RECLAIMED not in _entries(stage):
                    return False
                _, reservation = _record(stage, original_id, scope_id)
                expected = _manifest(scope_id, original_id, provenance,
                                     {name: asset_fact(asset) for name, asset in assets})
                actual = read_file(stage, "manifest.json", limit=MAX_METADATA_BYTES)
                expected_sha = digest(expected)
                if (reservation.get("reclamation") != "reclaimed" or actual != expected
                        or reservation.get("manifest_sha256", expected_sha) != expected_sha):
                    _fail("publication_changed")
                return True
    except FileNotFoundError:
        return False


@_errors
def publication_for_submission(destination, original_id, *, submission_id, recorded_id, provenance, assets):
    """Choose a fresh physical ID only with a matching, completed reclamation."""
    project = validate_destination(destination)
    _id(original_id)
    _uuid(submission_id)
    if recorded_id == original_id:
        return original_id
    successor = digest(canonical(["trainer-training-publication-successor-v1", original_id, submission_id]))
    if recorded_id is not None and recorded_id != successor:
        _fail("publication_changed")
    if _matches_reclaimed(destination, project.scope_id, original_id, provenance, assets):
        return successor
    if recorded_id is not None:
        _fail("publication_changed")
    return original_id


def _publish_staged_asset(stage, name, asset, fact, owned, pending):
    if pending:
        data = read_file(stage, _ASSET_PENDING, limit=fact[0])
        if (len(data), digest(data)) != fact:
            _fail("publication_changed")
        with stage.file(_ASSET_PENDING, os.O_RDONLY) as fd:
            identity = native._identity(os.fstat(fd))
    else:
        data = asset.read() if type(asset) is AssetSource else asset
        if type(data) is not bytes or (len(data), digest(data)) != fact:
            _fail("publication_changed")
        identity = _write(stage, _ASSET_PENDING, data, owned)
    if stage.fd is not None:
        stage.publish(_ASSET_PENDING, name, identity=identity)
    else:
        from .training_process_windows import _open_relative_file, _rename_open_file

        fd = _open_relative_file(stage.windows_handle, _ASSET_PENDING, os.O_RDONLY, delete=True)
        _rename_open_file(fd, name, (int(identity["device"]), int(identity["inode"])))
        stage.check()


@_errors
def publish(destination, publication_id, *, provenance, assets, research=False, include_assets=True,
            resumable=False, resume=False, progress=None):
    """Seal bounded immutable bytes, with explicit verified reuse of incomplete reservations."""
    project = validate_destination(destination)
    _id(publication_id)
    charge, file_limit = (RESEARCH_BYTES, RESEARCH_FILES) if research else (MAX_BYTES, MAX_FILES)
    if type(assets) is not tuple or not 1 <= len(assets) <= file_limit:
        _fail("invalid_assets")
    facts = {}
    total = 0
    for pair in assets:
        if type(pair) is not tuple or len(pair) != 2:
            _fail("invalid_assets")
        name, asset = pair
        if (type(name) is not str or not _LEAF.fullmatch(name) or
                name in {"owner.json", "manifest.json", "reservation.json"}
                or name.startswith(".") or name in facts):
            _fail("invalid_assets")
        facts[name] = asset_fact(asset)
        total += facts[name][0]
    if total > charge:
        _fail("invalid_assets")
    metadata = _manifest(project.scope_id, publication_id, provenance, facts)
    if resume and not resumable:
        _fail("invalid_assets")
    pending_id = uuid.UUID(hex=publication_id[:32], version=4) if resumable else uuid.uuid4()
    pending = f".owner.{pending_id.hex}.pending"
    manifest_sha256 = digest(metadata)
    marker = canonical({"schema_version": 1, "scope_id": project.scope_id,
        "publication_id": publication_id, "manifest_sha256": manifest_sha256})
    reservation_value = {"schema_version": 2 if resumable else 1, "scope_id": project.scope_id,
        "publication_id": publication_id, "charge": charge,
        "files": [*facts, "manifest.json", "owner.json", pending]}
    if resumable:
        reservation_value["files"].extend((_STAGE_LOCK, _ASSET_PENDING))
        reservation_value["manifest_sha256"] = manifest_sha256
    reservation_value["files"].sort()
    reservation = canonical(reservation_value)
    if (len(metadata) > MAX_METADATA_BYTES or len(reservation) > MAX_METADATA_BYTES
            or total + len(metadata) + len(marker) + len(reservation) + resumable > charge):
        _fail("publication_too_large")
    with _namespace(destination, create=True) as parent:
        # The shared native lock serializes admission and durable charging across
        # processes. A crash before its record is complete blocks later admission.
        try:
            with ExitStack() as pins:
                with ownership.initialization_lock(parent.path, create=True):
                    budget = _account(parent, project.scope_id)
                    owned = {}
                    if publication_id in _entries(parent):
                        if not resume:
                            _fail("publication_conflict")
                        stage = pins.enter_context(parent.child(publication_id))
                        if "owner.json" in _entries(stage):
                            _fail("publication_conflict")
                        if read_file(stage, "reservation.json", limit=MAX_METADATA_BYTES) != reservation:
                            _fail("publication_changed")
                    else:
                        if (budget["reservations"] >= MAX_RESERVATIONS
                                or budget["charged_bytes"] + charge >
                                (RESEARCH_TOTAL_BYTES if research else budget["byte_limit"])):
                            _fail("publication_capacity")
                        stage = pins.enter_context(parent.child(publication_id, create=True))
                        _write(stage, "reservation.json", reservation, owned)
                        if parent.fd is not None:
                            os.fsync(parent.fd)
                lock = ownership.initialization_lock(stage.path, create=True) if resumable else nullcontext()
                with lock:
                    present = _entries(stage)
                    pending_asset = _ASSET_PENDING in present
                    if "owner.json" in present:
                        _fail("publication_conflict")
                    if resumable:
                        if read_file(stage, "reservation.json", limit=MAX_METADATA_BYTES) != reservation:
                            _fail("publication_changed")
                        if "manifest.json" in present:
                            if read_file(stage, "manifest.json", limit=MAX_METADATA_BYTES) != metadata:
                                _fail("publication_changed")
                        else:
                            _publish_staged_asset(stage, "manifest.json", metadata,
                                                  (len(metadata), manifest_sha256), owned, pending_asset)
                            pending_asset = False
                    for completed, (name, asset) in enumerate(sorted(assets), 1):
                        if name in present:
                            data = read_file(stage, name, limit=facts[name][0])
                            if (len(data), digest(data)) != facts[name]:
                                _fail("publication_changed")
                        elif resumable:
                            _publish_staged_asset(stage, name, asset, facts[name], owned, pending_asset)
                            pending_asset = False
                        else:
                            encoded = asset.read() if type(asset) is AssetSource else asset
                            if type(asset) is AssetSource and (
                                    type(encoded) is not bytes or (len(encoded), digest(encoded)) != facts[name]):
                                _fail("publication_changed")
                            _write(stage, name, encoded, owned)
                        if progress is not None:
                            progress(completed, len(facts))
                    if not resumable:
                        _write(stage, "manifest.json", metadata, owned)
                    for name, (size, sha) in facts.items():
                        data = read_file(stage, name, limit=size)
                        if len(data) != size or digest(data) != sha:
                            _fail("publication_changed")
                    if read_file(stage, "manifest.json", limit=MAX_METADATA_BYTES) != metadata:
                        _fail("publication_changed")
                    if pending in present:
                        if read_file(stage, pending, limit=len(marker)) != marker:
                            _fail("publication_changed")
                        with stage.file(pending, os.O_RDONLY) as fd:
                            identity = native._identity(os.fstat(fd))
                    else:
                        identity = _write(stage, pending, marker, owned)
                    validate_destination(destination)
                    expected = {"reservation.json", "manifest.json", pending, *facts}
                    if resumable:
                        expected.add(_STAGE_LOCK)
                    if _entries(stage) != expected:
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
        except TrainingRunError as error:
            if error.code == "runtime_conflict":
                _fail("publication_conflict")
            raise
    return read_publication(destination, publication_id, expected_assets=assets, include_assets=include_assets)


@_errors
def read_publication(destination, publication_id, *, expected_assets=None, include_assets=True):
    """Incomplete reservations are absent; committed corruption is an error."""
    project = validate_destination(destination)
    _id(publication_id)
    try:
        with _namespace(destination) as parent, parent.child(publication_id) as directory:
            if paths.inspect_path(directory.path / "owner.json") is None:
                return None
            marker_bytes = read_file(directory, "owner.json", limit=8192)
            marker = json.loads(marker_bytes)
            _, reservation = _record(directory, publication_id, project.scope_id)
            if "reclamation" in reservation:
                return None
            charge = reservation["charge"]
            metadata = read_file(directory, "manifest.json", limit=MAX_METADATA_BYTES)
            if marker != {"schema_version": 1, "scope_id": project.scope_id,
                          "publication_id": publication_id, "manifest_sha256": digest(metadata)}:
                _fail("publication_corrupt")
            resumable = reservation["schema_version"] == 2
            if resumable and reservation["manifest_sha256"] != marker["manifest_sha256"]:
                _fail("publication_corrupt")
            manifest = json.loads(metadata)
            if (canonical(manifest) != metadata or manifest["scope_id"] != project.scope_id
                    or manifest["publication_id"] != publication_id):
                _fail("publication_corrupt")
            assets, names = [], set()
            total = 0
            expected = dict(expected_assets) if expected_assets is not None else None
            if not 1 <= len(manifest["files"]) <= (RESEARCH_FILES if charge == RESEARCH_BYTES else MAX_FILES):
                _fail("publication_corrupt")
            for item in manifest["files"]:
                name = item["name"]
                if type(name) is not str or not _LEAF.fullmatch(name) or name in names:
                    _fail("publication_corrupt")
                names.add(name)
                data = read_file(directory, name, limit=charge)
                total += len(data)
                identity = (len(data), digest(data))
                if total > charge or identity != (item["size"], item["sha256"]):
                    _fail("publication_corrupt")
                if expected is not None:
                    original = expected.get(name)
                    if type(original) is bytes:
                        if original != data:
                            _fail("publication_changed")
                        data = original
                    elif original is None or asset_fact(original) != identity:
                        _fail("publication_changed")
                if include_assets:
                    assets.append((name, data))
            actual = _entries(directory)
            if resumable:
                if _STAGE_LOCK not in actual:
                    _fail("publication_corrupt")
                with directory.file(_STAGE_LOCK, os.O_RDONLY) as fd:
                    if os.fstat(fd).st_size != 1:
                        _fail("publication_corrupt")
                actual.remove(_STAGE_LOCK)
            if (actual != {"owner.json", "manifest.json", "reservation.json", *names}
                    or expected is not None and len(expected) != len(names)):
                _fail("publication_corrupt")
            return PublishedDataset(publication_id, metadata, tuple(assets))
    except FileNotFoundError:
        return None

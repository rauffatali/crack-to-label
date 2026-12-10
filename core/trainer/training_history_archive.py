"""Project-bound presentation archive.

Scientific receipts and runs are never changed by archival. A retained entry
only hides the exact terminal attempt (including its revisions); a later
observation or a different run store cannot inherit the archive decision.
"""
from contextlib import contextmanager
import hashlib
import os

from core.storage import ownership, paths
from . import training_run as domain, training_run_paths as run_paths
from . import training_runtime as native, training_workspace as workspace
from . import training_submission_store as submissions
from .model_lake import _file_operation, _publish_windows, _remove_pending
from .training_run_store import TrainingRunStore, _load

NAME = "history-archive-v1"
STATE = "archive.json"
PENDING = ".archive.pending"
MAX_ENTRIES = 4096
MAX_BYTES = 16 << 20


class HistoryArchiveError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _fail(code):
    raise HistoryArchiveError(code)

def _key(entry):
    return entry["kind"], entry["id"]


def _entry(entry):
    domain._fields(entry, ("kind", "id", "revision", "run_id", "run_revision"))
    domain._uuid(entry["id"])
    domain._integer(entry["revision"], 1, 65535)
    if entry["kind"] == "run":
        if entry["run_id"] is not None or entry["run_revision"] is not None:
            _fail("history_archive_invalid")
    elif entry["kind"] == "submission":
        if (entry["run_id"] is None) != (entry["run_revision"] is None):
            _fail("history_archive_invalid")
        if entry["run_id"] is not None:
            domain._uuid(entry["run_id"])
            domain._integer(entry["run_revision"], 1, 65535)
    else:
        _fail("history_archive_invalid")


def _empty(scope):
    return {"project_scope": scope, "revision": 0, "entries": []}


@contextmanager
def _directory(project, *, create=False):
    project.trainer_root
    with native._pin(project.root) as parent:
        if workspace._read(parent, "project.json", 8192) != project.to_json().encode("utf-8"):
            _fail("history_archive_invalid")
        root = project.root / NAME
        if not create and paths.inspect_path(root) is None:
            yield None
            return
        with parent.child(NAME, create=create, existing=True) as directory:
            if directory.identity["device"] != parent.identity["device"]:
                _fail("history_archive_invalid")
            with ownership.initialization_lock(root, create=create, passive=not create):
                directory.check()
                yield directory
                directory.check()


def _binding(project, store, directory):
    return {"application_id": project.to_dict()["application_id"],
            "store_id": run_paths._decode_marker(store._marker)["store_id"],
            "directory": directory.identity}


def _digest(value):
    return hashlib.sha256(domain._canonical(value)).hexdigest()


def _read(project, store, directory):
    if directory is None:
        return _empty(project.scope_id)
    names = workspace._names(directory)
    if names - {".storage.lock", STATE, PENDING}:
        _fail("history_archive_invalid")
    if STATE not in names:
        return _empty(project.scope_id)
    raw = workspace._read(directory, STATE, MAX_BYTES)
    envelope = domain._decode(raw, limit=MAX_BYTES, depth=16)
    domain._fields(envelope, ("schema_version", "binding", "state", "commitment"))
    state = envelope["state"]
    version = envelope["schema_version"]
    domain._integer(version, 1, 2)
    domain._fields(state, ("project_scope", "revision", "entries") +
                   (("deleted", "pending") if version == 2 else ()))
    domain._integer(state["revision"], 1, 2 ** 31 - 1)
    entries = state["entries"]
    if (envelope["binding"] != _binding(project, store, directory)
            or envelope["commitment"] != _digest(state)
            or state["project_scope"] != project.scope_id
            or domain._canonical(envelope) != raw
            or type(entries) is not list or len(entries) > MAX_ENTRIES):
        _fail("history_archive_invalid")
    for entry in entries:
        _entry(entry)
    if len({_key(entry) for entry in entries}) != len(entries):
        _fail("history_archive_invalid")
    if version == 2:
        from .training_history_deletion import validate_pending

        deleted = state["deleted"]
        if type(deleted) is not list:
            _fail("history_archive_invalid")
        for entry in deleted:
            _entry(entry)
        pending = validate_pending(state["pending"])
        keys = [_key(entry) for entry in [*entries, *deleted, *pending]]
        if len(keys) > MAX_ENTRIES or len(keys) != len(set(keys)):
            _fail("history_archive_invalid")
    return state


def _public(state):
    result = {key: value for key, value in state.items() if key != "pending"}
    if "pending" in state:
        result["pending_deletion"] = (state["pending"] or {}).get("entries", [])
    return result


def snapshot(project, *, store=None):
    if project is None:
        _fail("history_archive_invalid")
    with _directory(project) as directory:
        if directory is None:
            return _empty(project.scope_id)
        store = store or TrainingRunStore.open(project=project, inspect_pending=True)
        return _public(_read(project, store, directory))


def deleted_ids(state):
    entries = [*state.get("deleted", []), *state.get("pending_deletion", [])]
    return ({entry["id"] if entry["kind"] == "run" else entry["run_id"]
             for entry in entries} - {None},
            {entry["id"] for entry in entries if entry["kind"] == "submission"})


def assert_retained(store, *, run_id=None, submission_id=None):
    try:
        runs, receipts = deleted_ids(snapshot(store._project, store=store))
    except HistoryArchiveError:
        domain._fail("run_store_unavailable")
    if (run_id is not None and run_id in runs
            or submission_id is not None and submission_id in receipts):
        domain._fail("run_not_found")


def _terminal(run):
    wire = run.to_dict()
    launch = wire["launch"]
    return (wire["state"] in {"SUCCEEDED", "FAILED", "CANCELLED"} and
            (launch is None or launch["process_exit"] is not None))


def _validate_attempts(store, entries):
    with store._session(inspect_pending=True) as connection:
        for entry in entries:
            if entry["kind"] == "run":
                run = _load(connection, entry["id"], store._marker)
                if ("submission" in run.to_dict() or run.revision != entry["revision"]
                        or not _terminal(run)):
                    _fail("history_archive_ineligible")
            else:
                record, run = submissions._pair(connection, store._marker,
                    submissions._read(connection, store._marker, entry["id"]))
                if (record is None or record["revision"] != entry["revision"]
                        or record["run_id"] != entry["run_id"]):
                    _fail("history_archive_stale")
                if run is None:
                    if (entry["run_revision"] is not None or record["phase"] not in {"failed", "cancelled", "interrupted"}):
                        _fail("history_archive_ineligible")
                elif run.revision != entry["run_revision"] or not _terminal(run):
                    _fail("history_archive_ineligible")


def _write(project, store, directory, state):
    envelope = {"schema_version": 2 if "deleted" in state else 1,
                "binding": _binding(project, store, directory),
                "state": state, "commitment": _digest(state)}
    data = domain._canonical(envelope)
    if len(data) > MAX_BYTES:
        _fail("history_archive_capacity")
    _remove_pending(directory, PENDING)
    workspace._write(directory, PENDING, data)
    if workspace._read(directory, PENDING, MAX_BYTES) != data:
        _fail("history_archive_invalid")
    if os.name == "nt":
        with directory.file(PENDING, os.O_RDONLY) as fd:
            info = os.fstat(fd)
        _publish_windows(directory, PENDING, STATE, info, replace=True)
    else:
        _file_operation(directory, os.replace, PENDING, STATE)


def apply(project, *, expected_revision, operation, entries):
    domain._integer(expected_revision, 0, 2 ** 31 - 2)
    if operation not in {"archive", "restore"} or type(entries) is not list or not 1 <= len(entries) <= 50:
        _fail("history_archive_invalid")
    for entry in entries:
        _entry(entry)
    if len({_key(entry) for entry in entries}) != len(entries):
        _fail("history_archive_invalid")
    store = TrainingRunStore.open(project=project, inspect_pending=True)
    if operation == "archive":
        # Reject ineligible requests before creating a presentation namespace.
        _validate_attempts(store, entries)
    if snapshot(project)["revision"] != expected_revision:
        _fail("history_archive_stale")
    with _directory(project, create=operation == "archive") as directory:
        state = _read(project, store, directory)
        if state["revision"] != expected_revision or directory is None:
            _fail("history_archive_stale")
        if state.get("pending"):
            _fail("history_deletion_pending")
        current = {_key(entry): entry for entry in state["entries"]}
        if any(_key(entry) in {_key(item) for item in state.get("deleted", [])} for entry in entries):
            _fail("history_archive_ineligible")
        if operation == "archive":
            _validate_attempts(store, entries)
            if any(_key(entry) in current for entry in entries):
                _fail("history_archive_stale")
            current.update((_key(entry), entry) for entry in entries)
        else:
            if any(current.get(_key(entry)) != entry for entry in entries):
                _fail("history_archive_stale")
            for entry in entries:
                del current[_key(entry)]
        if len(current) + len(state.get("deleted", [])) > MAX_ENTRIES:
            _fail("history_archive_capacity")
        result = {**state, "revision": expected_revision + 1,
                  "entries": [current[key] for key in sorted(current)]}
        _write(project, store, directory, result)
        return _public(result)

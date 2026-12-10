"""SQLite run authority with atomic facts, strict replay and explicitly owned recovery."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import os

from core.trainer import training_run as d
from core.trainer import training_run_paths as p
from core.trainer import training_submission_store as submissions


_APPLICATION_ID = 0x43544C52
_SCHEMA = (
    "CREATE TABLE store_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), marker BLOB NOT NULL) STRICT",
    "CREATE TABLE runs (run_id TEXT PRIMARY KEY NOT NULL, header BLOB NOT NULL, header_sha256 TEXT NOT NULL, "
    "projection BLOB NOT NULL, projection_sha256 TEXT NOT NULL, revision INTEGER NOT NULL CHECK(revision BETWEEN 1 AND 65535), "
    "last_event_sequence INTEGER NOT NULL CHECK(last_event_sequence=revision), last_event_sha256 TEXT NOT NULL) STRICT",
    "CREATE TABLE events (run_id TEXT NOT NULL, sequence INTEGER NOT NULL CHECK(sequence BETWEEN 1 AND 65535), "
    "event BLOB NOT NULL, previous_sha256 TEXT NOT NULL, event_sha256 TEXT NOT NULL, PRIMARY KEY(run_id,sequence), "
    "FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE RESTRICT) STRICT",
)
_RUN_COLUMNS = "run_id,header,header_sha256,projection,projection_sha256,revision,last_event_sequence,last_event_sha256"


@contextmanager
def _sqlite_errors():
    import sqlite3
    try:
        yield
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            d._fail("run_store_busy")
        if isinstance(exc, (sqlite3.DatabaseError,)) and not isinstance(exc, sqlite3.OperationalError):
            d._fail("run_record_corrupt")
        d._fail("run_store_unavailable")
    except OSError:
        d._fail("run_store_unavailable")


def _checkpoint(connection):
    result = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if result is None or result[0] != 0 or result[1:] != (0, 0):
        d._fail("run_store_unavailable")


def _close(connection):
    connection.close()


def _commit(connection):
    connection.commit()


@contextmanager
def _database(root, *, write, new=False):
    import sqlite3
    if sqlite3.sqlite_version_info < (3, 37, 0):
        d._fail("unsupported_run_store_schema")
    db_path = root / "runs.sqlite3"
    before = p._regular(db_path)
    uri = db_path.as_uri() + ("?mode=rw" if write else "?mode=ro&immutable=1")
    with _sqlite_errors():
        connection = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
        completed = False
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            if write:
                if new:
                    if connection.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                        d._fail("run_store_unavailable")
                elif connection.execute("PRAGMA journal_mode").fetchone() != ("wal",):
                    d._fail("run_record_corrupt")
                connection.execute("PRAGMA synchronous=FULL")
            else:
                connection.execute("PRAGMA query_only=ON")
            yield connection
            completed = True
        finally:
            try:
                if connection.in_transaction:
                    connection.rollback()
                if write and (completed or connection.total_changes):
                    _checkpoint(connection)
            finally:
                _close(connection)
            after = p._regular(db_path)
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                d._fail("unsafe_path")


def _validate_binding(connection, marker):
    if connection.execute("PRAGMA application_id").fetchone() != (_APPLICATION_ID,):
        d._fail("run_record_corrupt")
    version = submissions._version(connection)
    if version not in (1, 2):
        d._fail("unsupported_run_store_schema")
    objects = connection.execute("SELECT type,name,sql FROM sqlite_schema ORDER BY name").fetchall()
    actual = {name: sql for kind, name, sql in objects if kind == "table"}
    expected = dict(zip(("store_meta", "runs", "events"), _SCHEMA))
    indexes = {"sqlite_autoindex_runs_1", "sqlite_autoindex_events_1"}
    if version == 2:
        expected["submissions"] = submissions.SCHEMA
        indexes.update(("sqlite_autoindex_submissions_1", "sqlite_autoindex_submissions_2"))
    if actual != expected:
        d._fail("run_record_corrupt")
    if any(kind != "table" and not (kind == "index" and sql is None and name in indexes)
           for kind, name, sql in objects):
        d._fail("run_record_corrupt")
    if connection.execute("SELECT singleton,length(marker) FROM store_meta").fetchall() != [(1, len(marker))]:
        d._fail("store_binding_mismatch")
    if connection.execute("SELECT singleton,marker FROM store_meta").fetchall() != [(1, marker)]:
        d._fail("store_binding_mismatch")


def _validate_database(connection, marker):
    _validate_binding(connection, marker)
    if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        d._fail("run_record_corrupt")
    if connection.execute("PRAGMA foreign_key_check").fetchall():
        d._fail("run_record_corrupt")
    submissions.validate_reciprocal_index(connection)


def _validate_store(connection, marker):
    _validate_database(connection, marker)
    for (run_id,) in connection.execute("SELECT run_id FROM runs ORDER BY run_id"):
        _load(connection, run_id, marker)


def _verify_recovery_binding(root, marker):
    import sqlite3

    if sqlite3.sqlite_version_info < (3, 37, 0):
        d._fail("unsupported_run_store_schema")
    with _sqlite_errors():
        connection = sqlite3.connect((root / "runs.sqlite3").as_uri() + "?mode=ro&immutable=1",
                                     uri=True, isolation_level=None)
        try:
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA query_only=ON")
            _validate_binding(connection, marker)
            wal = p._regular(root / "runs.sqlite3-wal", required=False)
            if wal is None or not wal.st_size:
                _validate_store(connection, marker)
        finally:
            connection.close()
        if wal is not None and wal.st_size:
            try:
                with p._verification_snapshot(root) as (database, pending):
                    with _memory_database(_committed_image(database, pending)) as recovered:
                        _validate_store(recovered, marker)
                        submissions.validate_recovery_image(recovered, marker)
            except (MemoryError, OverflowError):
                d._fail("run_store_unavailable")


@contextmanager
def _memory_database(image):
    import sqlite3

    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        if not callable(getattr(connection, "deserialize", None)):
            d._fail("unsupported_run_store_schema")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.deserialize(image)
        connection.execute("PRAGMA query_only=ON")
        yield connection
    finally:
        connection.close()


def _committed_image(database, pending):
    """Overlay the checksum-valid committed WAL prefix without disk recovery."""
    import struct

    if len(pending) < 32 or len(database) < 100:
        d._fail("run_record_corrupt")
    magic, version, page_size, _, salt1, salt2, check1, check2 = struct.unpack(">8I", pending[:32])
    if (magic not in (0x377F0682, 0x377F0683) or version != 3007000
            or page_size < 512 or page_size > 65536 or page_size & (page_size - 1)):
        d._fail("run_record_corrupt")
    database_page_size = int.from_bytes(database[16:18], "big")
    if page_size != (65536 if database_page_size == 1 else database_page_size) or len(database) % page_size:
        d._fail("run_record_corrupt")
    order = "<II" if magic == 0x377F0682 else ">II"

    def checksum(encoded, first=0, second=0):
        for left, right in struct.iter_unpack(order, encoded):
            first = (first + left + second) & 0xFFFFFFFF
            second = (second + right + first) & 0xFFFFFFFF
        return first, second

    if checksum(pending[:24]) != (check1, check2):
        d._fail("run_record_corrupt")
    frame_size = page_size + 24
    commit_end = None
    database_pages = 0
    for offset in range(32, len(pending) - frame_size + 1, frame_size):
        frame = pending[offset:offset + 24]
        page = pending[offset + 24:offset + frame_size]
        page_number, size, first_salt, second_salt, first_check, second_check = struct.unpack(">6I", frame)
        if not page_number or (first_salt, second_salt) != (salt1, salt2):
            break
        expected = checksum(page, *checksum(frame[:8], check1, check2))
        if expected != (first_check, second_check):
            break
        check1, check2 = expected
        if size:
            commit_end, database_pages = offset + frame_size, size
    if commit_end is None:
        d._fail("run_store_unavailable")
    base_pages = len(database) // page_size
    frame_count = (commit_end - 32) // frame_size
    if database_pages > base_pages + frame_count:
        d._fail("run_record_corrupt")
    pages = {}
    for offset in range(32, commit_end, frame_size):
        page_number = int.from_bytes(pending[offset:offset + 4], "big")
        if page_number <= database_pages:
            pages[page_number] = offset + 24
    if any(number not in pages for number in range(base_pages + 1, database_pages + 1)):
        d._fail("run_record_corrupt")
    try:
        image = bytearray(database[:database_pages * page_size])
        image.extend(bytes(max(0, database_pages * page_size - len(image))))
        for number, offset in pages.items():
            image[(number - 1) * page_size:number * page_size] = pending[offset:offset + page_size]
        if image[18:20] != b"\x02\x02":
            d._fail("run_record_corrupt")
        # SQLite deserialize requires rollback-mode header bytes; only this private image changes.
        image[18:20] = b"\x01\x01"
        return bytes(image)
    except (MemoryError, OverflowError):
        d._fail("run_store_unavailable")


def _new_uuid(factory):
    import uuid
    value = uuid.uuid4() if factory is None else factory()
    if type(value) is not uuid.UUID or value.version != 4 or value.variant != uuid.RFC_4122:
        d._fail()
    return value.hex


def _now(clock, floor=None):
    value = datetime.now(timezone.utc) if clock is None else clock()
    if type(value) is not datetime or value.tzinfo is not timezone.utc:
        d._fail()
    stamp = f"{value.year:04d}-{value.month:02d}-{value.day:02d}T{value.hour:02d}:{value.minute:02d}:{value.second:02d}.{value.microsecond:06d}Z"
    return max(stamp, floor) if floor is not None else stamp


def _context(project, root, marker, writable, clock=None, uuid_factory=None, *, inspect_pending=False):
    value = object.__new__(TrainingRunStore)
    for key, item in (("_project", project), ("_root", root), ("_marker", marker),
                      ("_writable", writable), ("_clock", clock), ("_uuid_factory", uuid_factory),
                      ("_inspect_pending", inspect_pending)):
        object.__setattr__(value, key, item)
    return value


def _decode_blob(blob, limit):
    if type(blob) is not bytes:
        d._fail("run_record_corrupt")
    value = d._decode(blob, limit=limit)
    if d._canonical(value) != blob:
        d._fail("run_record_corrupt")
    return value


_READ_MEMO = ContextVar("trainer_read_memo", default=None)


@contextmanager
def _memoized_read(connection):
    # A memo lives only inside one validated read transaction. No cached
    # authority survives connection close, mutation, or recovery.
    token = _READ_MEMO.set((connection, {}))
    try:
        yield
    finally:
        _READ_MEMO.reset(token)


def _load(connection, run_id, marker, *, verify_retry=True):
    context = _READ_MEMO.get()
    if context is None or context[0] is not connection:
        return _load_uncached(connection, run_id, marker, verify_retry=verify_retry)
    cache = context[1]
    key = (marker, run_id, verify_retry)
    if key not in cache:
        cache[key] = _load_uncached(connection, run_id, marker, verify_retry=verify_retry)
    return cache[key]


def _load_uncached(connection, run_id, marker, *, verify_retry=True):
    lengths = connection.execute("SELECT length(header),length(projection) FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if lengths is None:
        d._fail("run_not_found")
    if not (1 <= lengths[0] <= 2097152 and 1 <= lengths[1] <= 16384):
        d._fail("run_record_corrupt")
    row = connection.execute(f"SELECT {_RUN_COLUMNS} FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        d._fail("run_not_found")
    try:
        h, projection = _decode_blob(row[1], 2097152), _decode_blob(row[3], 16384)
        d._fields(h, d.header_fields(h))
        d._fields(projection, d.PROJECTION_FIELDS)
        if h["run_id"] != run_id or row[0] != run_id or row[2] != d._header_hash(h):
            d._fail("run_record_corrupt")
        owner = p._decode_marker(marker)
        if h["store_id"] != owner["store_id"] or h["scope_id"] != owner["scope_id"]:
            d._fail("run_record_corrupt")
        if (row[5], row[6]) != (projection["revision"], projection["last_event_sequence"]):
            d._fail("run_record_corrupt")
        bounds = connection.execute("SELECT count(*),max(length(event)) FROM events WHERE run_id=?", (run_id,)).fetchone()
        if bounds[0] != row[5] or bounds[1] is None or bounds[1] > 16384:
            d._fail("run_record_corrupt")
        history = connection.execute("SELECT sequence,event,previous_sha256,event_sha256 FROM events "
                                     "WHERE run_id=? ORDER BY sequence LIMIT 65536", (run_id,)).fetchall()
        if len(history) != row[5]:
            d._fail("run_record_corrupt")
        replay = d._Replay(h)
        previous = "0" * 64
        for sequence, (seq, blob, prior, digest) in enumerate(history, 1):
            event = _decode_blob(blob, 16384)
            if (seq != sequence or event["sequence"] != sequence or event["run_id"] != run_id
                    or prior != previous or digest != d._event_hash(event, previous)):
                d._fail("run_record_corrupt")
            if sequence == 1:
                d._validate_event(event)
                if (event["kind"] != "created" or event["payload"] != {"header_sha256": row[2]}
                        or event["timestamp"] != h["created_at"]):
                    d._fail("run_record_corrupt")
            else:
                replay.advance(event)
            previous = digest
        run = replay.finish()
        # The replay validates the complete header and every projection.
        # Exact canonical equality also rejects type substitutions (e.g. true
        # for 1) without separately reconstructing the same immutable plan.
        if (run._encoded != d._canonical({**h, **projection}) or row[7] != previous
                or row[4] != d._projection_hash(projection, row[2], previous)):
            d._fail("run_record_corrupt")
        launch = projection["launch"]
        if launch is not None and any(launch[field] is not None and launch[field]["platform"] != owner["platform"]
                                      for field in ("runtime_identity", "worker_identity")):
            d._fail("run_record_corrupt")
        submissions.validate_run_binding(connection, marker, h)
        if verify_retry and (h.get("submission") or {}).get("retry_of") is not None:
            submissions.validate_retry_lineage(connection, marker, h)
        return run
    except d.TrainingRunError:
        d._fail("run_record_corrupt")
    except (ValueError, TypeError, KeyError, OverflowError):
        d._fail("run_record_corrupt")


def _append_event(connection, event, previous):
    encoded = d._event_from_dict(event)._encoded
    digest = d._event_hash(event, previous)
    connection.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                       (event["run_id"], event["sequence"], encoded, previous, digest))
    return digest


def _parts(run):
    value = run.to_dict()
    return ({name: value[name] for name in d.header_fields(value)},
            {name: value[name] for name in d.PROJECTION_FIELDS})


@dataclass(frozen=True, slots=True, init=False)
class TrainingRunStore:
    _project: object
    _root: object
    _marker: bytes
    _writable: bool
    _clock: object
    _uuid_factory: object
    _inspect_pending: bool

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use TrainingRunStore.initialize or TrainingRunStore.open.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Run stores cannot be subclassed.")

    @classmethod
    def initialize(cls, *, project, clock=None, uuid_factory=None):
        if cls is not TrainingRunStore or any(item is not None and not callable(item) for item in (clock, uuid_factory)):
            d._fail()
        with _sqlite_errors(), p._initialization(project) as (root, marker):
            if marker is None:
                identity = _new_uuid(uuid_factory)
                project_marker = project.to_dict()
                marker = d._canonical({"schema_version": 1, "database_schema_version": 1,
                    "store_id": identity, "application_id": project_marker["application_id"],
                    "scope_id": project.scope_id, "platform": project_marker["platform"],
                    "root_path": p.paths.canonical_path_text(str(root), project_marker["platform"]),
                    "directory_identity": p.paths.directory_identity(root)})
                fd = os.open(root / "runs.sqlite3", os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600)
                os.close(fd)
                with _database(root, write=True, new=True) as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                    connection.execute("PRAGMA user_version=1")
                    for statement in _SCHEMA:
                        connection.execute(statement)
                    connection.execute("INSERT INTO store_meta VALUES (1,?)", (marker,))
                    _commit(connection)
                    _validate_database(connection, marker)
                p._publish(root, marker)
            else:
                _verify_recovery_binding(root, marker)
                with _database(root, write=True) as connection:
                    _validate_store(connection, marker)
            p._verify(project, root, marker, coordinated=True)
        return _context(project, root, marker, True, clock, uuid_factory)

    @classmethod
    def open(cls, *, project, writable=False, inspect_pending=False):
        if cls is not TrainingRunStore or type(writable) is not bool or type(inspect_pending) is not bool:
            d._fail()
        root = p._root(project)
        marker = p._verify(project, root)
        value = _context(project, root, marker, writable, inspect_pending=inspect_pending)
        with value._session():
            pass
        return value

    @classmethod
    def _read_context(cls, *, project):
        """Defer database validation to the immediately following read session."""
        if cls is not TrainingRunStore:
            d._fail()
        root = p._root(project)
        return _context(project, root, p._verify(project, root), False, inspect_pending=True)

    @classmethod
    @contextmanager
    def _read_transaction(cls, *, project):
        # A newly verified context enters the same coordinated session
        # immediately. Reopening an existing context still verifies afresh.
        store = cls._read_context(project=project)
        with store._checked_session(write=False, inspect_pending=True) as connection:
            yield store, connection

    @contextmanager
    def _session(self, *, write=False, inspect_pending=False):
        if type(self) is not TrainingRunStore:
            d._fail()
        if write and not self._writable:
            d._fail("run_store_read_only")
        p._verify(self._project, self._root, self._marker)
        with self._checked_session(write=write, inspect_pending=inspect_pending) as connection:
            yield connection

    @contextmanager
    def _checked_session(self, *, write, inspect_pending):
        if type(self) is not TrainingRunStore:
            d._fail()
        if write and not self._writable:
            d._fail("run_store_read_only")
        with _sqlite_errors(), p._mutex(self._root), p._lock(self._root):
            p._verify(self._project, self._root, self._marker, coordinated=True)
            if (inspect_pending or self._inspect_pending) and not write:
                wal = p._regular(self._root / "runs.sqlite3-wal", required=False)
                if wal is not None and wal.st_size:
                    ceiling = 64 * 1024 * 1024
                    if wal.st_size + p._regular(self._root / "runs.sqlite3").st_size > ceiling:
                        d._fail("run_store_unavailable")
                    with p._verification_snapshot(self._root) as (database, pending):
                        with _memory_database(_committed_image(database, pending)) as connection:
                            _validate_store(connection, self._marker)
                            submissions.validate_recovery_image(connection, self._marker)
                            yield connection
                    p._verify(self._project, self._root, self._marker, coordinated=True)
                    return
            p._clean_wal(self._root)
            if write:
                _verify_recovery_binding(self._root, self._marker)
            with _database(self._root, write=write) as connection:
                _validate_database(connection, self._marker)
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                else:
                    connection.execute("BEGIN")
                yield connection
            p._verify(self._project, self._root, self._marker, coordinated=True)

    def get(self, run_id):
        d._uuid(run_id)
        with self._session() as connection:
            return _load(connection, run_id, self._marker)

    def list_runs(self, *, after_run_id=None, limit=100):
        d._integer(limit, 1, 1000)
        if after_run_id is not None:
            d._uuid(after_run_id)
        with self._session() as connection:
            ids = connection.execute("SELECT run_id FROM runs WHERE run_id>? ORDER BY run_id LIMIT ?",
                                     (after_run_id or "", limit)).fetchall()
            return tuple(_load(connection, run_id, self._marker) for (run_id,) in ids)

    def list_recent_runs(self, *, after_run_id=None, limit=100):
        """Read a bounded page in insertion order, newest recorded runs first.

        The UUID cursor anchors the same validated store; row IDs are only
        internal ordering keys and never substitute for run identity.
        """
        d._integer(limit, 1, 1000)
        if after_run_id is not None:
            d._uuid(after_run_id)
        with self._session() as connection:
            return self._recent_page(connection, after_run_id, limit)

    def _recent_page(self, connection, after_run_id, limit):
        if after_run_id is None:
            rows = connection.execute("SELECT run_id FROM runs ORDER BY rowid DESC LIMIT ?", (limit,))
        else:
            index = connection.execute("SELECT rowid FROM runs WHERE run_id=?", (after_run_id,)).fetchone()
            if index is None:
                d._fail("run_conflict")
            rows = connection.execute("SELECT run_id FROM runs WHERE rowid<? ORDER BY rowid DESC LIMIT ?",
                                      (index[0], limit))
        return tuple(_load(connection, run_id, self._marker) for (run_id,) in rows.fetchall())

    def _test_evaluation_page(self, connection, source_run_id, after_run_id, limit, *, include_validation=False):
        """Locate a bounded source-specific page, then replay every selected run.

        Header JSON is only a selection hint, never a substitute for the
        committed header, event chain, or scientific output verification.
        """
        d._uuid(source_run_id)
        d._integer(limit, 1, 1000)
        datasets = ("independent_test", "training_validation") if include_validation else ("independent_test",)
        where = ("json_extract(CAST(header AS TEXT), '$.evaluation.source_run_id')=? "
                 "AND json_extract(CAST(header AS TEXT), '$.evaluation.dataset') IN (" +
                 ",".join("?" for _ in datasets) + ")")
        parameters = [source_run_id, *datasets]
        if after_run_id is not None:
            cursor = _load(connection, after_run_id, self._marker).to_dict()
            intent = cursor.get("evaluation") or {}
            if intent.get("source_run_id") != source_run_id or intent.get("dataset") not in datasets:
                d._fail("run_conflict")
            index = connection.execute("SELECT rowid FROM runs WHERE run_id=?", (after_run_id,)).fetchone()
            where += " AND rowid<?"
            parameters.append(index[0])
        parameters.append(limit)
        rows = connection.execute(f"SELECT run_id FROM runs WHERE {where} ORDER BY rowid DESC LIMIT ?",
                                  parameters).fetchall()
        selected = tuple(_load(connection, run_id, self._marker) for (run_id,) in rows)
        for record in selected:
            intent = record.to_dict().get("evaluation") or {}
            if intent.get("source_run_id") != source_run_id or intent.get("dataset") not in datasets:
                d._fail("run_record_corrupt")
        return selected

    def events(self, run_id, *, after_sequence=0, limit=100):
        d._uuid(run_id)
        d._integer(after_sequence, 0, 65535)
        d._integer(limit, 1, 1000)
        with self._session() as connection:
            _load(connection, run_id, self._marker)
            rows = connection.execute("SELECT event FROM events WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT ?",
                                      (run_id, after_sequence, limit)).fetchall()
            return tuple(d._event_from_dict(d._decode(blob, limit=16384)) for (blob,) in rows)

    def recovery_view(self, run_id):
        run = self.get(run_id)
        status = "terminal" if run.state in d.TERMINAL else "not_started" if run.state == "CREATED" else "unverified"
        return {"run_id": run_id, "revision": run.revision, "state": run.state,
                "execution_status": status, "requires_supervisor": status == "unverified"}

    def request_cancel(self, run_id, *, expected_revision):
        return self._fact(run_id, expected_revision, "cancel_requested", {})

    def _fact(self, run_id, expected_revision, kind, payload, *, nonce=None, controller_id=None, worker_identity=None):
        d._uuid(run_id)
        d._integer(expected_revision, 1, 65535)
        with self._session(write=True) as connection:
            run = _load(connection, run_id, self._marker)
            if run.revision != expected_revision:
                d._fail("run_conflict")
            value = run.to_dict()
            if kind in ("runtime_registered", "worker_ready"):
                field = "runtime_identity" if kind == "runtime_registered" else "worker_identity"
                d._guard(payload)
                if type(payload.get(field)) is not dict or payload[field].get("platform") != p._decode_marker(self._marker)["platform"]:
                    d._fail("run_conflict")
            if kind != "cancel_requested":
                d._uuid(nonce)
                d._uuid(controller_id)
                launch = value["launch"]
                if kind == "launch_claimed":
                    if (nonce, controller_id) != (payload.get("nonce"), payload.get("controller_id")):
                        d._fail("run_conflict")
                elif launch is None or (nonce, controller_id) != (launch["nonce"], launch["controller_id"]):
                    d._fail("run_conflict")
                if kind in ("worker_admitted", "progress_updated", "process_exit_observed", "recovery_checkpoint_committed",
                            "recovery_watch_registered", "recovery_cessation_observed") or (
                        kind == "execution_terminal" and launch is not None and launch["worker_identity"] is not None):
                    d._guard(worker_identity)
                    d._worker(worker_identity)
                    if launch is None or worker_identity != launch["worker_identity"]:
                        d._fail("run_conflict")
            timestamp = _now(self._clock, value["updated_at"])
            if kind == "process_exit_observed":
                platform = value["launch"]["worker_identity"]["platform"]
                d._integer(payload["process_exit"]["exit_code"], 0 if platform == "windows" else -(2 ** 31),
                           2 ** 32 - 1 if platform == "windows" else 2 ** 31 - 1)
                existing = value["launch"]["process_exit"]
                if existing is not None and existing["exit_code"] == payload["process_exit"]["exit_code"]:
                    payload = {"process_exit": existing}
                else:
                    payload = {"process_exit": {"observed_at": timestamp, "exit_code": payload["process_exit"]["exit_code"]}}
            updated = d._reduce(run, kind, payload, timestamp)
            if updated == run:
                connection.rollback()
                return run
            h, projection = _parts(updated)
            previous = connection.execute("SELECT last_event_sha256 FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
            event = {"schema_version": 1, "run_id": run_id, "sequence": updated.revision,
                     "timestamp": timestamp, "kind": kind, "payload": payload}
            digest = _append_event(connection, event, previous)
            cursor = connection.execute("UPDATE runs SET projection=?,projection_sha256=?,revision=?,"
                "last_event_sequence=?,last_event_sha256=? WHERE run_id=? AND revision=?",
                (d._canonical(projection), d._projection_hash(projection, d._header_hash(h), digest),
                 updated.revision, updated.revision, digest, run_id, expected_revision))
            if cursor.rowcount != 1:
                d._fail("run_conflict")
            _commit(connection)
            return updated

    def _claim_launch(self, run_id, *, expected_revision, nonce, controller_id):
        return self._fact(run_id, expected_revision, "launch_claimed", {"nonce": nonce, "controller_id": controller_id},
                          nonce=nonce, controller_id=controller_id)

    def _register_runtime(self, run_id, *, expected_revision, nonce, controller_id, runtime_identity):
        return self._fact(run_id, expected_revision, "runtime_registered", {"runtime_identity": runtime_identity},
                          nonce=nonce, controller_id=controller_id)

    def _worker_ready(self, run_id, *, expected_revision, nonce, controller_id, worker_identity):
        return self._fact(run_id, expected_revision, "worker_ready", {"worker_identity": worker_identity},
                          nonce=nonce, controller_id=controller_id)

    def _admit_worker(self, run_id, *, expected_revision, nonce, controller_id, worker_identity):
        return self._fact(run_id, expected_revision, "worker_admitted", {}, nonce=nonce,
                          controller_id=controller_id, worker_identity=worker_identity)

    def _progress(self, run_id, *, expected_revision, nonce, controller_id, worker_identity, progress):
        if type(progress) not in (d.TrainingRunProgress, d.ProviderProgress):
            d._fail()
        return self._fact(run_id, expected_revision, "progress_updated", {"progress": progress.to_dict()},
                          nonce=nonce, controller_id=controller_id, worker_identity=worker_identity)

    def _register_recovery_watch(self, run_id, *, expected_revision, nonce, controller_id, worker_identity, watch):
        return self._fact(run_id, expected_revision, "recovery_watch_registered", {"watch": watch},
                          nonce=nonce, controller_id=controller_id, worker_identity=worker_identity)

    def _record_recovery_cessation(self, run_id, *, expected_revision, nonce, controller_id,
                                   worker_identity, watch_sha256, recovery_sha256, lease):
        from .training_runtime import _ExecutorLease
        if type(lease) is not _ExecutorLease:
            d._fail("runtime_conflict")
        lease.check(self)
        return self._fact(run_id, expected_revision, "recovery_cessation_observed",
                          {"watch_sha256": watch_sha256, "recovery_sha256": recovery_sha256},
                          nonce=nonce, controller_id=controller_id, worker_identity=worker_identity)

    def _commit_recovery_checkpoint(self, run_id, *, expected_revision, nonce, controller_id, worker_identity, recovery_checkpoint):
        return self._fact(run_id, expected_revision, "recovery_checkpoint_committed", {"recovery_checkpoint": recovery_checkpoint},
                          nonce=nonce, controller_id=controller_id, worker_identity=worker_identity)

    def _terminal(self, run_id, *, expected_revision, nonce, controller_id, worker_identity=None, state, result=None, error=None):
        return self._fact(run_id, expected_revision, "execution_terminal", {"state": state, "result": result, "error": error},
                          nonce=nonce, controller_id=controller_id, worker_identity=worker_identity)

    def _observe_exit(self, run_id, *, expected_revision, nonce, controller_id, worker_identity, exit_code):
        return self._fact(run_id, expected_revision, "process_exit_observed",
                          {"process_exit": {"exit_code": exit_code}}, nonce=nonce,
                          controller_id=controller_id, worker_identity=worker_identity)

    def _create(self, plan, *, request_sha256=None, evaluation=None, submission_id=None, publication_id=None,
                execution_request=None):
        if not self._writable:
            d._fail("run_store_read_only")
        owner = p._decode_marker(self._marker)
        run_id = _new_uuid(self._uuid_factory)
        timestamp = _now(self._clock)
        h = {"schema_version": 1, "run_id": run_id, "store_id": owner["store_id"], "scope_id": owner["scope_id"],
             "created_at": timestamp, "plan": plan.to_dict(), "executor_identity": d.TrainingExecutorIdentity().to_dict(),
             "execution_kind": "contract_probe"}
        if request_sha256 is not None:
            h["execution_kind"] = d.PROVIDER_KIND
            h["executor_identity"] = d.provider_executor(request_sha256)
        if evaluation is not None:
            h["evaluation"] = evaluation
        with self._session(write=True) as connection:
            if submission_id is not None:
                record = submissions._read(connection, self._marker, submission_id)
                if (record is None or record["phase"] != "preparing" or request_sha256 is None
                        or (evaluation is not None) != (record["kind"] == "evaluation")):
                    d._fail("submission_conflict")
                timestamp = max(timestamp, record["updated_at"])
                h["created_at"] = timestamp
                if record["retry_of"] is not None:
                    original = _load(connection, record["retry_of"], self._marker).to_dict()
                    if (original["revision"] != record["intent"]["expected_revision"]
                            or original["state"] not in {"FAILED", "CANCELLED"} or "evaluation" in original
                            or original["plan"] != h["plan"]
                            or original["executor_identity"] != h["executor_identity"]
                            or original.get("submission", {}).get("publication_id") != publication_id):
                        d._fail("submission_conflict")
                h["submission"] = submissions.binding({**record, "publication_id": publication_id})
                from .training_submission_intent import admission_from_request, validate_plan_binding
                h["submission_admission"] = admission_from_request(execution_request, h, publication_id)
                validate_plan_binding(record["kind"], record["intent"], h)
            run = d._initial(h)
            _, projection = _parts(run)
            if connection.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
                d._fail("run_conflict")
            header_hash = d._header_hash(h)
            event = {"schema_version": 1, "run_id": run_id, "sequence": 1, "timestamp": timestamp,
                     "kind": "created", "payload": {"header_sha256": header_hash}}
            digest = d._event_hash(event, "0" * 64)
            connection.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)", (run_id, d._canonical(h), header_hash,
                d._canonical(projection), d._projection_hash(projection, header_hash, digest), 1, 1, digest))
            _append_event(connection, event, "0" * 64)
            if submission_id is not None:
                associated = submissions._transition(connection, self, record, "associated", run_id=run_id,
                                                     publication_id=publication_id)
                submissions._pair(connection, self._marker, associated)
            _commit(connection)
        return run

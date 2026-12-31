"""Project-scoped submission commitments held by the owned TrainingRun store."""

from contextlib import contextmanager
import errno
import hashlib
import os
import re

from . import training_run as domain, training_run_paths as paths
from . import preparation_diagnostics
from .training_submission_intent import validate_new_training_workload, validate_plan_binding, validate_recorded_intent


MAX_RECORDS = 256
MAX_RECORD_BYTES = 1 << 20
SCHEMA = (
    "CREATE TABLE submissions (submission_id TEXT PRIMARY KEY NOT NULL, "
    "run_id TEXT UNIQUE REFERENCES runs(run_id) ON DELETE RESTRICT, "
    "record BLOB NOT NULL, record_sha256 TEXT NOT NULL) STRICT"
)
_LOCK = ".submission.lock"
_FIELDS = ("schema_version", "submission_id", "scope_id", "store_id", "kind", "intent",
           "intent_sha256", "created_at", "updated_at", "phase", "revision", "error",
           "run_id", "publication_id", "retry_of")
_PHASES = {"accepted", "preparing", "associated", "cancelled", "failed", "interrupted"}
# Advisory progress metadata never grants publication readiness or run authority.
_ACTIVITY_STAGES = {name: index for index, names in enumerate((
    ("checkpoint",), ("configuration",), ("resources",), ("convert",),
    ("publish",), ("verify", "reuse"), ("ready", "request"), ("associate",)
)) for name in names}
_TRANSITIONS = {"accepted": {"preparing", "cancelled", "failed", "interrupted"},
                "preparing": {"associated", "cancelled", "failed", "interrupted"}}


def _digest(value):
    return hashlib.sha256(domain._canonical(value)).hexdigest()


def _validate(record, marker):
    schema = record.get("schema_version") if type(record) is dict else None
    domain._integer(schema, 1, 3)
    fields = ((*_FIELDS, "preparation", "preparation_retry_of", "preparation_retry_revision")
              if schema == 3 else (*_FIELDS, "preparation") if schema == 2 else _FIELDS)
    domain._fields(record, (*fields, *(key for key in ("preparation_activity", "preparation_failure")
                                      if key in record)))
    if schema == 3:
        domain._uuid(record["preparation_retry_of"])
        domain._integer(record["preparation_retry_revision"], 2, 3)
        if (record["kind"] != "training" or record["preparation_retry_of"] == record["submission_id"]
                or type(record["intent"]) is not dict or record["intent"].get("prepare_only") is not True):
            domain._fail("submission_corrupt")
    owner = paths._decode_marker(marker)
    if (record["scope_id"], record["store_id"]) != (owner["scope_id"], owner["store_id"]):
        domain._fail("submission_corrupt")
    domain._uuid(record["submission_id"])
    domain._timestamp(record["created_at"])
    domain._timestamp(record["updated_at"])
    domain._integer(record["revision"], 1, 3)
    intent, phase = record["intent"], record["phase"]
    if (record["kind"] not in ("training", "evaluation", "retry") or type(intent) is not dict
            or intent.get("project_scope") != record["scope_id"]
            or intent.get("submission_id") != record["submission_id"]
            or record["intent_sha256"] != _digest({"kind": record["kind"], "intent": intent})
            or phase not in _PHASES or record["updated_at"] < record["created_at"]):
        domain._fail("submission_corrupt")
    revision = record["revision"]
    validate_recorded_intent(record["kind"], intent)
    if ((phase == "accepted" and (revision != 1 or record["created_at"] != record["updated_at"]))
            or (phase == "preparing" and revision != 2)
            or (phase == "associated" and revision != 3)
            or (phase in {"cancelled", "failed", "interrupted"} and revision < 2)):
        domain._fail("submission_corrupt")
    if phase == "associated":
        domain._uuid(record["run_id"])
        domain._sha(record["publication_id"])
    elif record["run_id"] is not None or record["publication_id"] is not None:
        domain._fail("submission_corrupt")
    if schema == 2 or schema == 3 and record["preparation"] is not None:
        preparation = record["preparation"]
        domain._fields(preparation, ("publication_id", "phase", "total", "completed"))
        domain._sha(preparation["publication_id"])
        domain._integer(preparation["total"], 1, 20004 if intent.get("workload")=="local_research" else 256)
        domain._integer(preparation["completed"], 0, preparation["total"])
        if (record["kind"] != "training" or phase == "accepted"
                or preparation["phase"] not in ("publishing", "ready")
                or preparation["phase"] == "ready" and preparation["completed"] != preparation["total"]
                or phase == "associated" and (preparation["phase"] != "ready"
                    or preparation["publication_id"] != record["publication_id"])):
            domain._fail("submission_corrupt")
    if "preparation_activity" in record:
        activity = record["preparation_activity"]
        domain._fields(activity, ("mode", "stage", "completed", "total", "started_at", "reused"))
        if (record["kind"] != "training" or phase == "accepted"
                or activity["mode"] not in ("prepare", "launch")
                or type(activity["stage"]) is not str or activity["stage"] not in _ACTIVITY_STAGES
                or type(activity["reused"]) is not bool):
            domain._fail("submission_corrupt")
        domain._timestamp(activity["started_at"])
        if not record["created_at"] <= activity["started_at"] <= record["updated_at"]:
            domain._fail("submission_corrupt")
        if activity["stage"] in ("convert", "publish"):
            domain._integer(activity["total"], 1, 20004)
            domain._integer(activity["completed"], 0, activity["total"])
        elif activity["completed"] is not None or activity["total"] is not None:
            domain._fail("submission_corrupt")
        if activity["stage"] == "ready" and (record.get("preparation") or {}).get("phase") != "ready":
            domain._fail("submission_corrupt")
    if schema == 3 and phase == "associated" and record["preparation"] is None:
        domain._fail("submission_corrupt")
    if phase in {"failed", "interrupted"}:
        if type(record["error"]) is not str or not re.fullmatch(r"[a-z0-9_]{1,80}", record["error"]):
            domain._fail("submission_corrupt")
    elif record["error"] is not None:
        domain._fail("submission_corrupt")
    if "preparation_failure" in record:
        diagnostic = record["preparation_failure"]
        if (phase != "failed" or not preparation_diagnostics.valid(diagnostic, record["error"])
                or record["kind"] != ("evaluation" if diagnostic["kind"] == "independent_test" else "training")):
            domain._fail("submission_corrupt")
    if record["kind"] == "retry":
        domain._uuid(record["retry_of"])
        domain._fields(intent, ("project_scope", "submission_id", "source_run_id", "expected_revision"))
        domain._integer(intent["expected_revision"], 1, 65535)
        if record["retry_of"] != intent["source_run_id"] or record["retry_of"] == record["run_id"]:
            domain._fail("submission_corrupt")
    elif record["retry_of"] is not None:
        domain._fail("submission_corrupt")


def _version(connection):
    return connection.execute("PRAGMA user_version").fetchone()[0]


def binding(record):
    return {"submission_id": record["submission_id"], "intent_sha256": record["intent_sha256"],
            "publication_id": record["publication_id"], "retry_of": record["retry_of"]}


def validate_reciprocal_index(connection):
    """Check links in SQL without replaying every run's event history."""
    header = "CAST(r.header AS TEXT)"
    bound = "instr(r.header, X'227375626D697373696F6E223A') > 0"
    if _version(connection) == 1:
        if connection.execute(f"SELECT 1 FROM runs r WHERE {bound} LIMIT 1").fetchone():
            domain._fail("submission_corrupt")
        return
    defect = connection.execute(f"""
        SELECT 1 FROM runs r LEFT JOIN submissions s ON s.run_id = r.run_id
        LEFT JOIN runs original ON original.run_id = CASE WHEN {bound}
            THEN json_extract({header}, '$.submission.retry_of') END
        WHERE ({bound} OR s.run_id IS NOT NULL)
          AND (s.submission_id IS NULL
               OR json_extract({header}, '$.submission.submission_id') IS NOT s.submission_id
               OR json_extract({header}, '$.submission.intent_sha256') IS NOT
                  json_extract(CAST(s.record AS TEXT), '$.intent_sha256')
               OR json_extract({header}, '$.submission.publication_id') IS NOT
                  json_extract(CAST(s.record AS TEXT), '$.publication_id')
               OR json_extract({header}, '$.submission.retry_of') IS NOT
                  json_extract(CAST(s.record AS TEXT), '$.retry_of')
               OR (json_extract({header}, '$.submission.retry_of') IS NOT NULL
                   AND (original.rowid IS NULL OR original.rowid >= r.rowid)))
        LIMIT 1
    """).fetchone()
    if defect:
        domain._fail("submission_corrupt")


def _read_record(connection, marker, submission_id):
    from .training_run_store import _decode_blob

    domain._uuid(submission_id)
    if _version(connection) == 1:
        return None
    bounds = connection.execute("SELECT length(record) FROM submissions WHERE submission_id=?",
                                (submission_id,)).fetchone()
    if bounds is None:
        return None
    if not 1 <= bounds[0] <= MAX_RECORD_BYTES:
        domain._fail("submission_corrupt")
    run_id, encoded, digest = connection.execute(
        "SELECT run_id,record,record_sha256 FROM submissions WHERE submission_id=?", (submission_id,)).fetchone()
    try:
        record = _decode_blob(encoded, MAX_RECORD_BYTES)
        _validate(record, marker)
        if (submission_id != record["submission_id"] or run_id != record["run_id"]
                or digest != hashlib.sha256(encoded).hexdigest()):
            domain._fail("submission_corrupt")
    except (ValueError, KeyError, TypeError, OverflowError):
        domain._fail("submission_corrupt")
    return record


def is_preparation_retry_source(record):
    return (record is not None and record["kind"] == "training"
            and record["intent"].get("prepare_only") is True
            and record["phase"] in {"failed", "interrupted", "cancelled"}
            and record["run_id"] is None
            and record["error"] != "cancellation_requires_intervention")


def _read(connection, marker, submission_id):
    record = _read_record(connection, marker, submission_id)
    current = record
    # A linked attempt must preserve the exact source intent (except its own
    # ID) and refer only to an earlier, definitively terminal preparation.
    # Row ordering and the existing record cap bound lineage traversal.
    for _ in range(MAX_RECORDS):
        if current is None or current["schema_version"] != 3:
            return record
        source = _read_record(connection, marker, current["preparation_retry_of"])
        order = connection.execute(
            "SELECT src.rowid < child.rowid FROM submissions src, submissions child "
            "WHERE src.submission_id=? AND child.submission_id=?",
            (current["preparation_retry_of"], current["submission_id"])).fetchone()
        if (not is_preparation_retry_source(source) or order != (1,)
                or source["revision"] != current["preparation_retry_revision"]
                or current["intent"] != {**source["intent"], "submission_id": current["submission_id"]}):
            domain._fail("submission_corrupt")
        current = source
    domain._fail("submission_corrupt")


def _preparation_successor(connection, marker, source_id):
    if _version(connection) == 1:
        return None
    ids = connection.execute(
        "SELECT submission_id FROM submissions WHERE "
        "json_extract(CAST(record AS TEXT), '$.preparation_retry_of')=? LIMIT 2",
        (source_id,)).fetchall()
    if len(ids) > 1:
        domain._fail("submission_corrupt")
    return _read(connection, marker, ids[0][0]) if ids else None


def preparation_successor(store, source_id):
    with store._session(inspect_pending=True) as connection:
        return _pair(connection, store._marker,
                     _preparation_successor(connection, store._marker, source_id))


def _pair(connection, marker, record):
    from .training_run_store import _load

    if record is None or record["run_id"] is None:
        return record, None
    try:
        run = _load(connection, record["run_id"], marker)
    except domain.TrainingRunError:
        domain._fail("submission_corrupt")
    return record, run


def validate_retry_lineage(connection, marker, wire):
    from .training_run_store import _load

    for _ in range(MAX_RECORDS):
        record = _read(connection, marker, wire["submission"]["submission_id"])
        if record["retry_of"] is None:
            return
        original = _load(connection, record["retry_of"], marker, verify_retry=False).to_dict()
        prior = original.get("submission")
        order = connection.execute(
            "SELECT src.rowid < attempt.rowid FROM runs src, runs attempt "
            "WHERE src.run_id=? AND attempt.run_id=?", (record["retry_of"], wire["run_id"])).fetchone()
        if ("evaluation" in original or original["state"] not in {"FAILED", "CANCELLED"}
                or original["revision"] != record["intent"]["expected_revision"]
                or original["plan"] != wire["plan"]
                or original["executor_identity"] != wire["executor_identity"]
                or prior is None or prior["publication_id"] != record["publication_id"]
                or order != (1,)):
            domain._fail("submission_corrupt")
        wire = original
    domain._fail("submission_corrupt")


def validate_run_binding(connection, marker, wire):
    commitment = wire.get("submission")
    if commitment is None:
        return
    record = _read(connection, marker, commitment["submission_id"])
    if (record is None or record["run_id"] != wire["run_id"] or commitment != binding(record)
            or wire["created_at"] < record["created_at"]
            or ("evaluation" in wire) != (record["kind"] == "evaluation")):
        domain._fail("submission_corrupt")
    validate_plan_binding(record["kind"], record["intent"], wire)


def validate_recovery_image(connection, marker):
    if _version(connection) == 1:
        return
    ids = connection.execute("SELECT submission_id FROM submissions LIMIT ?", (MAX_RECORDS + 1,)).fetchall()
    if len(ids) > MAX_RECORDS:
        domain._fail("submission_corrupt")
    for (submission_id,) in ids:
        _pair(connection, marker, _read(connection, marker, submission_id))


def get(store, submission_id):
    with store._session(inspect_pending=True) as connection:
        return _pair(connection, store._marker, _read(connection, store._marker, submission_id))


def _history_root(connection, marker, record, cache):
    """Resolve the canonical experiment through validated retry ancestry."""
    from .training_run_store import _load

    chain, seen = [], set()
    while record["submission_id"] not in cache:
        key = record["submission_id"]
        if key in seen or len(chain) >= MAX_RECORDS:
            domain._fail("submission_corrupt")
        seen.add(key)
        chain.append(key)
        if record.get("preparation_retry_of"):
            record = _read(connection, marker, record["preparation_retry_of"])
        elif record["retry_of"]:
            prior = _load(connection, record["retry_of"], marker).to_dict()
            commitment = prior.get("submission")
            if (commitment is None or "evaluation" in prior
                    or prior["state"] not in {"FAILED", "CANCELLED"}
                    or prior["revision"] != record["intent"]["expected_revision"]):
                domain._fail("submission_corrupt")
            record = _read(connection, marker, commitment["submission_id"])
        else:
            cache[key] = record
            break
        if record is None:
            domain._fail("submission_corrupt")
    root = cache[record["submission_id"]]
    for key in chain:
        cache[key] = root
    return root


def list_recent(store, *, after=None, limit=32, history=False):
    domain._integer(limit, 1, 100)
    if after is not None:
        domain._uuid(after)
    with store._session(inspect_pending=True) as connection:
        return _list_recent(connection, store, after=after, limit=limit, history=history)


def _list_recent(connection, store, *, after, limit, history):
    if _version(connection) == 1:
        return (), None
    if connection.execute("SELECT count(*) FROM submissions").fetchone()[0] > MAX_RECORDS:
        domain._fail("submission_corrupt")
    if after is None:
        keys = connection.execute("SELECT submission_id FROM submissions ORDER BY rowid DESC LIMIT ?",
                                  (limit + 1,)).fetchall()
    else:
        index = connection.execute("SELECT rowid FROM submissions WHERE submission_id=?", (after,)).fetchone()
        if index is None:
            domain._fail("submission_conflict")
        keys = connection.execute("SELECT submission_id FROM submissions WHERE rowid < ? "
                                  "ORDER BY rowid DESC LIMIT ?", (index[0], limit + 1)).fetchall()
    rows = tuple(_pair(connection, store._marker, _read(connection, store._marker, key))
                 for (key,) in keys[:limit])
    if history:
        roots = {}
        rows = tuple((record, run, _history_root(connection, store._marker, record, roots))
                     for record, run in rows)
    return rows, keys[limit - 1][0] if len(keys) > limit else None


def accept(store, *, kind, intent, retry_of=None, preparation_retry_of=None, preparation_retry_revision=None):
    from .training_run_store import _commit, _now

    validate_recorded_intent(kind, intent)
    submission_id = intent["submission_id"]
    digest = _digest({"kind": kind, "intent": intent})
    with store._session(write=True) as connection:
        previous = _read(connection, store._marker, submission_id)
        if previous is not None:
            if (previous["intent_sha256"] != digest or previous["intent"] != intent or previous["kind"] != kind
                    or previous.get("preparation_retry_of") != preparation_retry_of
                    or previous.get("preparation_retry_revision") != preparation_retry_revision):
                domain._fail("submission_conflict")
            return (*_pair(connection, store._marker, previous), False)
        if preparation_retry_of is not None:
            source = _read(connection, store._marker, preparation_retry_of)
            if (kind != "training" or not is_preparation_retry_source(source)
                    or source["revision"] != preparation_retry_revision
                    or intent != {**source["intent"], "submission_id": submission_id}
                    or _preparation_successor(connection, store._marker, preparation_retry_of) is not None):
                domain._fail("submission_conflict")
        elif preparation_retry_revision is not None:
            domain._fail("submission_conflict")
        if kind == "training":
            validate_new_training_workload(intent)
        if _version(connection) == 1:
            connection.execute(SCHEMA)
            connection.execute("PRAGMA user_version=2")
        if connection.execute("SELECT count(*) FROM submissions").fetchone()[0] >= MAX_RECORDS:
            domain._fail("submission_capacity_exhausted")
        owner = paths._decode_marker(store._marker)
        now = _now(store._clock)
        record = {"schema_version": 1, "scope_id": owner["scope_id"], "store_id": owner["store_id"],
                  "submission_id": submission_id, "kind": kind, "intent": intent, "intent_sha256": digest,
                  "created_at": now, "updated_at": now, "revision": 1, "phase": "accepted",
                  "error": None, "run_id": None, "publication_id": None, "retry_of": retry_of}
        if preparation_retry_of is not None:
            record.update(schema_version=3, preparation=None, preparation_retry_of=preparation_retry_of,
                          preparation_retry_revision=preparation_retry_revision)
        _validate(record, store._marker)
        encoded = domain._canonical(record)
        if len(encoded) > MAX_RECORD_BYTES:
            domain._fail("submission_capacity_exhausted")
        connection.execute("INSERT INTO submissions VALUES (?,NULL,?,?)",
                           (submission_id, encoded, hashlib.sha256(encoded).hexdigest()))
        _commit(connection)
        return record, None, True


def _transition(connection, store, record, phase, *, error=None, run_id=None, publication_id=None,
                diagnostic=None):
    from .training_run_store import _now

    if phase not in _TRANSITIONS.get(record["phase"], ()):
        domain._fail("submission_conflict")
    result = {**record, "phase": phase, "revision": record["revision"] + 1,
              "updated_at": _now(store._clock, record["updated_at"]),
              "error": error, "run_id": run_id, "publication_id": publication_id}
    if diagnostic is not None:
        result["preparation_failure"] = diagnostic
    _validate(result, store._marker)
    encoded = domain._canonical(result)
    if len(encoded) > MAX_RECORD_BYTES:
        domain._fail("submission_capacity_exhausted")
    connection.execute("UPDATE submissions SET run_id=?,record=?,record_sha256=? WHERE submission_id=?",
                       (run_id, encoded, hashlib.sha256(encoded).hexdigest(), record["submission_id"]))
    return result


def transition(store, submission_id, expected_revision, phase, *, error=None, diagnostic=None):
    from .training_run_store import _commit

    if phase == "associated":
        domain._fail("submission_conflict")
    with store._session(write=True) as connection:
        record = _read(connection, store._marker, submission_id)
        if record is None or record["revision"] != expected_revision:
            domain._fail("submission_conflict")
        result = _transition(connection, store, record, phase, error=error, diagnostic=diagnostic)
        _commit(connection)
        return result


def record_preparation(store, submission_id, publication_id, completed, total, *, ready=False):
    from .training_run_store import _commit, _now

    with store._session(write=True) as connection:
        record = _read(connection, store._marker, submission_id)
        if record is None or record["kind"] != "training" or record["phase"] != "preparing":
            domain._fail("submission_conflict")
        previous = record.get("preparation")
        if previous is not None:
            if (previous["publication_id"], previous["total"]) != (publication_id, total):
                domain._fail("submission_conflict")
            if previous["phase"] == "ready" or (previous["completed"] >= completed and not ready):
                return previous
        progress = {"publication_id": publication_id, "total": total, "completed": completed,
                    "phase": "ready" if ready else "publishing"}
        new_record = {**record, "schema_version": 3 if record["schema_version"] == 3 else 2, "preparation": progress,
                      "updated_at": _now(store._clock, record["updated_at"])}
        _validate(new_record, store._marker)
        encoded = domain._canonical(new_record)
        if len(encoded) > MAX_RECORD_BYTES:
            domain._fail("submission_capacity_exhausted")
        connection.execute("UPDATE submissions SET record=?, record_sha256=? WHERE submission_id=?",
                           (encoded, hashlib.sha256(encoded).hexdigest(), submission_id))
        _commit(connection)
        return progress


def record_activity(store, submission_id, *, mode, stage, completed=None, total=None, begin=False):
    """Record observed phases without changing the submission revision or authority."""
    from .training_run_store import _commit, _now

    with store._session(write=True) as connection:
        record = _read(connection, store._marker, submission_id)
        if record is None or record["kind"] != "training" or record["phase"] != "preparing":
            domain._fail("submission_conflict")
        previous = record.get("preparation_activity")
        now = _now(store._clock, record["updated_at"])
        if begin:
            if stage != "checkpoint":
                domain._fail("submission_conflict")
            started, reused = now, False
        else:
            if (previous is None or previous["mode"] != mode or type(stage) is not str
                    or stage not in _ACTIVITY_STAGES or _ACTIVITY_STAGES[stage] < _ACTIVITY_STAGES[previous["stage"]]):
                domain._fail("submission_conflict")
            if previous["stage"] == stage and previous["total"] is not None:
                if total != previous["total"] or type(completed) is not int or completed < previous["completed"]:
                    domain._fail("submission_conflict")
            started = previous["started_at"]
            reused = previous["reused"] or previous["stage"] == "reuse" and stage in ("ready", "request", "associate")
        activity = {"mode": mode, "stage": stage, "completed": completed, "total": total,
                    "started_at": started, "reused": reused}
        if activity == previous:
            return activity
        value = {**record, "preparation_activity": activity, "updated_at": now}
        _validate(value, store._marker)
        encoded = domain._canonical(value)
        if len(encoded) > MAX_RECORD_BYTES:
            domain._fail("submission_capacity_exhausted")
        connection.execute("UPDATE submissions SET record=?, record_sha256=? WHERE submission_id=?",
                           (encoded, hashlib.sha256(encoded).hexdigest(), submission_id))
        _commit(connection)
        return activity


@contextmanager
def lease(store):
    """Prove absence of another submission owner without granting native execution authority."""
    from . import training_runtime as native

    with paths._mutex(store._root), paths._lock(store._root):
        paths._verify(store._project, store._root, store._marker, coordinated=True)
        with native._pin(store._root) as directory:
            missing = paths._regular(store._root / _LOCK, required=False) is None
            flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if missing else 0)
            with directory.file(_LOCK, flags) as opened:
                if missing:
                    if os.write(opened, b"\0") != 1:
                        domain._fail("submission_corrupt")
                    os.fsync(opened)
                if os.fstat(opened).st_size != 1:
                    domain._fail("submission_corrupt")
                fd = os.dup(opened)
    try:
        try:
            native._native_lock(fd, True)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                domain._fail("submission_busy")
            raise
        try:
            with native._pin(store._root) as directory:
                directory.same_file(_LOCK, fd)
                yield
                directory.same_file(_LOCK, fd)
        finally:
            native._native_lock(fd, False)
    finally:
        os.close(fd)

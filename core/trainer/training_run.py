"""Inert, canonical run facts; these values neither attest liveness nor execute work."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import re

from core.trainer import training_plan as _plan


HEADER_FIELDS = ("schema_version", "run_id", "store_id", "scope_id", "created_at",
                 "plan", "executor_identity", "execution_kind")
PROJECTION_FIELDS = ("state", "revision", "last_event_sequence", "updated_at", "started_at",
                     "finished_at", "launch", "cancel_requested_at", "progress", "result", "error")
TERMINAL = frozenset(("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"))
STATES = TERMINAL | {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED"}
INTERRUPTION_CODES = frozenset(("worker_lost", "ownership_unverified", "cancellation_requires_intervention"))
FAILURE_CODES = frozenset(("plan_revalidation_failed", "executor_unavailable", "runtime_missing",
                           "runtime_conflict", "worker_start_failed", "worker_start_timeout",
                           "worker_protocol_mismatch", "worker_exit_nonzero", "worker_terminal_missing"))
_CODES = frozenset(("invalid_training_run", "unsupported_training_run_schema", "training_run_too_large",
                    "plan_binding_mismatch", "executor_mismatch", "unsupported_execution_kind",
                    "run_scope_mismatch", "store_binding_mismatch", "unsafe_path", "run_store_not_found",
                    "run_store_unavailable", "unsupported_run_store_schema", "run_store_read_only",
                    "run_record_corrupt", "run_not_found", "run_conflict", "run_store_busy",
                    "run_not_startable", "submission_conflict", "submission_busy",
                    "submission_corrupt", "submission_capacity_exhausted")) | FAILURE_CODES | INTERRUPTION_CODES
_UUID = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]{0,38})\Z")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\Z")
_EXECUTOR = {"executor_kind": "local-process", "executor_contract_version": 1, "worker_protocol_version": 1}
_RESULT = {"kind": "contract_probe", "passed": True, "worker_protocol_version": 1}
PROVIDER_KIND = "ultralytics_train_v1"
WORKER_PROVIDER_FAILURES = frozenset(("provider_preflight_failed", "provider_execution_failed",
                                      "provider_output_invalid", "provider_quota_exceeded", "cuda_out_of_memory", "cuda_amp_incompatible"))
PROVIDER_FAILURES = WORKER_PROVIDER_FAILURES | frozenset((
    "provider_training_timeout", "provider_heartbeat_timeout",
    "provider_native_exit_timeout", "provider_staging_verification_timeout",
))
_CODES = _CODES | PROVIDER_FAILURES | frozenset(("local_dataset_storage_limit","local_insufficient_memory","local_insufficient_disk","local_worker_memory_limit"))


def provider_executor(request_sha256):
    _sha(request_sha256)
    return {"executor_kind": "local-process", "executor_contract_version": 2,
            "worker_protocol_version": 2, "request_sha256": request_sha256}


def _provider_progress(value):
    _fields(value, ("phase", "completed", "total"))
    if value["phase"] != PROVIDER_KIND:
        _fail()
    _integer(value["total"], 1, 500)
    _integer(value["completed"], 0, value["total"])


@dataclass(frozen=True, slots=True)
class ProviderProgress:
    completed: int
    total: int

    def to_dict(self):
        value = {"phase": PROVIDER_KIND, "completed": self.completed, "total": self.total}
        _provider_progress(value)
        return value
_EVENT_FIELDS = ("schema_version", "run_id", "sequence", "timestamp", "kind", "payload")
_PAYLOADS = {
    "created": ("header_sha256",), "launch_claimed": ("nonce", "controller_id"),
    "runtime_registered": ("runtime_identity",), "worker_ready": ("worker_identity",),
    "worker_admitted": (), "cancel_requested": (), "progress_updated": ("progress",),
    "execution_terminal": ("state", "result", "error"), "process_exit_observed": ("process_exit",),
    "recovery_checkpoint_committed": ("recovery_checkpoint",),
    "recovery_watch_registered": ("watch",),
    "recovery_cessation_observed": ("watch_sha256", "recovery_sha256"),
}


class TrainingRunError(ValueError):
    def __init__(self, code):
        if type(code) is not str or code not in _CODES:
            raise ValueError("Unknown TrainingRun error code.")
        self.code = code
        super().__init__(f"TrainingRun operation failed: {code}.")


def _fail(code="invalid_training_run"):
    raise TrainingRunError(code) from None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _guard(value, *, limit=2_097_152, depth=12):
    budget = 0

    def visit(item, level):
        nonlocal budget
        kind = type(item)
        if kind in (dict, list) and level > depth:
            _fail()
        if kind is dict:
            budget += 2 + len(item)
            if budget > limit:
                _fail("training_run_too_large")
            for key, val in item.items():
                if type(key) is not str:
                    _fail()
                visit(key, level)
                visit(val, level + 1)
        elif kind is list:
            budget += 2 + len(item)
            if budget > limit:
                _fail("training_run_too_large")
            for val in item:
                visit(val, level + 1)
        elif kind is str:
            try:
                budget += len(item.encode("utf-8")) + 2
            except UnicodeError:
                _fail()
        elif kind is int:
            if abs(item) >= 10 ** 39:
                _fail()
            budget += len(str(item))
        elif item is None or kind is bool:
            budget += 5
        else:
            _fail()
        if budget > limit:
            _fail("training_run_too_large")

    visit(value, 1)
    size = len(_canonical(value))
    if size > limit:
        _fail("training_run_too_large")
    return budget, size


def _decode(value, *, limit=2_097_152, depth=12):
    if type(value) not in (str, bytes):
        _fail()
    if len(value) > limit:
        _fail("training_run_too_large")

    def pairs(items):
        result = {}
        for key, val in items:
            if key in result:
                _fail()
            result[key] = val
        return result

    def number(token):
        if len(token.lstrip("-")) > 39:
            _fail()
        return int(token)

    def reject(_):
        _fail()

    try:
        text = value.decode("utf-8") if type(value) is bytes else value
        if len(text.encode("utf-8")) > limit:
            _fail("training_run_too_large")
        level = 0
        quoted = escaped = False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                level += 1
                if level > depth:
                    _fail()
            elif char in "]}":
                level -= 1
        result = json.loads(text, object_pairs_hook=pairs, parse_int=number,
                            parse_float=reject, parse_constant=reject)
        _guard(result, limit=limit, depth=depth)
        return result
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        _fail()


def _fields(value, fields):
    if type(value) is not dict or set(value) != set(fields) or any(type(k) is not str for k in value):
        _fail()


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        _fail()


def _uuid(value):
    if type(value) is not str or not _UUID.fullmatch(value):
        _fail()


def _sha(value):
    if type(value) is not str or not _SHA.fullmatch(value):
        _fail()


def _timestamp(value):
    if type(value) is not str or not _TIME.fullmatch(value):
        _fail()
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        _fail()


def _decimal(value, low, high):
    if type(value) is not str or not _DECIMAL.fullmatch(value) or not low <= int(value) <= high:
        _fail()


def _identity(value):
    _fields(value, ("platform", "device", "inode"))
    if type(value["platform"]) is not str or value["platform"] not in ("windows", "linux"):
        _fail()
    _decimal(value["device"], 0, 2 ** 128 - 1)
    _decimal(value["inode"], 1, 2 ** 128 - 1)


def _worker(value):
    if type(value) is not dict:
        _fail()
    platform = value.get("platform")
    if platform == "windows":
        _fields(value, ("platform", "pid", "creation_filetime"))
        _integer(value["pid"], 1, 2 ** 32 - 1)
        _decimal(value["creation_filetime"], 1, 2 ** 64 - 1)
    elif platform == "linux":
        _fields(value, ("platform", "pid", "boot_id", "start_ticks"))
        _integer(value["pid"], 1, 2 ** 31 - 1)
        if type(value["boot_id"]) is not str or not re.fullmatch(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value["boot_id"]):
            _fail()
        _decimal(value["start_ticks"], 1, 2 ** 64 - 1)
    else:
        _fail()


def _exit(value, platform=None):
    _fields(value, ("observed_at", "exit_code"))
    _timestamp(value["observed_at"])
    _integer(value["exit_code"], 0 if platform == "windows" else -(2 ** 31),
             2 ** 31 - 1 if platform == "linux" else 2 ** 32 - 1)


def _progress(value):
    if type(value) is dict and value.get("phase") == PROVIDER_KIND:
        return _provider_progress(value)
    _fields(value, ("phase", "completed", "total"))
    if value["phase"] != "contract_probe":
        _fail()
    _integer(value["completed"], 0, 1)
    _integer(value["total"], 1, 1)


def _outcome(state, result, error):
    if state == "SUCCEEDED":
        if type(result) is dict and result.get("kind") == PROVIDER_KIND:
            _fields(result, ("kind", "worker_protocol_version", "completed_epochs",
                             "request_sha256", "output_sha256"))
            _integer(result["worker_protocol_version"], 2, 2)
            _integer(result["completed_epochs"], 1, 500)
            _sha(result["request_sha256"])
            _sha(result["output_sha256"])
            if error is not None:
                _fail()
            return
        _fields(result, _RESULT)
        if result["kind"] != "contract_probe" or result["passed"] is not True:
            _fail()
        _integer(result["worker_protocol_version"], 1, 1)
        if error is not None:
            _fail()
    elif state in ("FAILED", "INTERRUPTED"):
        _fields(error, ("code",))
        allowed = FAILURE_CODES | PROVIDER_FAILURES if state == "FAILED" else INTERRUPTION_CODES
        if type(error["code"]) is not str or error["code"] not in allowed or result is not None:
            _fail()
    elif result is not None or error is not None:
        _fail()


@dataclass(frozen=True, slots=True)
class TrainingExecutorIdentity:
    def __init_subclass__(cls, **kwargs):
        raise TypeError("Run values cannot be subclassed.")

    def to_dict(self):
        if type(self) is not TrainingExecutorIdentity:
            _fail("executor_mismatch")
        return dict(_EXECUTOR)

    def to_json(self):
        return _canonical(self.to_dict()).decode("utf-8")


@dataclass(frozen=True, slots=True, init=False)
class TrainingRunProgress:
    completed: int

    def __init__(self, *, completed):
        _integer(completed, 0, 1)
        object.__setattr__(self, "completed", completed)

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Run values cannot be subclassed.")

    def to_dict(self):
        if type(self) is not TrainingRunProgress:
            _fail()
        _integer(self.completed, 0, 1)
        return {"phase": "contract_probe", "completed": self.completed, "total": 1}

    def to_json(self):
        return _canonical(self.to_dict()).decode("utf-8")


@dataclass(frozen=True, slots=True, init=False)
class TrainingRun:
    _encoded: bytes

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use the TrainingRun owner decoder or service.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Run values cannot be subclassed.")

    def to_dict(self):
        return _validated_wire(self)

    def to_json(self):
        validate_training_run_value(self)
        return self._encoded.decode("utf-8")

    @property
    def run_id(self):
        return self.to_dict()["run_id"]

    @property
    def plan_id(self):
        return self.to_dict()["plan"]["plan_id"]

    @property
    def state(self):
        return self.to_dict()["state"]

    @property
    def revision(self):
        return self.to_dict()["revision"]


def header_fields(value):
    return HEADER_FIELDS + tuple(field for field in ("evaluation", "submission", "submission_admission") if field in value)


def provider_total(value):
    evaluation = value.get("evaluation")
    if evaluation is None:
        return value["plan"]["training_config"]["epochs"]
    if evaluation["schema_version"] == 1:
        return 1
    from .evaluation import evaluation_members
    return 1 + len(evaluation_members(value)) * (2 if evaluation["pixel_mode"] == "per_class" else 1)


def _validate_run(value):
    _guard(value)
    if type(value) is not dict:
        _fail()
    _integer(value.get("schema_version"), 0, 2 ** 63 - 1)
    if value["schema_version"] != 1:
        _fail("unsupported_training_run_schema")
    _fields(value, header_fields(value) + PROJECTION_FIELDS)
    _validate_projection(value, *_validate_header(value))


def _validate_header(value):
    _integer(value.get("schema_version"), 0, 2 ** 63 - 1)
    if value["schema_version"] != 1:
        _fail("unsupported_training_run_schema")
    for field in ("run_id", "store_id"):
        _uuid(value[field])
    _sha(value["scope_id"])
    _timestamp(value["created_at"])
    try:
        _plan.training_plan_from_dict(value["plan"])
    except _plan.TrainingPlanError as exc:
        _fail("plan_binding_mismatch" if exc.code == "training_plan_digest_mismatch" else "invalid_training_run")
    provider = value["execution_kind"] == PROVIDER_KIND
    from .training_initialization import TENSOR, weight_parent

    from .training_continuation import continuation_of
    continuation = continuation_of(value["plan"])
    if continuation is not None and (not provider or continuation["project_scope"] != value["scope_id"]
            or continuation["source_store_id"] != value["store_id"] or continuation["source_run_id"] == value["run_id"]):
        _fail("plan_binding_mismatch")
    parent = weight_parent(value["plan"])
    if parent and parent["kind"] == TENSOR and (
            (parent["operation"] == "evaluate") != (value.get("evaluation", {}).get("schema_version") == 4)):
        _fail("plan_binding_mismatch")
    if parent is not None and (not provider or parent["project_scope"] != value["scope_id"]):
        _fail("plan_binding_mismatch")
    if "submission_admission" in value:
        from .training_submission_intent import validate_admission

        if "submission" not in value:
            _fail()
        validate_admission(value["submission_admission"])
    if "submission" in value:
        commitment = value["submission"]
        _fields(commitment, ("submission_id", "intent_sha256", "publication_id", "retry_of"))
        _uuid(commitment["submission_id"])
        _sha(commitment["intent_sha256"])
        _sha(commitment["publication_id"])
        if commitment["retry_of"] is not None:
            _uuid(commitment["retry_of"])
        if (not provider or commitment["retry_of"] == value["run_id"]
                or "evaluation" in value and commitment["retry_of"] is not None):
            _fail()
    if "evaluation" in value:
        from .evaluation import validate_intent
        validate_intent(value["evaluation"])
        intent = value["evaluation"]
        if (intent["schema_version"] == 4 and (parent is None or parent["kind"] != TENSOR
                or parent["operation"] != "evaluate" or parent["version_id"] != intent["intake_id"]
                or any(intent[key] != parent[key] for key in ("checkpoint_sha256", "checkpoint_bytes")))):
            _fail("plan_binding_mismatch")
        if (intent["schema_version"] != 4 and intent.get("ranking_version") == 1
                and (parent is None or parent["kind"] != TENSOR or parent["operation"] != "adapt"
                     or intent["dataset"] != "independent_test"
                     or intent["checkpoint_sha256"] == parent["checkpoint_sha256"])):
            _fail("plan_binding_mismatch")
        if intent.get("ranking_version")==1:
            from models.ultralytics.train.tensor_weights import graph_spec
            if (parent is None or parent["kind"]!=TENSOR
                    or (intent["pixel_mode"]=="per_class")!=(graph_spec(parent["model_digest"]).task=="segment")):
                _fail("plan_binding_mismatch")
        if not provider or intent.get("source_run_id") == value["run_id"]:
            _fail()
    expected_executor = (provider_executor(value["executor_identity"].get("request_sha256"))
                         if provider and type(value["executor_identity"]) is dict else _EXECUTOR)
    _fields(value["executor_identity"], expected_executor)
    if value["executor_identity"] != expected_executor or any(
            type(value["executor_identity"][key]) is not type(expected) for key, expected in expected_executor.items()):
        _fail("executor_mismatch")
    if value["execution_kind"] not in ("contract_probe", PROVIDER_KIND):
        _fail("unsupported_execution_kind")
    return provider, expected_executor, provider_total(value) if provider else None


def _validate_projection(value, provider, expected_executor, total):
    state = value["state"]
    if type(state) is not str or state not in STATES:
        _fail()
    for field in ("revision", "last_event_sequence"):
        _integer(value[field], 1, 65535)
    if value["revision"] != value["last_event_sequence"]:
        _fail()
    _timestamp(value["updated_at"])
    if value["updated_at"] < value["created_at"]:
        _fail()
    for field in ("started_at", "finished_at", "cancel_requested_at"):
        stamp = value[field]
        if stamp is not None:
            _timestamp(stamp)
            if not value["created_at"] <= stamp <= value["updated_at"]:
                _fail()
    if (state in TERMINAL) != (value["finished_at"] is not None):
        _fail()
    _progress(value["progress"])
    _outcome(state, value["result"], value["error"])
    if value["progress"]["phase"] != value["execution_kind"]:
        _fail()
    if provider and value["progress"]["total"] != total:
        _fail()
    if state == "SUCCEEDED":
        if value["result"]["kind"] != value["execution_kind"]:
            _fail()
        if provider and (value["result"]["request_sha256"] != expected_executor["request_sha256"]
                         or value["result"]["completed_epochs"] != value["progress"]["total"]):
            _fail()
    if not provider and value["error"] is not None and value["error"]["code"] in PROVIDER_FAILURES:
        _fail()
    launch = value["launch"]
    if launch is not None:
        _fields(launch, ("nonce", "controller_id", "claimed_at", "runtime_identity", "worker_identity",
                         "ready_at", "admitted_at", "process_exit") +
                tuple(key for key in ("recovery_checkpoint", "recovery_watch", "recovery_cessation")
                      if type(launch) is dict and key in launch))
        if "recovery_watch" in launch:
            from .training_interruption import admitted
            from .training_recovery_watch import validate_watch
            watch = launch["recovery_watch"]
            validate_watch(watch)
            _worker(launch["worker_identity"])
            if (not admitted(value)
                    or watch["controller_identity"]["platform"] != launch["worker_identity"]["platform"]):
                _fail()
        if "recovery_cessation" in launch:
            from .training_recovery_watch import watch_digest
            from .training_interruption import recovery_id
            proof = launch["recovery_cessation"]
            _fields(proof, ("watch_sha256", "recovery_sha256"))
            if (state != "INTERRUPTED" or value["error"] != {"code": "worker_lost"}
                    or launch["process_exit"] is not None or "recovery_watch" not in launch
                    or "recovery_checkpoint" not in launch or proof != {
                        "watch_sha256": watch_digest(value), "recovery_sha256": recovery_id(value)}):
                _fail()
        if "recovery_checkpoint" in launch:
            from .training_interruption import admitted, validate_fact
            fact = launch["recovery_checkpoint"]
            validate_fact(fact)
            if (not admitted(value) or launch["admitted_at"] is None
                    or fact["phase_epoch"] > value["progress"]["completed"]
                    or fact["phase_epoch"] >= total):
                _fail()
        _uuid(launch["nonce"])
        _uuid(launch["controller_id"])
        floor = value["created_at"]
        for field in ("claimed_at", "ready_at", "admitted_at"):
            stamp = launch[field]
            if stamp is not None:
                _timestamp(stamp)
                if not floor <= stamp <= value["updated_at"]:
                    _fail()
                floor = stamp
        if launch["claimed_at"] is None or launch["admitted_at"] != value["started_at"]:
            _fail()
        if launch["runtime_identity"] is not None:
            _identity(launch["runtime_identity"])
        if (launch["worker_identity"] is None) != (launch["ready_at"] is None):
            _fail()
        if launch["worker_identity"] is not None:
            _worker(launch["worker_identity"])
            if launch["runtime_identity"] is None or launch["runtime_identity"]["platform"] != launch["worker_identity"]["platform"]:
                _fail()
        if launch["admitted_at"] is not None and launch["ready_at"] is None:
            _fail()
        if launch["process_exit"] is not None:
            if launch["worker_identity"] is None:
                _fail()
            _exit(launch["process_exit"], launch["worker_identity"]["platform"])
            if not launch["ready_at"] <= launch["process_exit"]["observed_at"] <= value["updated_at"]:
                _fail()
        if provider and state == "SUCCEEDED":
            observed = launch["process_exit"]
            if (launch["admitted_at"] is None or observed is None or observed["exit_code"] != 0
                    or not launch["admitted_at"] <= observed["observed_at"] <= value["finished_at"]):
                _fail()
    elif value["started_at"] is not None or state not in ("CREATED", "CANCELLED"):
        _fail()
    if state == "CREATED" and (launch is not None or value["cancel_requested_at"] is not None):
        _fail()
    if state in ("STARTING", "RUNNING", "CANCEL_REQUESTED", "SUCCEEDED") and launch is None:
        _fail()
    if state == "STARTING" and value["started_at"] is not None:
        _fail()
    if state in ("RUNNING", "SUCCEEDED") and value["started_at"] is None:
        _fail()
    if state in ("CANCEL_REQUESTED", "CANCELLED") and value["cancel_requested_at"] is None:
        _fail()
    if state in ("CREATED", "STARTING", "RUNNING", "SUCCEEDED") and value["cancel_requested_at"] is not None:
        _fail()
    if value["progress"]["completed"] and value["started_at"] is None:
        _fail()
    if state == "SUCCEEDED" and value["progress"]["completed"] != value["progress"]["total"]:
        _fail()
    if value["finished_at"] is not None:
        for field in ("started_at", "cancel_requested_at"):
            if value[field] is not None and value[field] > value["finished_at"]:
                _fail()


def training_run_from_dict(value):
    _validate_run(value)
    return _make_run(value)


def _make_run(value):
    result = object.__new__(TrainingRun)
    object.__setattr__(result, "_encoded", _canonical(value))
    return result


def training_run_from_json(value):
    return training_run_from_dict(_decode(value))


def validate_training_run_value(value):
    _validated_wire(value)


def _validated_wire(value):
    if type(value) is not TrainingRun or type(getattr(value, "_encoded", None)) is not bytes:
        _fail()
    wire = _decode(value._encoded)
    _validate_run(wire)
    if _canonical(wire) != value._encoded:
        _fail()
    return wire


@dataclass(frozen=True, slots=True, init=False)
class TrainingRunEvent:
    _encoded: bytes

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use the event owner decoder.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Run values cannot be subclassed.")

    def to_dict(self):
        if type(self) is not TrainingRunEvent:
            _fail()
        return _event_from_dict(_decode(self._encoded, limit=16384))._wire()

    def _wire(self):
        return _decode(self._encoded, limit=16384)

    def to_json(self):
        return _canonical(self.to_dict()).decode("utf-8")


def _validate_event(value):
    _guard(value, limit=16384)
    _fields(value, _EVENT_FIELDS)
    _integer(value["schema_version"], 1, 1)
    _uuid(value["run_id"])
    _integer(value["sequence"], 1, 65535)
    _timestamp(value["timestamp"])
    kind = value["kind"]
    if type(kind) is not str or kind not in _PAYLOADS:
        _fail()
    payload = value["payload"]
    _guard(payload, limit=8192)
    _fields(payload, _PAYLOADS[kind])
    if kind == "created":
        _sha(payload["header_sha256"])
    elif kind == "launch_claimed":
        _uuid(payload["nonce"])
        _uuid(payload["controller_id"])
    elif kind == "runtime_registered":
        _identity(payload["runtime_identity"])
    elif kind == "worker_ready":
        _worker(payload["worker_identity"])
    elif kind == "progress_updated":
        _progress(payload["progress"])
    elif kind == "execution_terminal":
        if type(payload["state"]) is not str or payload["state"] not in TERMINAL:
            _fail()
        _outcome(payload["state"], payload["result"], payload["error"])
    elif kind == "process_exit_observed":
        _exit(payload["process_exit"])
    elif kind == "recovery_checkpoint_committed":
        from .training_interruption import validate_fact
        validate_fact(payload["recovery_checkpoint"])
    elif kind == "recovery_watch_registered":
        from .training_recovery_watch import validate_watch
        validate_watch(payload["watch"])
    elif kind == "recovery_cessation_observed":
        _sha(payload["watch_sha256"])
        _sha(payload["recovery_sha256"])


def _event_from_dict(value):
    _validate_event(value)
    result = object.__new__(TrainingRunEvent)
    object.__setattr__(result, "_encoded", _canonical(value))
    return result


def _header_hash(header):
    return hashlib.sha256(b"crack_to_label_training_run_header_v1\0" + _canonical(header)).hexdigest()


def _event_hash(event, previous):
    return hashlib.sha256(b"crack_to_label_training_run_event_v1\0" + bytes.fromhex(previous) + _canonical(event)).hexdigest()


def _projection_hash(projection, header_hash, event_hash):
    return hashlib.sha256(b"crack_to_label_training_run_projection_v1\0" + bytes.fromhex(header_hash)
                          + bytes.fromhex(event_hash) + _canonical(projection)).hexdigest()


def _initial_wire(header, total):
    progress = (ProviderProgress(0, total).to_dict()
                if header["execution_kind"] == PROVIDER_KIND else TrainingRunProgress(completed=0).to_dict())
    return {**header, "state": "CREATED", "revision": 1, "last_event_sequence": 1,
        "updated_at": header["created_at"], "started_at": None, "finished_at": None, "launch": None,
        "cancel_requested_at": None, "progress": progress, "result": None, "error": None}


def _initial(header):
    total = provider_total(header) if header["execution_kind"] == PROVIDER_KIND else None
    return training_run_from_dict(_initial_wire(header, total))


def _reduce(run, kind, payload, timestamp):
    """Apply one typed persisted fact without observing any external execution state."""
    value = run.to_dict()
    _event_from_dict({"schema_version": 1, "run_id": value["run_id"], "sequence": value["revision"],
                      "timestamp": timestamp, "kind": kind, "payload": payload})
    return training_run_from_dict(value) if _reduce_wire(value, kind, payload, timestamp) else run


def _reduce_wire(value, kind, payload, timestamp):
    """Apply a validated event to a privately owned wire; return whether it changed."""
    if timestamp < value["updated_at"]:
        _fail()
    state, launch = value["state"], value["launch"]
    if kind == "cancel_requested" and (state in TERMINAL or state == "CANCEL_REQUESTED"):
        return False
    if kind == "launch_claimed":
        if launch is not None and (launch["nonce"], launch["controller_id"]) == (payload["nonce"], payload["controller_id"]):
            return False
        if state != "CREATED":
            _fail("run_not_startable")
        value["state"] = "STARTING"
        value["launch"] = {**payload, "claimed_at": timestamp, "runtime_identity": None,
                           "worker_identity": None, "ready_at": None, "admitted_at": None, "process_exit": None}
    elif kind in ("runtime_registered", "worker_ready", "worker_admitted"):
        if launch is None:
            _fail("run_conflict")
        field = {"runtime_registered": "runtime_identity", "worker_ready": "worker_identity",
                 "worker_admitted": "admitted_at"}[kind]
        proposed = timestamp if kind == "worker_admitted" else payload[field]
        if launch[field] is not None:
            if kind == "worker_admitted" or launch[field] == proposed:
                return False
            _fail("run_conflict")
        if state != "STARTING":
            _fail("run_conflict")
        if kind == "worker_ready" and launch["runtime_identity"] is None:
            _fail("run_conflict")
        if kind == "worker_admitted" and launch["worker_identity"] is None:
            _fail("run_conflict")
        launch[field] = proposed
        if kind == "worker_ready":
            launch["ready_at"] = timestamp
        if kind == "worker_admitted":
            value["state"] = "RUNNING"
            value["started_at"] = timestamp
    elif kind == "cancel_requested":
        if state not in ("CREATED", "STARTING", "RUNNING"):
            _fail("run_conflict")
        value["cancel_requested_at"] = timestamp
        value["state"] = "CANCELLED" if state == "CREATED" else "CANCEL_REQUESTED"
        if state == "CREATED":
            value["finished_at"] = timestamp
    elif kind == "progress_updated":
        if (payload["progress"]["phase"] != value["execution_kind"]
                or payload["progress"]["total"] != value["progress"]["total"]):
            _fail("run_conflict")
        if value["progress"] == payload["progress"]:
            return False
        if state != "RUNNING" or payload["progress"]["completed"] < value["progress"]["completed"]:
            _fail("run_conflict")
        value["progress"] = payload["progress"]
    elif kind == "recovery_watch_registered":
        from .training_interruption import admitted
        if (not admitted(value) or state != "STARTING" or launch is None
                or launch["worker_identity"] is None or launch["admitted_at"] is not None
                or launch["process_exit"] is not None):
            _fail("run_conflict")
        if "recovery_watch" in launch:
            if launch["recovery_watch"] == payload["watch"]:
                return False
            _fail("run_conflict")
        launch["recovery_watch"] = payload["watch"]
    elif kind == "recovery_cessation_observed":
        from .training_interruption import admitted, recovery_id
        from .training_recovery_watch import watch_digest
        if launch is not None and launch.get("recovery_cessation") == payload:
            return False
        if (not admitted(value) or state not in ("RUNNING", "CANCEL_REQUESTED")
                or launch is None or launch["process_exit"] is not None
                or "recovery_watch" not in launch or "recovery_checkpoint" not in launch
                or payload != {"watch_sha256": watch_digest(value), "recovery_sha256": recovery_id(value)}):
            _fail("run_conflict")
        launch["recovery_cessation"] = payload
        value.update(state="INTERRUPTED", result=None, error={"code": "worker_lost"}, finished_at=timestamp)
    elif kind == "recovery_checkpoint_committed":
        from .training_interruption import admitted
        fact = payload["recovery_checkpoint"]
        if (state != "RUNNING" or not admitted(value) or launch is None
                or launch["process_exit"] is not None
                or fact["phase_epoch"] != value["progress"]["completed"]
                or fact["phase_epoch"] >= value["progress"]["total"]):
            _fail("run_conflict")
        previous = launch.get("recovery_checkpoint")
        if previous == fact:
            return False
        if previous is not None and fact["phase_epoch"] <= previous["phase_epoch"]:
            _fail("run_conflict")
        launch["recovery_checkpoint"] = fact
    elif kind == "execution_terminal":
        target = payload["state"]
        if state in TERMINAL:
            if all(value[key] == payload[key] for key in ("state", "result", "error")):
                return False
            _fail("run_conflict")
        if target == "SUCCEEDED":
            if state != "RUNNING" or value["progress"]["completed"] != value["progress"]["total"]:
                _fail("run_conflict")
            if value["execution_kind"] == PROVIDER_KIND:
                observed = launch["process_exit"]
                if observed is None or observed["exit_code"] != 0 or observed["observed_at"] < launch["admitted_at"]:
                    _fail("run_conflict")
        elif target == "CANCELLED":
            if state != "CANCEL_REQUESTED":
                _fail("run_conflict")
        elif state not in ("STARTING", "RUNNING", "CANCEL_REQUESTED"):
            _fail("run_conflict")
        value.update(payload)
        value["finished_at"] = timestamp
    elif kind == "process_exit_observed":
        if launch is None or launch["worker_identity"] is None or "recovery_cessation" in launch:
            _fail("run_conflict")
        proposed = payload["process_exit"]
        if launch["process_exit"] is not None:
            if launch["process_exit"] == proposed:
                return False
            _fail("run_conflict")
        if proposed["observed_at"] != timestamp:
            _fail()
        launch["process_exit"] = proposed
    else:
        _fail("run_conflict")
    if value["revision"] == 65535:
        _fail("run_conflict")
    value["revision"] += 1
    value["last_event_sequence"] += 1
    value["updated_at"] = timestamp
    return True


class _Replay:
    """Replay one immutable header with the same typed transition checks.

    Only this private replay owns the mutable wire. Every fact is decoded and
    checked, and every intermediate projection is validated, including the
    combined wire's original size/depth limits. No cross-read cache is used.
    """

    def __init__(self, header):
        self._valid = False
        self._header_budget, self._header_size = _guard(header)
        header = deepcopy(header)
        _fields(header, header_fields(header))
        self._context = _validate_header(header)
        self._value = _initial_wire(header, self._context[2])
        self._check_projection()
        self._valid = True

    def _check_projection(self):
        projection = {key: self._value[key] for key in PROJECTION_FIELDS}
        budget, size = _guard(projection)
        # Both dictionaries are nonempty and disjoint. Joining their root
        # objects removes two budget units and one serialized byte.
        if self._header_budget + budget - 2 > 2_097_152 or self._header_size + size - 1 > 2_097_152:
            _fail("training_run_too_large")
        _validate_projection(self._value, *self._context)

    def advance(self, event):
        if not self._valid:
            _fail("run_conflict")
        self._valid = False
        # Detach payloads from their caller; no mutable event or header can
        # change a previously validated state.
        _validate_event(event)
        event = deepcopy(event)
        if event["run_id"] != self._value["run_id"] or event["sequence"] != self._value["revision"] + 1:
            _fail("run_conflict")
        if not _reduce_wire(self._value, event["kind"], event["payload"], event["timestamp"]):
            _fail("run_conflict")
        self._check_projection()
        self._valid = True

    def finish(self):
        if not self._valid:
            _fail("run_conflict")
        return _make_run(self._value)

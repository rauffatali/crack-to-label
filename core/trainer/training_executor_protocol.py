"""Pure, bounded private protocol codecs; accepting a packet creates no run fact."""

from dataclasses import dataclass, field
import hashlib
import hmac
import secrets
import struct

from core.trainer import training_run as d


MAX_PAYLOAD = 4096
MAX_FRAMES = 8
MAX_TOTAL = 32768
DOMAIN = b"crack_to_label_training_executor_protocol_v1\0"
CONTROLLER = b"controller-to-worker\0"
WORKER = b"worker-to-controller\0"
_BINDINGS = ("store_id", "scope_id", "run_id", "launch_nonce", "controller_id")


def _bad():
    d._fail("worker_protocol_mismatch")


def _canonical(encoded, *, limit=MAX_PAYLOAD, depth=5):
    try:
        value = d._decode(encoded, limit=limit, depth=depth)
        if d._canonical(value) != encoded:
            _bad()
        return value
    except d.TrainingRunError:
        _bad()


def _bindings(value, version=1):
    d._integer(value["v"], version, version)
    for name in ("store_id", "run_id", "launch_nonce", "controller_id"):
        d._uuid(value[name])
    d._sha(value["scope_id"])


def pack(value):
    try:
        d._guard(value, limit=MAX_PAYLOAD, depth=5)
        encoded = d._canonical(value)
        _canonical(encoded)
        return struct.pack(">I", len(encoded)) + encoded
    except (d.TrainingRunError, ValueError, TypeError, OverflowError):
        _bad()


class FrameDecoder:
    """Buffers at most one length prefix and one bounded payload."""

    def __init__(self, *, provider=False):
        self._payload_limit = 65536 if provider else MAX_PAYLOAD
        self._frame_limit = 2048 if provider else MAX_FRAMES
        self._total_limit = 2097152 if provider else MAX_TOTAL
        self._depth_limit = 12 if provider else 5
        self._buffer = bytearray()
        self._length = None
        self._count = self._total = 0
        self._failed = False

    def feed(self, chunk):
        if self._failed or type(chunk) is not bytes:
            _bad()
        values = []
        view = memoryview(chunk)
        offset = 0
        try:
            while offset < len(view):
                target = 4 if self._length is None else self._length
                take = min(target - len(self._buffer), len(view) - offset)
                self._buffer.extend(view[offset:offset + take])
                offset += take
                if len(self._buffer) != target:
                    continue
                if self._length is None:
                    self._length = struct.unpack(">I", self._buffer)[0]
                    self._buffer.clear()
                    if (not 1 <= self._length <= self._payload_limit or self._count == self._frame_limit
                            or self._total + self._length > self._total_limit):
                        _bad()
                else:
                    values.append(_canonical(bytes(self._buffer), limit=self._payload_limit,
                                             depth=self._depth_limit))
                    self._count += 1
                    self._total += self._length
                    self._buffer.clear()
                    self._length = None
            return values
        except d.TrainingRunError:
            self._failed = True
            self._buffer.clear()
            raise

    def eof(self):
        if self._failed or self._buffer or self._length is not None:
            self._failed = True
            _bad()


@dataclass(frozen=True, slots=True, repr=False)
class Bootstrap:
    _encoded: bytes = field(repr=False)

    @classmethod
    def create(cls, *, store_id, scope_id, run_id, launch_nonce, controller_id,
               _random_bytes=secrets.token_bytes):
        key = _random_bytes(32)
        if type(key) is not bytes or len(key) != 32:
            _bad()
        return cls.decode(d._canonical({"v": 1, "store_id": store_id, "scope_id": scope_id,
            "run_id": run_id, "launch_nonce": launch_nonce, "controller_id": controller_id, "key": key.hex()}))

    @classmethod
    def decode(cls, encoded):
        try:
            if type(encoded) is not bytes:
                _bad()
            value = _canonical(encoded)
            d._fields(value, ("v", *_BINDINGS, "key"))
            _bindings(value)
            d._sha(value["key"])
            return cls(encoded)
        except (d.TrainingRunError, ValueError, TypeError, KeyError):
            _bad()

    def frame(self):
        return pack(_canonical(self._encoded))


class Protocol:
    """One ephemeral transcript, with independent directional sequence budgets."""

    payload_limit, frame_limit, total_limit, depth_limit = MAX_PAYLOAD, MAX_FRAMES, MAX_TOTAL, 5
    domain = DOMAIN

    def _decode(self, encoded):
        return _canonical(encoded, limit=self.payload_limit, depth=self.depth_limit)

    def _validate_bindings(self, value):
        _bindings(value)

    def __init__(self, bootstrap):
        if type(bootstrap) is not Bootstrap:
            _bad()
        value = _canonical(Bootstrap.decode(bootstrap._encoded)._encoded)
        self._key = bytes.fromhex(value.pop("key"))
        self._binding = value
        self._sequence = {CONTROLLER: 0, WORKER: 0}
        self._total = {CONTROLLER: 0, WORKER: 0}
        self._phase = "initial"
        self._admission = None

    def _next(self, direction, kind, payload):
        if direction not in self._sequence or type(kind) is not str:
            _bad()
        phase, admission = self._phase, self._admission
        if direction == CONTROLLER and kind == "cancel" and phase not in ("cancel", "stopped"):
            d._fields(payload, ())
            return "cancel", admission
        if direction == CONTROLLER and kind == "admit" and phase == "ready":
            d._fields(payload, ("admission_revision",))
            d._integer(payload["admission_revision"], 1, 65535)
            return "admit", payload["admission_revision"]
        if direction == WORKER:
            if kind == "ready" and phase == "initial":
                d._fields(payload, ("worker_identity",))
                d._worker(payload["worker_identity"])
                return "ready", admission
            if kind == "admitted_ack" and phase == "admit":
                d._fields(payload, ("admission_revision",))
                d._integer(payload["admission_revision"], 1, 65535)
                if payload["admission_revision"] == admission:
                    return "ack", admission
            if kind == "progress" and phase == "ack":
                d._fields(payload, ("completed",))
                d._integer(payload["completed"], 1, 1)
                return "progress", admission
            if kind == "result" and phase == "progress":
                d._fields(payload, ("passed",))
                if payload["passed"] is True:
                    return "result", admission
            if kind == "stopped" and phase == "cancel":
                d._fields(payload, ())
                return "stopped", admission
        _bad()

    def encode(self, direction, kind, payload):
        try:
            if direction not in self._sequence:
                _bad()
            value = {**self._binding, "seq": self._sequence[direction] + 1,
                     "kind": kind, "payload": payload}
            d._guard(value, limit=self.payload_limit, depth=self.depth_limit)
            value["mac"] = hmac.new(self._key, self.domain + direction + d._canonical(value), hashlib.sha256).hexdigest()
            encoded = d._canonical(value)
            self.accept(direction, encoded)
            return struct.pack(">I", len(encoded)) + encoded
        except (d.TrainingRunError, ValueError, TypeError, KeyError):
            _bad()

    def accept(self, direction, encoded):
        try:
            if direction not in self._sequence or type(encoded) is not bytes:
                _bad()
            value = self._decode(encoded)
            d._fields(value, ("v", *_BINDINGS, "seq", "kind", "payload", "mac"))
            self._validate_bindings(value)
            if any(value[name] != expected for name, expected in self._binding.items()):
                _bad()
            d._integer(value["seq"], 1, self.frame_limit)
            d._sha(value["mac"])
            if value["seq"] != self._sequence[direction] + 1 or self._total[direction] + len(encoded) > self.total_limit:
                _bad()
            body = {k: v for k, v in value.items() if k != "mac"}
            expected = hmac.new(self._key, self.domain + direction + d._canonical(body), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(value["mac"], expected):
                _bad()
            phase, admission = self._next(direction, value["kind"], value["payload"])
            self._phase, self._admission = phase, admission
            self._sequence[direction] += 1
            self._total[direction] += len(encoded)
            return value["payload"]
        except (d.TrainingRunError, ValueError, TypeError, KeyError):
            _bad()

    def eof(self):
        if self._phase not in ("result", "stopped"):
            _bad()


def _retained_output(execution):
    policy = execution.get("artifact_policy")
    from .training_workspace import RETAINED_POLICY_VERSIONS
    return (type(policy) is dict and type(policy.get("schema_version")) is int
            and policy["schema_version"] in RETAINED_POLICY_VERSIONS)


@dataclass(frozen=True, slots=True, repr=False)
class ProviderBootstrap:
    _encoded: bytes = field(repr=False)

    @classmethod
    def create(cls, *, request, store_id, scope_id, run_id, launch_nonce, controller_id,
               _random_bytes=secrets.token_bytes):
        key = _random_bytes(32)
        if type(key) is not bytes or len(key) != 32:
            _bad()
        return cls.decode(d._canonical({"v": 2, "store_id": store_id, "scope_id": scope_id,
            "run_id": run_id, "launch_nonce": launch_nonce, "controller_id": controller_id,
            "key": key.hex(), "request": request}))

    @classmethod
    def decode(cls, encoded):
        try:
            if type(encoded) is not bytes:
                _bad()
            value = _canonical(encoded, limit=65536, depth=12)
            d._fields(value, ("v", *_BINDINGS, "key", "request"))
            _bindings(value, 2)
            d._sha(value["key"])
            request = value["request"]
            from .training_trusted_local import is_trusted_local
            fields = ("request_sha256", "binding", "epochs", "duration_seconds", "workspace", "execution")
            if is_trusted_local(request.get("execution")):
                fields += ("trusted_stage",)
            d._fields(request, fields)
            d._sha(request["request_sha256"])
            d._integer(request["epochs"], 1, 500)
            if request["binding"] != {k: value[k] for k in _BINDINGS}:
                _bad()
            if type(request["execution"]) is not dict or type(request["workspace"]) is not dict:
                _bad()
            if is_trusted_local(request["execution"]):
                if not _retained_output(request["execution"]):
                    _bad()
                d._fields(request["trusted_stage"], ("path", "identity"))
                d._identity(request["trusted_stage"]["identity"])
                if type(request["trusted_stage"]["path"]) is not str:
                    _bad()
            duration_limit = 120
            if _retained_output(request["execution"]):
                from .training_capacity import (
                    PRODUCTION_RUNTIME_LIMIT_SECONDS, PRODUCTION_STAGING_INODES, production_envelope,
                )
                from .training_producer_staging import StagingIntent
                intent = StagingIntent.from_dict(request["execution"]["producer_staging"])
                envelope = production_envelope(request["execution"]["model"]["resource_name"])
                if (intent.capacity_bytes, intent.inode_limit) != (envelope.staging, PRODUCTION_STAGING_INODES):
                    _bad()
                duration_limit = PRODUCTION_RUNTIME_LIMIT_SECONDS
            d._integer(request["duration_seconds"], 1, duration_limit)
            return cls(encoded)
        except (d.TrainingRunError, ValueError, TypeError, KeyError):
            _bad()

    def request(self):
        return _canonical(self._encoded, limit=65536, depth=12)["request"]

    def frame(self):
        self.decode(self._encoded)
        return struct.pack(">I", len(self._encoded)) + self._encoded


class ProviderProtocol(Protocol):
    """Version two is domain-separated from every probe transcript."""

    payload_limit, frame_limit, total_limit, depth_limit = 65536, 2048, 2097152, 12
    domain = b"crack_to_label_provider_executor_protocol_v2\0"

    def __init__(self, bootstrap):
        if type(bootstrap) is not ProviderBootstrap:
            _bad()
        value = self._decode(ProviderBootstrap.decode(bootstrap._encoded)._encoded)
        self._key = bytes.fromhex(value.pop("key"))
        self.request = value.pop("request")
        self.retained_output = _retained_output(self.request["execution"])
        self._binding = value
        self._sequence = {CONTROLLER: 0, WORKER: 0}
        self._total = {CONTROLLER: 0, WORKER: 0}
        self._phase, self._admission, self._completed = "initial", None, 0
        self._output_sequence, self._output_pending = 0, None

    def _validate_bindings(self, value):
        _bindings(value, 2)

    def _next(self, direction, kind, payload):
        if self.retained_output and kind in ("output", "output_ack", "result"):
            _bad()
        if direction == WORKER and kind == "output" and self._phase == "ack" and self._output_pending is None:
            d._fields(payload, ("transaction", "operation", "value"))
            d._integer(payload["transaction"], self._output_sequence + 1, self._output_sequence + 1)
            if payload["operation"] not in ("begin", "chunk", "commit", "seal") or type(payload["value"]) is not dict:
                _bad()
            self._output_pending = payload["transaction"]
            return "ack", self._admission
        if direction == CONTROLLER and kind == "output_ack" and self._phase == "ack" and self._output_pending is not None:
            d._fields(payload, ("transaction", "output_sha256"))
            if payload["transaction"] != self._output_pending or type(payload["transaction"]) is not int:
                _bad()
            if payload["output_sha256"] is not None:
                d._sha(payload["output_sha256"])
            self._output_sequence, self._output_pending = self._output_pending, None
            return "ack", self._admission
        if direction == CONTROLLER and kind == "cancel":
            self._output_pending = None
        if self._output_pending is not None and kind != "cancel":
            _bad()
        if direction == WORKER and self._phase == "ack":
            if kind == "staged_result":
                d._fields(payload, ("completed_epochs", "request_sha256"))
                d._integer(payload["completed_epochs"], self.request["epochs"], self.request["epochs"])
                if (not self.retained_output or self._completed != self.request["epochs"]
                        or payload["request_sha256"] != self.request["request_sha256"]):
                    _bad()
                return "result", self._admission
            if kind == "heartbeat":
                d._fields(payload, ("completed",))
                d._integer(payload["completed"], self._completed, self._completed)
                return "ack", self._admission
            if kind == "progress":
                d._fields(payload, ("completed", "total"))
                d._integer(payload["completed"], self._completed + 1, self.request["epochs"])
                if payload["total"] != self.request["epochs"] or type(payload["total"]) is not int:
                    _bad()
                self._completed = payload["completed"]
                return "ack", self._admission
            if kind == "result":
                d._outcome("SUCCEEDED", payload, None)
                if (payload["kind"] != d.PROVIDER_KIND or self._completed != self.request["epochs"]
                        or payload["completed_epochs"] != self._completed
                        or payload["request_sha256"] != self.request["request_sha256"]):
                    _bad()
                return "result", self._admission
            if kind == "failed":
                d._fields(payload, ("code",))
                if type(payload["code"]) is not str or payload["code"] not in d.WORKER_PROVIDER_FAILURES:
                    _bad()
                return "failed", self._admission
        if direction == CONTROLLER and kind == "cancel" and self._phase in ("result", "failed"):
            _bad()
        if direction == WORKER and kind in ("progress", "heartbeat", "result", "staged_result", "failed"):
            _bad()
        return super()._next(direction, kind, payload)

    def eof(self):
        if self._phase not in ("result", "failed", "stopped"):
            _bad()

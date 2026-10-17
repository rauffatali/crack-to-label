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


def _canonical(encoded):
    try:
        value = d._decode(encoded, limit=MAX_PAYLOAD, depth=5)
        if d._canonical(value) != encoded:
            _bad()
        return value
    except d.TrainingRunError:
        _bad()


def _bindings(value):
    d._integer(value["v"], 1, 1)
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

    def __init__(self):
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
                    if (not 1 <= self._length <= MAX_PAYLOAD or self._count == MAX_FRAMES
                            or self._total + self._length > MAX_TOTAL):
                        _bad()
                else:
                    values.append(_canonical(bytes(self._buffer)))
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
            d._guard(value, limit=MAX_PAYLOAD, depth=5)
            value["mac"] = hmac.new(self._key, DOMAIN + direction + d._canonical(value), hashlib.sha256).hexdigest()
            encoded = d._canonical(value)
            self.accept(direction, encoded)
            return struct.pack(">I", len(encoded)) + encoded
        except (d.TrainingRunError, ValueError, TypeError, KeyError):
            _bad()

    def accept(self, direction, encoded):
        try:
            if direction not in self._sequence or type(encoded) is not bytes:
                _bad()
            value = _canonical(encoded)
            d._fields(value, ("v", *_BINDINGS, "seq", "kind", "payload", "mac"))
            _bindings(value)
            if any(value[name] != expected for name, expected in self._binding.items()):
                _bad()
            d._integer(value["seq"], 1, MAX_FRAMES)
            d._sha(value["mac"])
            if value["seq"] != self._sequence[direction] + 1 or self._total[direction] + len(encoded) > MAX_TOTAL:
                _bad()
            body = {k: v for k, v in value.items() if k != "mac"}
            expected = hmac.new(self._key, DOMAIN + direction + d._canonical(body), hashlib.sha256).hexdigest()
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

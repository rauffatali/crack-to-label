"""Semantic architecture target templates, independent of checkpoint content.

Provider namespaces own token meanings. This identity attests neither tensor
layout, class cardinality, checkpoint authenticity/compatibility nor executable
training support. A digest identifies declared semantics, not an implementation.
"""

from dataclasses import dataclass
import hashlib
import json
import re


TRAINING_MODEL_IDENTITY_SCHEMA_VERSION = 1
TRAINING_MODEL_IDENTITY_DOMAIN = "trainer_training_model_identity_v1"
_TOKENS = ("provider_id", "model_family", "model_scale", "architecture_head")
_FIELDS = ("schema_version", *_TOKENS, "model_id", "model_digest")
_TOKEN = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*")
_SHA = re.compile(r"[0-9a-f]{64}")
_MAX_INTEGER = 9_999_999_999
_MAX_JSON_BYTES = 4096
_MAX_JSON_DEPTH = 8
_MESSAGES = {
    "invalid_training_model_identity": "The training model identity is invalid.",
    "unsupported_training_model_schema": "The training model identity schema is unsupported.",
    "training_model_digest_mismatch": "The training model identity digest does not match.",
}


class TrainingModelIdentityError(ValueError):
    def __init__(self, code: str):
        super().__init__(_MESSAGES[code])
        self.code = code


def _invalid():
    raise TrainingModelIdentityError("invalid_training_model_identity") from None


def _validate_tokens(values):
    for value in values:
        if type(value) is not str or not 1 <= len(value) <= 64 or _TOKEN.fullmatch(value) is None:
            _invalid()


def _payload(schema_version, provider_id, model_family, model_scale, architecture_head):
    return {"domain": TRAINING_MODEL_IDENTITY_DOMAIN, "schema_version": schema_version,
            "provider_id": provider_id, "model_family": model_family,
            "model_scale": model_scale, "architecture_head": architecture_head}


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def _digest(payload):
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _validate(wire):
    schema = wire["schema_version"]
    if type(schema) is not int or not -_MAX_INTEGER <= schema <= _MAX_INTEGER:
        _invalid()
    _validate_tokens(wire[name] for name in _TOKENS)
    for name in ("model_id", "model_digest"):
        value = wire[name]
        if type(value) is not str or _SHA.fullmatch(value) is None:
            _invalid()
    if schema != TRAINING_MODEL_IDENTITY_SCHEMA_VERSION:
        raise TrainingModelIdentityError("unsupported_training_model_schema") from None
    payload = _payload(schema, *(wire[name] for name in _TOKENS))
    if wire["model_id"] != wire["model_digest"] or wire["model_digest"] != _digest(payload):
        raise TrainingModelIdentityError("training_model_digest_mismatch") from None
    return payload


def _stored_wire(value):
    if type(value) is not TrainingModelIdentity:
        _invalid()
    # Missing slots are invalid primitives, never semantic defaults.
    wire = {name: getattr(value, name, None) for name in _FIELDS}
    _validate(wire)
    return wire


@dataclass(frozen=True, slots=True)
class TrainingModelIdentity:
    schema_version: int
    provider_id: str
    model_family: str
    model_scale: str
    architecture_head: str
    model_id: str
    model_digest: str

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Training model identities cannot be subclassed.")

    def __post_init__(self):
        _stored_wire(self)

    def semantic_payload(self) -> dict:
        wire = _stored_wire(self)
        return _payload(wire["schema_version"], *(wire[name] for name in _TOKENS))

    def to_dict(self) -> dict:
        return _stored_wire(self)

    def to_json(self) -> str:
        return _canonical(_stored_wire(self))


def create_training_model_identity(*, provider_id, model_family, model_scale, architecture_head) -> TrainingModelIdentity:
    values = (provider_id, model_family, model_scale, architecture_head)
    _validate_tokens(values)
    schema = TRAINING_MODEL_IDENTITY_SCHEMA_VERSION
    digest = _digest(_payload(schema, *values))
    return TrainingModelIdentity(schema, *values, digest, digest)


def training_model_identity_from_dict(value) -> TrainingModelIdentity:
    if (type(value) is not dict or any(type(key) is not str for key in value)
            or value.keys() != frozenset(_FIELDS)):
        _invalid()
    return TrainingModelIdentity(**value)


def _json_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            _invalid()
        result[key] = value
    return result


def _json_integer(token):
    if len(token) - (1 if token.startswith("-") else 0) > 10:
        _invalid()
    return int(token)


def _reject_number(_):
    _invalid()


def _check_json_depth(text):
    depth = 0
    quoted = False
    escaped = False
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
        elif char in "{[":
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                _invalid()
        elif char in "}]":
            depth -= 1


def training_model_identity_from_json(value) -> TrainingModelIdentity:
    if type(value) not in (str, bytes) or len(value) > _MAX_JSON_BYTES:
        _invalid()
    try:
        if type(value) is bytes:
            value = value.decode("utf-8")
        elif len(value.encode("utf-8")) > _MAX_JSON_BYTES:
            _invalid()
    except (UnicodeDecodeError, UnicodeEncodeError):
        _invalid()
    if value.startswith("\ufeff"):
        _invalid()
    _check_json_depth(value)
    try:
        parsed = json.loads(value, object_pairs_hook=_json_pairs, parse_int=_json_integer,
                            parse_float=_reject_number, parse_constant=_reject_number)
    except (json.JSONDecodeError, RecursionError):
        _invalid()
    return training_model_identity_from_dict(parsed)

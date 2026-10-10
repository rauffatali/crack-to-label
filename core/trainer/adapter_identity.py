"""Inert, backend-owned nominal training adapter references.

The contract epoch versions the meaning of a logical reference, independently
of its wire schema. It is not a package version, implementation revision or ABI
proof. Semantic reinterpretation of a reference requires a new contract epoch.

An adapter name proves no task/model/family compatibility, framework installation,
available implementation, runtime capability, config validity, geometry
convertibility or training readiness. Names do not instantiate executable
adapters or define task semantics. Future TrainingPlan may bind the complete
wire value; a standalone digest would provide no implementation provenance.
"""

from dataclasses import dataclass
import json


TRAINING_ADAPTER_IDENTITY_SCHEMA_VERSION = 1
_SUPPORTED_PAIRS = frozenset((
    ("ultralytics-yolo-detection", 1),
    ("ultralytics-yolo-segmentation", 1),
))
_ADAPTER_IDS = frozenset(adapter_id for adapter_id, _ in _SUPPORTED_PAIRS)
_FIELDS = frozenset(("schema_version", "adapter_id", "adapter_contract_version"))
_MAX_JSON_BYTES = 4096
_MAX_INTEGER = 9_999_999_999
_MESSAGES = {
    "invalid_training_adapter_identity": "The training adapter identity is invalid.",
    "unsupported_training_adapter_schema": "The training adapter schema is unsupported.",
    "unsupported_training_adapter": "The training adapter is unsupported.",
    "unsupported_training_adapter_contract_version": "The training adapter contract version is unsupported.",
}


class TrainingAdapterIdentityError(ValueError):
    def __init__(self, code: str):
        super().__init__(_MESSAGES[code])
        self.code = code


def _invalid():
    raise TrainingAdapterIdentityError("invalid_training_adapter_identity") from None


def _validate(schema_version, adapter_id, adapter_contract_version):
    # Shape and primitive errors take precedence over unsupported values.
    for value in (schema_version, adapter_contract_version):
        if type(value) is not int or not -_MAX_INTEGER <= value <= _MAX_INTEGER:
            _invalid()
    if type(adapter_id) is not str or len(adapter_id) > 64:
        _invalid()
    try:
        adapter_id.encode("utf-8")
    except UnicodeEncodeError:
        _invalid()
    if schema_version != TRAINING_ADAPTER_IDENTITY_SCHEMA_VERSION:
        raise TrainingAdapterIdentityError("unsupported_training_adapter_schema")
    if adapter_id not in _ADAPTER_IDS:
        raise TrainingAdapterIdentityError("unsupported_training_adapter")
    if (adapter_id, adapter_contract_version) not in _SUPPORTED_PAIRS:
        raise TrainingAdapterIdentityError("unsupported_training_adapter_contract_version")


@dataclass(frozen=True, slots=True)
class TrainingAdapterIdentity:
    schema_version: int
    adapter_id: str
    adapter_contract_version: int

    def __post_init__(self):
        _validate(self.schema_version, self.adapter_id, self.adapter_contract_version)

    def to_dict(self):
        return {"schema_version": self.schema_version, "adapter_id": self.adapter_id,
                "adapter_contract_version": self.adapter_contract_version}

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":"))


def create_training_adapter_identity(adapter_id, *, adapter_contract_version=1):
    return TrainingAdapterIdentity(TRAINING_ADAPTER_IDENTITY_SCHEMA_VERSION,
                                   adapter_id, adapter_contract_version)


def training_adapter_identity_from_dict(value):
    if type(value) is not dict or any(type(key) is not str for key in value) or value.keys() != _FIELDS:
        _invalid()
    return TrainingAdapterIdentity(value["schema_version"], value["adapter_id"],
                                   value["adapter_contract_version"])


def _json_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            _invalid()
        result[key] = value
    return result


def _json_integer(token):
    if len(token.lstrip("-+")) > 10:
        _invalid()
    return int(token)


def _reject_number(_):
    # Neither nonfinite constants nor floating-point tokens are wire primitives.
    _invalid()


def training_adapter_identity_from_json(value):
    if type(value) is not str and type(value) is not bytes:
        _invalid()
    if len(value) > _MAX_JSON_BYTES:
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
    try:
        parsed = json.loads(value, object_pairs_hook=_json_pairs,
                            parse_int=_json_integer, parse_float=_reject_number,
                            parse_constant=_reject_number)
    except (json.JSONDecodeError, RecursionError):
        _invalid()
    return training_adapter_identity_from_dict(parsed)

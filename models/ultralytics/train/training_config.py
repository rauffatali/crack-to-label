"""Immutable, explicit Ultralytics YOLO training intent, owned by an adapter.

Epochs are an upper budget, batch size a requested sample count, and the seed
training RNG intent. No defaults or framework recipe are implied. This value
owns no model/task compatibility, split, conversion, resources, runtime
capability or training readiness. Schema revisions own field meanings/bounds.
The current CPU execution policies disable framework early stopping and require
all budgeted epochs for a successful publication. An interrupted or otherwise
incomplete run does not publish as successful.

NO STANDALONE DIGEST JUSTIFIED: future TrainingPlan binds the whole canonical
value. This transient contract has no persistence or implementation provenance.
"""

from dataclasses import dataclass
import json

from core.trainer import adapter_identity as _adapter_identity


ULTRALYTICS_YOLO_TRAINING_CONFIG_SCHEMA_VERSION = 1
_OWNERS = frozenset((
    ("ultralytics-yolo-detection", 1),
    ("ultralytics-yolo-segmentation", 1),
))
_FIELDS = frozenset(("schema_version", "adapter_identity", "epochs", "batch_size", "training_seed"))
_MAX_INTEGER = 9_999_999_999
_MAX_JSON_BYTES = 4096
_MAX_JSON_DEPTH = 8
_MESSAGES = {
    "invalid_training_config": "The training configuration is invalid.",
    "unsupported_training_config_schema": "The training configuration schema is unsupported.",
    "unsupported_training_config_adapter": "The training configuration adapter is unsupported.",
    "unsupported_training_config_adapter_contract_version": "The training configuration adapter contract version is unsupported.",
    "unsupported_training_config_value": "The training configuration value is unsupported.",
}
_CHILD_CODES = {
    "invalid_training_adapter_identity": "invalid_training_config",
    "unsupported_training_adapter_schema": "unsupported_training_config_schema",
    "unsupported_training_adapter": "unsupported_training_config_adapter",
    "unsupported_training_adapter_contract_version": "unsupported_training_config_adapter_contract_version",
}


class UltralyticsYoloTrainingConfigError(ValueError):
    def __init__(self, code: str):
        super().__init__(_MESSAGES[code])
        self.code = code


def _invalid():
    raise UltralyticsYoloTrainingConfigError("invalid_training_config") from None


def _envelope(schema_version, adapter, epochs, batch_size, training_seed, adapter_type):
    for value in (schema_version, epochs, batch_size, training_seed):
        if type(value) is not int or not -_MAX_INTEGER <= value <= _MAX_INTEGER:
            _invalid()
    if type(adapter) is not adapter_type:
        _invalid()
    if schema_version != ULTRALYTICS_YOLO_TRAINING_CONFIG_SCHEMA_VERSION:
        raise UltralyticsYoloTrainingConfigError("unsupported_training_config_schema") from None


def _decode_adapter(wire):
    try:
        adapter = _adapter_identity.training_adapter_identity_from_dict(wire)
    except _adapter_identity.TrainingAdapterIdentityError as error:
        if error.code not in _CHILD_CODES:
            raise
        raise UltralyticsYoloTrainingConfigError(_CHILD_CODES[error.code]) from None
    if (adapter.adapter_id, adapter.adapter_contract_version) not in _OWNERS:
        raise UltralyticsYoloTrainingConfigError("unsupported_training_config_adapter") from None
    return adapter


@dataclass(frozen=True, slots=True)
class UltralyticsYoloTrainingConfig:
    schema_version: int
    adapter_identity: _adapter_identity.TrainingAdapterIdentity
    epochs: int
    batch_size: int
    training_seed: int

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Training configurations cannot be subclassed.")

    def __post_init__(self):
        _envelope(self.schema_version, self.adapter_identity, self.epochs,
                  self.batch_size, self.training_seed, _adapter_identity.TrainingAdapterIdentity)
        # Missing slots become invalid wire primitives, never semantic defaults.
        adapter = _decode_adapter({
            "schema_version": getattr(self.adapter_identity, "schema_version", None),
            "adapter_id": getattr(self.adapter_identity, "adapter_id", None),
            "adapter_contract_version": getattr(self.adapter_identity, "adapter_contract_version", None),
        })
        if not (1 <= self.epochs <= 500 and 1 <= self.batch_size <= 64
                and 0 <= self.training_seed <= 2_147_483_647):
            raise UltralyticsYoloTrainingConfigError("unsupported_training_config_value") from None
        object.__setattr__(self, "adapter_identity", adapter)

    def to_dict(self):
        if type(self) is not UltralyticsYoloTrainingConfig:
            _invalid()
        return {"schema_version": self.schema_version,
                "adapter_identity": self.adapter_identity.to_dict(),
                "epochs": self.epochs, "batch_size": self.batch_size,
                "training_seed": self.training_seed}

    def to_json(self):
        if type(self) is not UltralyticsYoloTrainingConfig:
            _invalid()
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":"))


def create_ultralytics_yolo_training_config(adapter_identity, *, epochs, batch_size, training_seed):
    return UltralyticsYoloTrainingConfig(ULTRALYTICS_YOLO_TRAINING_CONFIG_SCHEMA_VERSION,
                                       adapter_identity, epochs, batch_size, training_seed)


def ultralytics_yolo_training_config_from_dict(value):
    if (type(value) is not dict or len(value) != 5
            or any(type(key) is not str for key in value) or value.keys() != _FIELDS):
        _invalid()
    _envelope(value["schema_version"], value["adapter_identity"], value["epochs"],
              value["batch_size"], value["training_seed"], dict)
    adapter = _decode_adapter(value["adapter_identity"])
    return UltralyticsYoloTrainingConfig(value["schema_version"], adapter,
                                       value["epochs"], value["batch_size"], value["training_seed"])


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


def ultralytics_yolo_training_config_from_json(value):
    if type(value) is not str and type(value) is not bytes:
        _invalid()
    if len(value) > _MAX_JSON_BYTES:
        _invalid()
    try:
        if type(value) is bytes:
            value = value.decode("utf-8")
        elif len(value.encode("utf-8")) > _MAX_JSON_BYTES:
            _invalid()
    except (UnicodeEncodeError, UnicodeDecodeError):
        _invalid()
    if value.startswith("\ufeff"):
        _invalid()
    _check_json_depth(value)
    try:
        parsed = json.loads(value, object_pairs_hook=_json_pairs,
                            parse_int=_json_integer, parse_float=_reject_number,
                            parse_constant=_reject_number)
    except (json.JSONDecodeError, RecursionError):
        _invalid()
    return ultralytics_yolo_training_config_from_dict(parsed)

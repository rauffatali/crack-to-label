"""Canonical training intent; value validity does not attest data freshness or execution."""

from dataclasses import dataclass
import hashlib
import json
from json.encoder import encode_basestring
import re
from types import MappingProxyType

from core.trainer import dataset_split_plan as _split
from core.trainer import checkpoint_identity as _checkpoint
from core.trainer import model_identity as _model
from core.trainer import task_identity as _task
from core.trainer import adapter_identity as _adapter
from core.trainer import geometry_policy as _geometry
from models.ultralytics.train import training_config as _config
from models.ultralytics.train import model_support as _provider


TRAINING_PLAN_SCHEMA_VERSION = 1
TRAINING_PLAN_DOMAIN = "trainer_training_plan_v1"
__all__ = ["TrainingPlan", "TrainingPlanError", "training_plan_from_dict",
           "training_plan_from_json", "validate_training_plan_value"]
_MAX_BYTES = 1_048_576
_MAX_DEPTH = 8
_INTEGER_LIMIT = 10 ** 20
_MAX_MEMBERS = _MAX_BYTES // 67
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_INTENT_FIELDS = ("schema_version", "snapshot_id", "split_plan", "checkpoint_identity",
                  "model_identity", "task_identity", "adapter_identity", "training_config",
                  "geometry_policy")
_FIELDS = (*_INTENT_FIELDS, "plan_id", "plan_digest")
_OPTIONAL_INTENT = ("initialization", "research_settings")
_MESSAGES = MappingProxyType({
    "invalid_training_plan": "The training plan is invalid.",
    "unsupported_training_plan_schema": "The training plan schema is unsupported.",
    "training_plan_too_large": "The training plan exceeds the v1 wire limits.",
    "invalid_training_plan_split": "The training split plan is invalid.",
    "invalid_training_plan_checkpoint": "The training checkpoint content identity is invalid.",
    "invalid_training_plan_initialization": "The training initialization commitment is invalid.",
    "invalid_training_plan_research_settings": "The requested training settings are invalid.",
    "invalid_training_plan_model": "The training semantic model identity is invalid.",
    "invalid_training_plan_task": "The training task identity is invalid.",
    "invalid_training_plan_adapter": "The training adapter identity is invalid.",
    "invalid_training_plan_config": "The training configuration is invalid.",
    "invalid_training_plan_geometry_policy": "The training geometry policy is invalid.",
    "unsupported_training_plan_target": "The training model target is not recognized.",
    "training_plan_target_mismatch": "The training target authorities are incompatible.",
    "training_plan_digest_mismatch": "The training plan digest does not match.",
    "training_plan_locator_invalid": "The snapshot locator is invalid.",
    "training_plan_snapshot_not_found": "The training snapshot does not exist.",
    "training_plan_snapshot_invalid": "The training snapshot could not be freshly verified.",
    "training_plan_snapshot_mismatch": "The plan and snapshot bindings disagree.",
    "training_plan_split_mismatch": "The split plan is inconsistent with the freshly verified snapshot.",
})
_OWNERS = (
    ("split_plan", _split.DatasetSplitPlan, _split.dataset_split_plan_from_dict,
     _split.DatasetSplitPlanError, "invalid_training_plan_split",
     ("schema_version", "split_plan_id", "split_plan_digest", "snapshot_id", "spec_digest",
      "class_map_digest", "split_policy", "train_member_ids", "validation_member_ids")),
    ("checkpoint_identity", _checkpoint.ManagedCheckpointContentIdentity,
     _checkpoint.checkpoint_identity_from_dict, _checkpoint.CheckpointIdentityError,
     "invalid_training_plan_checkpoint", ("schema_version", "artifact_kind", "byte_count", "sha256",
                                           "checkpoint_content_id", "checkpoint_content_digest")),
    ("model_identity", _model.TrainingModelIdentity, _model.training_model_identity_from_dict,
     _model.TrainingModelIdentityError, "invalid_training_plan_model",
     ("schema_version", "provider_id", "model_family", "model_scale", "architecture_head", "model_id", "model_digest")),
    ("task_identity", _task.TrainingTaskIdentity, _task.training_task_identity_from_dict,
     _task.TrainingTaskIdentityError, "invalid_training_plan_task",
     ("schema_version", "task_kind", "task_id", "task_digest")),
    ("adapter_identity", _adapter.TrainingAdapterIdentity, _adapter.training_adapter_identity_from_dict,
     _adapter.TrainingAdapterIdentityError, "invalid_training_plan_adapter",
     ("schema_version", "adapter_id", "adapter_contract_version")),
    ("training_config", _config.UltralyticsYoloTrainingConfig,
     _config.ultralytics_yolo_training_config_from_dict, _config.UltralyticsYoloTrainingConfigError,
     "invalid_training_plan_config", ("schema_version", "adapter_identity", "epochs", "batch_size", "training_seed")),
    ("geometry_policy", _geometry.TrainingGeometryPolicy, _geometry.training_geometry_policy_from_dict,
     _geometry.TrainingGeometryPolicyError, "invalid_training_plan_geometry_policy",
     ("schema_version", "policy_kind")),
)


class TrainingPlanError(ValueError):
    def __init__(self, code):
        super().__init__(_MESSAGES[code])
        self.code = code


def _fail(code="invalid_training_plan"):
    raise TrainingPlanError(code) from None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _wire_guard(value):
    """Bound traversal and canonical output before owner hashing or integer conversion."""
    size = 0

    def add(count):
        nonlocal size
        size += count
        if size > _MAX_BYTES:
            _fail("training_plan_too_large")

    def visit(item, depth, path=()):
        if type(item) is dict or type(item) is list:
            if depth > _MAX_DEPTH or len(item) > _MAX_BYTES:
                _fail("training_plan_too_large")
            add(2 + max(0, len(item) - 1))
            if type(item) is dict:
                for key, child in item.items():
                    if type(key) is not str:
                        _fail()
                    visit(key, depth)
                    add(1)
                    visit(child, depth + 1, (*path,key))
            else:
                for child in item:
                    visit(child, depth + 1, (*path,None))
        elif type(item) is str:
            if len(item) > _MAX_BYTES:
                _fail("training_plan_too_large")
            try:
                add(len(encode_basestring(item).encode("utf-8")))
            except UnicodeError:
                _fail()
        elif type(item) is bool and path==("research_settings","amp"):
            # Only the versioned precision field admits a boolean. Its owner
            # validates exact settings keys and schema after this bound check.
            add(4 if item else 5)
        elif type(item) is int:
            if abs(item) >= _INTEGER_LIMIT:
                _fail("training_plan_too_large")
            add(len(str(item)))
        else:
            _fail()

    visit(value, 1)


def _membership_guard(value):
    if type(value) is dict:
        train = value.get("train_member_ids")
        validation = value.get("validation_member_ids")
        if sum(len(members) for members in (train, validation) if type(members) in (list, tuple)) > _MAX_MEMBERS:
            _fail("training_plan_too_large")


def _nominal_resource_guard(value):
    """Scan stored authorities before malformed fields can prevent reconstruction."""
    size = 0
    authorities = tuple((cls, names) for _, cls, _, _, _, names in _OWNERS) + (
        (_split.AutomaticSplitPolicy, ("algorithm_version", "seed", "validation_percent")),
        (_split.ExplicitSplitPolicy, ("policy_version",)),
    )

    def add(count):
        nonlocal size
        size += count
        if size > _MAX_BYTES:
            _fail("training_plan_too_large")

    def visit(item, depth):
        cls = type(item)
        names = next((names for authority, names in authorities if cls is authority), None)
        if names is not None:
            children = {name: getattr(item, name, None) for name in names}
            if cls is _split.AutomaticSplitPolicy:
                children["kind"] = "automatic"
            elif cls is _split.ExplicitSplitPolicy:
                children["kind"] = "explicit"
            visit(children, depth)
        elif cls is dict or cls is list or cls is tuple:
            if depth > _MAX_DEPTH or len(item) > _MAX_BYTES:
                _fail("training_plan_too_large")
            add(2 + max(0, len(item) - 1))
            if cls is dict:
                for key, child in item.items():
                    visit(key, depth)
                    add(1)
                    visit(child, depth + 1)
            else:
                for child in item:
                    visit(child, depth + 1)
        elif cls is str:
            if len(item) > _MAX_BYTES:
                _fail("training_plan_too_large")
            try:
                add(len(encode_basestring(item).encode("utf-8")))
            except UnicodeError:
                pass
        elif cls is int:
            if abs(item) >= _INTEGER_LIMIT:
                _fail("training_plan_too_large")
            add(len(str(item)))
        # Primitive and nominal validity remain the responsibility of ordered owners.

    visit(value, 1)


def _guard_memberships(value):
    """Pass only exact built-in membership containers to the count guard."""
    if type(value) is dict:
        if len(value) > _MAX_BYTES:
            _fail("training_plan_too_large")
        _membership_guard({name: members for name, members in value.items()
                           if type(name) is str and name in ("train_member_ids", "validation_member_ids")
                           and (type(members) is list or type(members) is tuple)})


def _extract(value, cls, names, code):
    if type(value) is not cls:
        _fail(code)
    wire = {name: getattr(value, name, None) for name in names}
    if cls is _split.DatasetSplitPlan:
        _guard_memberships(wire)
        policy = wire["split_policy"]
        if type(policy) is _split.AutomaticSplitPolicy:
            wire["split_policy"] = {"kind": "automatic", **{
                name: getattr(policy, name, None) for name in ("algorithm_version", "seed", "validation_percent")}}
        elif type(policy) is _split.ExplicitSplitPolicy:
            wire["split_policy"] = {"kind": "explicit", "policy_version": getattr(policy, "policy_version", None)}
        else:
            _fail(code)
        for name in ("train_member_ids", "validation_member_ids"):
            if type(wire[name]) is not tuple:
                _fail(code)
            wire[name] = list(wire[name])
    elif cls is _config.UltralyticsYoloTrainingConfig:
        wire["adapter_identity"] = _extract(wire["adapter_identity"], _adapter.TrainingAdapterIdentity,
                                           ("schema_version", "adapter_id", "adapter_contract_version"), code)
    return wire


def _validate_intent(value, *, nominal=False):
    if type(value) is not dict or any(type(k) is not str for k in value):
        _fail()
    extra = {key: value[key] for key in _OPTIONAL_INTENT if key in value}
    if set(value) != {*_INTENT_FIELDS, *extra}:
        _fail()
    # Resource checks precede schema and ordered owner failures.
    children, invalid = {}, {}
    if nominal:
        _nominal_resource_guard({**value, "plan_id": "0" * 64, "plan_digest": "0" * 64})
        for name, cls, _, _, code, names in _OWNERS:
            try:
                children[name] = _extract(value[name], cls, names, code)
                _wire_guard(children[name])
            except TrainingPlanError as exc:
                if exc.code == "training_plan_too_large":
                    raise
                invalid[name] = code
                children[name] = {}
        _wire_guard({"schema_version": value["schema_version"], "snapshot_id": value["snapshot_id"],
                     **children, **extra,
                     "plan_id": "0" * 64, "plan_digest": "0" * 64})
    else:
        _guard_memberships(value["split_plan"])
        _wire_guard({**value, "plan_id": "0" * 64, "plan_digest": "0" * 64})
    schema, snapshot_id = value["schema_version"], value["snapshot_id"]
    if type(schema) is not int or type(snapshot_id) is not str or not _SHA.fullmatch(snapshot_id):
        _fail()
    if abs(schema) >= _INTEGER_LIMIT:
        _fail("training_plan_too_large")
    if schema != TRAINING_PLAN_SCHEMA_VERSION:
        _fail("unsupported_training_plan_schema")
    owned, wire = {}, {"schema_version": schema, "snapshot_id": snapshot_id}
    for name, cls, decode, error, code, names in _OWNERS:
        if name in invalid:
            _fail(invalid[name])
        child = children[name] if nominal else value[name]
        if name == "split_plan":
            _guard_memberships(child)
        try:
            _wire_guard(child)
        except TrainingPlanError as exc:
            if exc.code == "training_plan_too_large":
                raise
            _fail(code)
        try:
            owned[name] = decode(child)
        except error:
            _fail(code)
        # Only reconstructed owner values may supply their wire exporters.
        wire[name] = owned[name].to_dict()
    _wire_guard({**wire, "plan_id": "0" * 64, "plan_digest": "0" * 64})
    if owned["split_plan"].snapshot_id != snapshot_id:
        _fail("training_plan_snapshot_mismatch")
    try:
        _geometry.validate_training_geometry_policy_task(owned["geometry_policy"], owned["task_identity"])
    except _geometry.TrainingGeometryPolicyError:
        _fail("training_plan_target_mismatch")
    try:
        _provider.validate_ultralytics_model_binding(owned["model_identity"],
            task_identity=owned["task_identity"], adapter_identity=owned["adapter_identity"],
            training_config=owned["training_config"])
    except _provider.UltralyticsModelSupportError as exc:
        _fail("unsupported_training_plan_target" if exc.code == "unrecognized_ultralytics_model_target"
              else "training_plan_target_mismatch")
    if "initialization" in value:
        from .training_initialization import validate

        try:
            validate(value["initialization"], wire)
        except ValueError:
            _fail("invalid_training_plan_initialization")
        wire["initialization"] = value["initialization"]
    if "research_settings" in value:
        from .training_research_settings import validate

        try:
            validate(value["research_settings"])
        except ValueError:
            _fail("invalid_training_plan_research_settings")
        wire["research_settings"] = value["research_settings"]
    return owned, wire


def _identity(wire):
    return {"domain": TRAINING_PLAN_DOMAIN, **wire}


def _digest(wire):
    return hashlib.sha256(_canonical(_identity(wire)).encode("utf-8")).hexdigest()


def _make(owned, wire):
    digest = _digest(wire)
    value = object.__new__(TrainingPlan)
    for name, item in {**owned, "schema_version": wire["schema_version"],
                       "snapshot_id": wire["snapshot_id"], "plan_id": digest, "plan_digest": digest}.items():
        object.__setattr__(value, name, item)
    for key in _OPTIONAL_INTENT:
        object.__setattr__(value, f"_{key}_json", _canonical(wire[key]) if key in wire else None)
    return value


def _validated_value(value):
    if type(value) is not TrainingPlan:
        _fail()
    _nominal_resource_guard({name: getattr(value, name, None) for name in _FIELDS})
    intent = {name: getattr(value, name, None) for name in _INTENT_FIELDS}
    for key in _OPTIONAL_INTENT:
        encoded = getattr(value, f"_{key}_json", None)
        if encoded is None:
            continue
        if type(encoded) is not str or len(encoded) > 4096:
            _fail(f"invalid_training_plan_{key}")
        try:
            intent[key] = json.loads(encoded, object_pairs_hook=_json_pairs)
        except (ValueError, RecursionError):
            _fail(f"invalid_training_plan_{key}")
    owned, wire = _validate_intent(intent, nominal=True)
    _check_digest(wire, getattr(value, "plan_id", None), getattr(value, "plan_digest", None))
    return owned, wire


def _check_digest(wire, plan_id, plan_digest):
    if (type(plan_id) is not str or type(plan_digest) is not str or not _SHA.fullmatch(plan_id)
            or not _SHA.fullmatch(plan_digest) or plan_id != plan_digest or plan_digest != _digest(wire)):
        _fail("training_plan_digest_mismatch")


@dataclass(frozen=True, slots=True, init=False)
class TrainingPlan:
    schema_version: int
    snapshot_id: str
    split_plan: _split.DatasetSplitPlan
    checkpoint_identity: _checkpoint.ManagedCheckpointContentIdentity
    model_identity: _model.TrainingModelIdentity
    task_identity: _task.TrainingTaskIdentity
    adapter_identity: _adapter.TrainingAdapterIdentity
    training_config: _config.UltralyticsYoloTrainingConfig
    geometry_policy: _geometry.TrainingGeometryPolicy
    plan_id: str
    plan_digest: str
    _initialization_json: str | None
    _research_settings_json: str | None

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use the training plan owner factories.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Training plans cannot be subclassed.")

    def to_dict(self):
        _, wire = _validated_value(self)
        return {**wire, "plan_id": self.plan_id, "plan_digest": self.plan_digest}

    def to_json(self):
        return _canonical(TrainingPlan.to_dict(self))

    def semantic_payload(self):
        _, wire = _validated_value(self)
        return _identity(wire)


def validate_training_plan_value(plan):
    _validated_value(plan)


def training_plan_from_dict(value):
    fields = (*_FIELDS, *(key for key in _OPTIONAL_INTENT if type(value) is dict and key in value))
    if type(value) is not dict or any(type(k) is not str for k in value) or set(value) != set(fields):
        _fail()
    _guard_memberships(value["split_plan"])
    _wire_guard(value)
    owned, wire = _validate_intent({name: value[name] for name in fields if name not in ("plan_id", "plan_digest")})
    _check_digest(wire, value["plan_id"], value["plan_digest"])
    return _make(owned, wire)


def _json_pairs(items):
    value = {}
    for key, child in items:
        if key in value:
            _fail()
        value[key] = child
    return value


def _json_integer(token):
    if len(token.lstrip("-")) > 20:
        _fail("training_plan_too_large")
    return int(token)


def _reject_number(_):
    _fail()


def _json_depth(text):
    depth = 0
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
            depth += 1
            if depth > _MAX_DEPTH:
                _fail("training_plan_too_large")
        elif char in "]}":
            depth -= 1


def training_plan_from_json(value):
    value_type = type(value)
    if value_type is not str and value_type is not bytes:
        _fail("invalid_training_plan")
    if len(value) > _MAX_BYTES:
        _fail("training_plan_too_large")
    try:
        text = value.decode("utf-8") if type(value) is bytes else value
        if len(text.encode("utf-8")) > _MAX_BYTES:
            _fail("training_plan_too_large")
    except UnicodeError:
        _fail()
    if text.startswith("\ufeff"):
        _fail()
    _json_depth(text)
    try:
        wire = json.loads(text, object_pairs_hook=_json_pairs, parse_int=_json_integer,
                          parse_float=_reject_number, parse_constant=_reject_number)
    except (json.JSONDecodeError, RecursionError):
        _fail()
    return training_plan_from_dict(wire)

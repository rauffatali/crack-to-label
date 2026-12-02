"""Representational Ultralytics vocabulary and nominal compatibility only.

Recognition does not grant executable training support or checkpoint semantic
validity. Model, task, adapter and training intent remain independent authorities.
"""

from core.trainer import model_identity as _model
from core.trainer import task_identity as _task
from core.trainer import adapter_identity as _adapter
from models.ultralytics.train import training_config as _config


ULTRALYTICS_MODEL_PROVIDER_ID = "ultralytics"
ULTRALYTICS_MODEL_FAMILIES = ("yolov8", "yolo11", "yolo26")
ULTRALYTICS_MODEL_SCALES = ("n", "s", "m", "l", "x")
ULTRALYTICS_ARCHITECTURE_HEADS = ("detect", "instance_segment")
_TASKS = {"detect": "object_detection", "instance_segment": "instance_segmentation"}
_ADAPTERS = {"detect": ("ultralytics-yolo-detection", 1),
             "instance_segment": ("ultralytics-yolo-segmentation", 1)}


class UltralyticsTarget(tuple):
    __slots__ = ()

    def __new__(cls, model_identity, resource_name, task):
        return tuple.__new__(cls, (model_identity, resource_name, task))

    model_identity = property(lambda self: self[0])
    resource_name = property(lambda self: self[1])
    task = property(lambda self: self[2])


def resolve_model_target(model_identity):
    """Resolve a semantic identity without discovering or loading any asset."""
    model = validate_ultralytics_model_identity(model_identity)
    suffix = "-seg" if model.architecture_head == "instance_segment" else ""
    return UltralyticsTarget(model, model.model_family + model.model_scale + suffix + ".pt",
                             "segment" if suffix else "detect")
_MESSAGES = {
    "invalid_ultralytics_model_binding": "The Ultralytics model binding is invalid.",
    "unrecognized_ultralytics_model_target": "The Ultralytics semantic model target is unrecognized.",
    "ultralytics_model_task_mismatch": "The model and training task are incompatible.",
    "ultralytics_model_adapter_mismatch": "The model and training adapter are incompatible.",
    "ultralytics_model_config_adapter_mismatch": "The model and training configuration adapter are incompatible.",
}


class UltralyticsModelSupportError(ValueError):
    def __init__(self, code: str):
        super().__init__(_MESSAGES[code])
        self.code = code


def _fail(code="invalid_ultralytics_model_binding"):
    raise UltralyticsModelSupportError(code) from None


def _model_value(value):
    if type(value) is not _model.TrainingModelIdentity:
        raise _model.TrainingModelIdentityError("invalid_training_model_identity") from None
    return _model.training_model_identity_from_dict({
        name: getattr(value, name, None) for name in
        ("schema_version", "provider_id", "model_family", "model_scale",
         "architecture_head", "model_id", "model_digest")
    })


def _task_value(value):
    if type(value) is not _task.TrainingTaskIdentity:
        _fail()
    return _task.training_task_identity_from_dict({
        name: getattr(value, name, None) for name in
        ("schema_version", "task_kind", "task_id", "task_digest")
    })


def _adapter_value(value):
    if type(value) is not _adapter.TrainingAdapterIdentity:
        _fail()
    return _adapter.training_adapter_identity_from_dict({
        name: getattr(value, name, None) for name in
        ("schema_version", "adapter_id", "adapter_contract_version")
    })


def _config_value(value):
    if type(value) is not _config.UltralyticsYoloTrainingConfig:
        _fail()
    # Reconstruct instead of trusting exports from forged or mutated objects.
    return _config.UltralyticsYoloTrainingConfig(
        *(getattr(value, name, None) for name in
          ("schema_version", "adapter_identity", "epochs", "batch_size", "training_seed")))


def _recognize(value):
    if (value.provider_id != ULTRALYTICS_MODEL_PROVIDER_ID
            or value.model_family not in ULTRALYTICS_MODEL_FAMILIES
            or value.model_scale not in ULTRALYTICS_MODEL_SCALES
            or value.architecture_head not in ULTRALYTICS_ARCHITECTURE_HEADS):
        _fail("unrecognized_ultralytics_model_target")


def _task_match(model, task):
    if task.task_kind != _TASKS[model.architecture_head]:
        _fail("ultralytics_model_task_mismatch")


def _pair(adapter):
    return adapter.adapter_id, adapter.adapter_contract_version


def _adapter_match(model, adapter):
    if _pair(adapter) != _ADAPTERS[model.architecture_head]:
        _fail("ultralytics_model_adapter_mismatch")


def _config_match(model, config):
    if _pair(config.adapter_identity) != _ADAPTERS[model.architecture_head]:
        _fail("ultralytics_model_config_adapter_mismatch")


def create_ultralytics_model_identity(*, model_family, model_scale, architecture_head) -> _model.TrainingModelIdentity:
    value = _model.create_training_model_identity(
        provider_id=ULTRALYTICS_MODEL_PROVIDER_ID, model_family=model_family,
        model_scale=model_scale, architecture_head=architecture_head)
    _recognize(value)
    return value


def validate_ultralytics_model_identity(model_identity) -> _model.TrainingModelIdentity:
    value = _model_value(model_identity)
    _recognize(value)
    return value


def enumerate_ultralytics_model_targets() -> tuple[_model.TrainingModelIdentity, ...]:
    return tuple(create_ultralytics_model_identity(
        model_family=family, model_scale=scale, architecture_head=head)
        for family in ULTRALYTICS_MODEL_FAMILIES
        for head in ULTRALYTICS_ARCHITECTURE_HEADS
        for scale in ULTRALYTICS_MODEL_SCALES)


def validate_ultralytics_model_task(model_identity, task_identity) -> None:
    model, task = _model_value(model_identity), _task_value(task_identity)
    _recognize(model)
    _task_match(model, task)


def validate_ultralytics_model_adapter(model_identity, adapter_identity) -> None:
    model, adapter = _model_value(model_identity), _adapter_value(adapter_identity)
    _recognize(model)
    _adapter_match(model, adapter)


def validate_ultralytics_model_config(model_identity, training_config) -> None:
    model, config = _model_value(model_identity), _config_value(training_config)
    _recognize(model)
    _config_match(model, config)


def validate_ultralytics_model_binding(model_identity, *, task_identity,
                                     adapter_identity, training_config) -> None:
    model = _model_value(model_identity)
    task = _task_value(task_identity)
    adapter = _adapter_value(adapter_identity)
    config = _config_value(training_config)
    _recognize(model)
    _task_match(model, task)
    _adapter_match(model, adapter)
    _config_match(model, config)
    if adapter != config.adapter_identity:
        _fail("ultralytics_model_config_adapter_mismatch")

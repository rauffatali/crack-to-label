"""Public Ultralytics detection planning and local-training API.

Exports are lazy so planning-only consumers do not initialize the execution
stack, while callers retain the concise ``from models.train.ultralytics import``
interface.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "ADAPTER_ID",
    "FAMILY_ID",
    "DeferredTrainingOperation",
    "ParameterValidationError",
    "REAL_EXECUTION_MODE",
    "REAL_WORKER_ENTRYPOINT_ID",
    "DIAGNOSTIC_FAULTS",
    "UltralyticsYoloDetectionAdapter",
    "build_real_execution_bundle",
    "package_version",
    "prepare_ultralytics_dataset",
    "real_training_preflight",
    "ultralytics_version_supported",
    "validate_real_execution_bundle",
    "validate_real_training_parameters",
]

_DETECTION_EXPORTS = {
    "ADAPTER_ID",
    "FAMILY_ID",
    "DeferredTrainingOperation",
    "ParameterValidationError",
    "UltralyticsYoloDetectionAdapter",
}
_TRAINING_EXPORTS = set(__all__) - _DETECTION_EXPORTS


def __getattr__(name: str) -> Any:
    if name in _DETECTION_EXPORTS:
        module_name = ".ultralytics_detection"
    elif name in _TRAINING_EXPORTS:
        module_name = ".ultralytics_training"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

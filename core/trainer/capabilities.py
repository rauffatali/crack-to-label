"""Authoritative, read-only Trainer capability calculation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .families import build_model_family_registry
from .models import (
    ModelFamilyDescriptor,
    TrainingCapability,
    TrainingStatus,
    TrainingUnavailableReason,
)
from .registries import TrainingAdapterRegistry, TrainingExecutorRegistry
from models.train.ultralytics import (
    UltralyticsYoloDetectionAdapter,
    UltralyticsYoloSegmentationAdapter,
)

TRAINER_CAPABILITY_SCHEMA_VERSION = 2
TRAINER_STATUS = "planning_available"
# Structural capability means a bounded local execution contract exists. The
# web API performs the stronger runtime gate (framework + verified checkpoint)
# before advertising that a concrete machine can start training now.
OPERATIONAL_LOCAL_TRAINING_FAMILIES = frozenset(
    {"yolo11-detection", "yolo11-segmentation"}
)


@dataclass(frozen=True)
class TrainerCapabilityResponse:
    schema_version: int
    trainer_status: str
    model_families: tuple[TrainingCapability, ...]
    registered_training_adapters: tuple[str, ...]
    registered_executors: tuple[str, ...]
    dry_run_available: bool
    can_start_training: bool
    unavailable_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_operational_registries() -> tuple[
    TrainingAdapterRegistry, TrainingExecutorRegistry
]:
    """Register framework-inert adapters and the bounded local executor."""
    from .local_execution import LocalDryRunExecutor

    families = build_model_family_registry()
    adapters = TrainingAdapterRegistry(families)
    adapters.register(UltralyticsYoloDetectionAdapter())
    adapters.register(UltralyticsYoloSegmentationAdapter())
    executors = TrainingExecutorRegistry()
    executors.register(LocalDryRunExecutor())
    return adapters, executors


def _effective_capability(
    family: ModelFamilyDescriptor,
    adapters: TrainingAdapterRegistry,
    executors: TrainingExecutorRegistry,
) -> TrainingCapability:
    adapter_registered = bool(
        family.training_adapter_id and adapters.has(family.training_adapter_id)
    )
    has_local_training_executor = any(
        executor.capabilities().local and executor.capabilities().training_supported
        for executor in executors.list()
    )

    if family.training_status is TrainingStatus.PLANNED:
        reason_code = TrainingUnavailableReason.PLANNED_NOT_OPERATIONAL
        reason = "Training support is planned but no operational adapter is registered."
    elif family.training_adapter_id and not adapter_registered:
        reason_code = TrainingUnavailableReason.UNKNOWN_TRAINING_ADAPTER
        reason = "The configured training adapter is not registered."
    elif adapter_registered and not has_local_training_executor:
        reason_code = TrainingUnavailableReason.NO_TRAINING_EXECUTOR
        reason = (
            "Planning adapter is available; training execution is unavailable "
            "because no executor is registered."
        )
    elif adapter_registered and family.family_id not in OPERATIONAL_LOCAL_TRAINING_FAMILIES:
        reason_code = TrainingUnavailableReason.PLANNED_NOT_OPERATIONAL
        reason = "Planning is available; the local training worker is not operational yet."
    else:
        reason_code = TrainingUnavailableReason.NO_TRAINING_ADAPTER
        reason = "No operational training adapter is registered for this family."

    local_supported = (
        adapter_registered
        and has_local_training_executor
        and family.family_id in OPERATIONAL_LOCAL_TRAINING_FAMILIES
    )
    if local_supported:
        reason_code = None
        reason = None

    return TrainingCapability(
        capability_schema_version=TRAINER_CAPABILITY_SCHEMA_VERSION,
        family_id=family.family_id,
        display_name=family.display_name,
        framework_id=family.framework_id,
        inference_supported=bool(family.inference_adapter_id),
        training_status=family.training_status,
        training_adapter_id=family.training_adapter_id if adapter_registered else None,
        supported_inference_tasks=family.supported_inference_tasks,
        supported_training_tasks=family.supported_training_tasks,
        required_annotation_representations=family.required_annotation_representations,
        supported_base_checkpoint_kinds=family.supported_checkpoint_kinds,
        local_training_supported=local_supported,
        remote_training_supported=False,
        experimental=family.experimental,
        unavailable_reason_code=reason_code,
        unavailable_reason=reason,
    )


def build_trainer_capability_response() -> TrainerCapabilityResponse:
    families = build_model_family_registry()
    adapters, executors = create_operational_registries()
    capabilities = tuple(
        _effective_capability(family, adapters, executors)
        for family in families.list()
    )
    can_start = any(item.local_training_supported for item in capabilities)
    reasons: list[str] = []
    if not any(item.capabilities().training_supported for item in executors.list()):
        reasons.append(
            "Planning and execution dry runs are available, but real training is unavailable."
        )
    return TrainerCapabilityResponse(
        schema_version=TRAINER_CAPABILITY_SCHEMA_VERSION,
        trainer_status=TRAINER_STATUS,
        model_families=capabilities,
        registered_training_adapters=adapters.ids(),
        registered_executors=executors.ids(),
        dry_run_available=any(
            item.capabilities().dry_run_supported for item in executors.list()
        ),
        can_start_training=can_start,
        unavailable_reasons=tuple(reasons),
    )

"""Stable, inert data contracts shared by Trainer adapters and executors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping, TypeAlias


class TrainingTask(StrEnum):
    SEMANTIC_SEGMENTATION = "semantic_segmentation"
    INSTANCE_SEGMENTATION = "instance_segmentation"
    OBJECT_DETECTION = "object_detection"


class AnnotationRepresentation(StrEnum):
    BOXES = "boxes"
    INSTANCE_POLYGONS = "instance_polygons"
    SEMANTIC_MASKS = "semantic_masks"


class CheckpointKind(StrEnum):
    HUGGING_FACE_REPOSITORY = "hugging_face_repository"
    PYTORCH_CHECKPOINT = "pytorch_checkpoint"
    PYTORCH_STATE_DICT = "pytorch_state_dict"


class TrainingStatus(StrEnum):
    UNSUPPORTED = "unsupported"
    PLANNED = "planned"
    PLANNING_AVAILABLE = "planning_available"
    EXPERIMENTAL = "experimental"
    AVAILABLE = "available"


class TrainingUnavailableReason(StrEnum):
    NO_TRAINING_ADAPTER = "no_training_adapter"
    PLANNED_NOT_OPERATIONAL = "planned_not_operational"
    UNKNOWN_TRAINING_ADAPTER = "unknown_training_adapter"
    NO_TRAINING_EXECUTOR = "no_training_executor"


@dataclass(frozen=True)
class CatalogModelReference:
    """An existing catalog entry represented by a family descriptor."""

    category: str
    model_name: str


@dataclass(frozen=True)
class ModelFamilyDescriptor:
    """Capabilities shared by checkpoints belonging to one model family.

    ``training_adapter_id`` names operational support only. Planned work uses
    ``planned_training_adapter_id`` so a roadmap entry cannot be mistaken for
    a registered adapter.
    """

    family_id: str
    display_name: str
    framework_id: str
    inference_adapter_id: str
    catalog_models: tuple[CatalogModelReference, ...]
    supported_inference_tasks: tuple[TrainingTask, ...]
    supported_checkpoint_kinds: tuple[CheckpointKind, ...]
    training_status: TrainingStatus = TrainingStatus.UNSUPPORTED
    training_adapter_id: str | None = None
    planned_training_adapter_id: str | None = None
    supported_training_tasks: tuple[TrainingTask, ...] = ()
    required_annotation_representations: tuple[AnnotationRepresentation, ...] = ()
    experimental: bool = False


@dataclass(frozen=True)
class TrainingCapability:
    """Serializable effective training capability for one model family."""

    capability_schema_version: int
    family_id: str
    display_name: str
    framework_id: str
    inference_supported: bool
    training_status: TrainingStatus
    training_adapter_id: str | None
    supported_inference_tasks: tuple[TrainingTask, ...]
    supported_training_tasks: tuple[TrainingTask, ...]
    required_annotation_representations: tuple[AnnotationRepresentation, ...]
    supported_base_checkpoint_kinds: tuple[CheckpointKind, ...]
    local_training_supported: bool
    remote_training_supported: bool
    experimental: bool
    unavailable_reason_code: TrainingUnavailableReason | None
    unavailable_reason: str | None


JsonScalar: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True)
class ExecutionBundleDescriptor:
    """Descriptive adapter/executor hand-off; never a free-form command.

    The complete immutable snapshot and execution schema is deferred to
    Trainer Phase 1C. Values here must already have been validated by the
    adapter and must not contain secrets, paths intended for clients, arbitrary
    environment variables, or shell strings.
    """

    entrypoint_id: str
    framework_id: str
    environment_id: str
    validated_arguments: tuple[tuple[str, JsonScalar], ...] = ()
    required_artifact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingAdapterDescriptor:
    adapter_id: str
    display_name: str
    supported_family_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExecutorCapability:
    executor_id: str
    display_name: str
    local: bool
    remote: bool
    dry_run_supported: bool = False
    training_supported: bool = False


@dataclass(frozen=True)
class TrainingEvent:
    event_type: str
    payload: Mapping[str, JsonScalar]

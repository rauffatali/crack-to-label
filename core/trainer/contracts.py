"""Abstract contracts defining the Trainer's responsibility boundaries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

from .models import (
    ExecutionBundleDescriptor,
    ExecutorCapability,
    TrainingAdapterDescriptor,
    TrainingCapability,
    TrainingEvent,
)


class TrainingAdapter(ABC):
    """Framework/model-family training behavior.

    Adapters may validate frozen specifications, define parameter schemas,
    materialize framework-native data from immutable snapshots, build
    structured execution bundles, normalize framework events, and validate
    resulting artifacts.

    Adapters must never launch processes, manage PIDs, open remote
    connections, select providers, store credentials, accept arbitrary shell
    commands, mutate live annotations, or activate models.
    """

    @abstractmethod
    def descriptor(self) -> TrainingAdapterDescriptor: ...

    @abstractmethod
    def capabilities(self) -> tuple[TrainingCapability, ...]: ...

    @abstractmethod
    def parameter_schema(self) -> Mapping[str, Any]: ...

    @abstractmethod
    def validate_model(self, model_specification: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def validate_training_data(self, frozen_specification: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def recommend_configuration(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def estimate_resource_requirements(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def materialize_native_snapshot(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def build_execution_bundle(
        self, frozen_specification: Mapping[str, Any]
    ) -> ExecutionBundleDescriptor: ...

    @abstractmethod
    def normalize_event(self, framework_event: Mapping[str, Any]) -> TrainingEvent: ...

    @abstractmethod
    def collect_and_validate_artifacts(
        self, artifact_inventory: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def evaluate_checkpoint(
        self, checkpoint_artifact: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def build_model_registration_candidate(
        self, validated_artifacts: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...


class TrainingExecutor(ABC):
    """Execution-target behavior, independent of model and annotation meaning.

    Executors may validate/probe compute profiles, stage immutable bundles,
    launch a future allowlisted wrapper, track and reconcile execution, stream
    events, cancel work, retrieve artifacts, and clean executor-owned staging.

    Executors must never interpret annotations, decide class mappings, choose
    model families, generate hyperparameters, define evaluation metrics, or
    register/activate Model Lake entries.
    """

    @abstractmethod
    def capabilities(self) -> ExecutorCapability: ...

    @abstractmethod
    def validate_profile(self, profile: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def probe_environment(self, profile: Mapping[str, Any]) -> Mapping[str, Any]: ...

    @abstractmethod
    def estimate(
        self, bundle: ExecutionBundleDescriptor, profile: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def stage_snapshot(
        self, bundle: ExecutionBundleDescriptor, profile: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def start(
        self, bundle: ExecutionBundleDescriptor, idempotency_key: str
    ) -> Mapping[str, Any]: ...

    @abstractmethod
    def reconcile(self, execution_id: str) -> Mapping[str, Any]: ...

    @abstractmethod
    def status(self, execution_id: str) -> Mapping[str, Any]: ...

    @abstractmethod
    def stream_events(self, execution_id: str, cursor: str | None) -> Iterable[TrainingEvent]: ...

    @abstractmethod
    def cancel(self, execution_id: str) -> None: ...

    @abstractmethod
    def collect_artifacts(self, execution_id: str) -> Mapping[str, Any]: ...

    @abstractmethod
    def cleanup(self, execution_id: str) -> None: ...

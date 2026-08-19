"""Deterministic, side-effect-free Trainer registries."""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import TrainingAdapter, TrainingExecutor
from .models import ModelFamilyDescriptor


class RegistryValidationError(ValueError):
    """Raised when a stable registry invariant is violated."""


def _validate_id(value: str, kind: str) -> str:
    normalized = str(value or "").strip()
    if not normalized or normalized != value:
        raise RegistryValidationError(f"{kind} ID must be a non-empty normalized string.")
    return normalized


class ModelFamilyRegistry:
    def __init__(self, descriptors: Iterable[ModelFamilyDescriptor] = ()) -> None:
        self._items: dict[str, ModelFamilyDescriptor] = {}
        self._catalog_refs: set[tuple[str, str]] = set()
        for descriptor in descriptors:
            self.register(descriptor)

    def register(self, descriptor: ModelFamilyDescriptor) -> None:
        family_id = _validate_id(descriptor.family_id, "Family")
        if family_id in self._items:
            raise RegistryValidationError(f"Duplicate family ID: {family_id}")
        if not descriptor.display_name.strip():
            raise RegistryValidationError(f"Family {family_id} has no display name.")
        if descriptor.training_adapter_id and descriptor.training_status.value not in {
            "planning_available",
            "available",
        }:
            raise RegistryValidationError(
                f"Family {family_id} references an adapter without planning-capable status."
            )
        for ref in descriptor.catalog_models:
            key = (ref.category, ref.model_name)
            if key in self._catalog_refs:
                raise RegistryValidationError(
                    f"Catalog model is represented more than once: {ref.category}/{ref.model_name}"
                )
        self._items[family_id] = descriptor
        self._catalog_refs.update((ref.category, ref.model_name) for ref in descriptor.catalog_models)

    def get(self, family_id: str) -> ModelFamilyDescriptor | None:
        return self._items.get(family_id)

    def has(self, family_id: str) -> bool:
        return family_id in self._items

    def list(self) -> tuple[ModelFamilyDescriptor, ...]:
        return tuple(self._items[key] for key in sorted(self._items))

    def catalog_references(self) -> frozenset[tuple[str, str]]:
        return frozenset(self._catalog_refs)


class TrainingAdapterRegistry:
    def __init__(self, family_registry: ModelFamilyRegistry) -> None:
        self._family_registry = family_registry
        self._items: dict[str, TrainingAdapter] = {}

    def register(self, adapter: TrainingAdapter) -> None:
        descriptor = adapter.descriptor()
        adapter_id = _validate_id(descriptor.adapter_id, "Training adapter")
        if adapter_id in self._items:
            raise RegistryValidationError(f"Duplicate training adapter ID: {adapter_id}")
        unknown = sorted(
            family_id
            for family_id in descriptor.supported_family_ids
            if not self._family_registry.has(family_id)
        )
        if unknown:
            raise RegistryValidationError(
                f"Training adapter {adapter_id} references unknown families: {', '.join(unknown)}"
            )
        self._items[adapter_id] = adapter

    def get(self, adapter_id: str) -> TrainingAdapter | None:
        return self._items.get(adapter_id)

    def has(self, adapter_id: str) -> bool:
        return adapter_id in self._items

    def list(self) -> tuple[TrainingAdapter, ...]:
        return tuple(self._items[key] for key in sorted(self._items))

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


class TrainingExecutorRegistry:
    def __init__(self) -> None:
        self._items: dict[str, TrainingExecutor] = {}

    def register(self, executor: TrainingExecutor) -> None:
        descriptor = executor.capabilities()
        executor_id = _validate_id(descriptor.executor_id, "Training executor")
        if executor_id in self._items:
            raise RegistryValidationError(f"Duplicate training executor ID: {executor_id}")
        self._items[executor_id] = executor

    def get(self, executor_id: str) -> TrainingExecutor | None:
        return self._items.get(executor_id)

    def has(self, executor_id: str) -> bool:
        return executor_id in self._items

    def list(self) -> tuple[TrainingExecutor, ...]:
        return tuple(self._items[key] for key in sorted(self._items))

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

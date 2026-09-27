"""Shared bounded planning contract for Ultralytics YOLO training adapters.

This module is intentionally framework-inert: importing it never imports torch
or Ultralytics.  Task-specific adapters provide only stable family/task
metadata while reusing the same bounded parameter contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.trainer.contracts import TrainingAdapter
from core.trainer.models import (
    ExecutionBundleDescriptor,
    TrainingAdapterDescriptor,
    TrainingCapability,
    TrainingEvent,
)


class DeferredTrainingOperation(NotImplementedError):
    """Raised when an execution-phase method is called before its service layer."""


class ParameterValidationError(ValueError):
    """Adapter parameters do not match the bounded planning schema."""


class UltralyticsYoloAdapterBase(TrainingAdapter):
    """Framework-inert shared YOLO planning adapter.

    Concrete subclasses must provide stable identifiers and a task.  The
    adapter deliberately validates only bounded application-authored values;
    no arbitrary framework arguments, paths, shell values, or environment
    variables are accepted.
    """

    adapter_id = ""
    family_id = ""
    training_task = ""
    display_name = "Ultralytics YOLO Planning Adapter"
    family_label = "YOLO"
    mask_policy = "task_specific_geometry_preserved"

    _SCHEMA: dict[str, dict[str, Any]] = {
        "base_model_family": {
            "type": "enum",
            "allowed_values": ["YOLO11"],
            "default": "YOLO11",
        },
        "model_size": {
            "type": "enum",
            "allowed_values": ["nano", "small", "medium"],
            "default": "nano",
        },
        "image_size": {
            "type": "integer",
            "minimum": 320,
            "maximum": 1536,
            "multiple_of": 32,
            "default": 640,
        },
        "epochs": {
            "type": "integer",
            "minimum": 1,
            "maximum": 500,
            "default": 100,
        },
        "validation_percent": {
            "type": "integer",
            "minimum": 5,
            "maximum": 50,
            "default": 20,
        },
        "seed": {
            "type": "integer",
            "minimum": 0,
            "maximum": 2_147_483_647,
            "default": 42,
        },
        "pretrained": {
            "type": "boolean",
            "default": True,
        },
        "batch_size": {
            "type": "integer",
            "minimum": 1,
            "maximum": 64,
            "default": 4,
            "advanced": True,
            "recommendation": "A conservative explicit batch avoids framework auto-sizing.",
        },
        "workers": {
            "type": "integer",
            "minimum": 0,
            "maximum": 8,
            "default": 0,
            "advanced": True,
            "recommendation": "Zero workers is deterministic and safe on Windows.",
        },
        "device": {
            "type": "enum",
            "allowed_values": ["cpu", "cuda:0", "mps"],
            "default": "cpu",
        },
        "amp": {
            "type": "boolean",
            "default": False,
            "advanced": True,
            "recommendation": "AMP is currently supported only for a validated CUDA device; keep it disabled for CPU and MPS.",
        },
        "patience": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "default": 50,
            "advanced": True,
        },
    }

    def descriptor(self) -> TrainingAdapterDescriptor:
        if not self.adapter_id or not self.family_id or not self.training_task:
            raise ParameterValidationError("The YOLO training adapter metadata is incomplete.")
        return TrainingAdapterDescriptor(
            adapter_id=self.adapter_id,
            display_name=self.display_name,
            supported_family_ids=(self.family_id,),
        )

    def capabilities(self) -> tuple[TrainingCapability, ...]:
        return ()

    def parameter_schema(self) -> Mapping[str, Any]:
        return {
            "schema_version": 1,
            "adapter_id": self.adapter_id,
            "fields": {
                name: dict(specification)
                for name, specification in self._SCHEMA.items()
            },
            "additional_properties": False,
        }

    def default_parameters(self) -> dict[str, Any]:
        return {
            name: specification["default"]
            for name, specification in self._SCHEMA.items()
        }

    def validate_parameters(self, values: Mapping[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(values) - set(self._SCHEMA))
        if unknown:
            raise ParameterValidationError(
                f"Unsupported parameter fields: {', '.join(unknown)}."
            )
        result = self.default_parameters()
        result.update(values)
        for name, specification in self._SCHEMA.items():
            value = result[name]
            kind = specification["type"]
            if kind == "enum":
                if value not in specification["allowed_values"]:
                    raise ParameterValidationError(f"{name} has an unsupported value.")
            elif kind == "boolean":
                if type(value) is not bool:
                    raise ParameterValidationError(f"{name} must be boolean.")
            elif kind == "integer":
                if type(value) is not int:
                    raise ParameterValidationError(f"{name} must be an integer.")
                if value < specification["minimum"] or value > specification["maximum"]:
                    raise ParameterValidationError(f"{name} is outside the allowed range.")
                multiple = specification.get("multiple_of")
                if multiple and value % multiple:
                    raise ParameterValidationError(
                        f"{name} must be a multiple of {multiple}."
                    )
        if result["device"] != "cuda:0" and result["amp"]:
            raise ParameterValidationError(
                "AMP is currently supported only with the validated CUDA device."
            )
        return result

    def validate_model(self, model_specification: Mapping[str, Any]) -> None:
        if model_specification.get("family_id") != self.family_id:
            raise ParameterValidationError(
                f"This adapter supports {self.family_label} only."
            )

    def validate_training_data(self, frozen_specification: Mapping[str, Any]) -> None:
        if frozen_specification.get("draft_state") != "valid":
            raise ParameterValidationError("Training data must be a valid planning draft.")

    def recommend_configuration(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        del frozen_specification
        return self.default_parameters()

    def estimate_resource_requirements(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        count = max(0, int(frozen_specification.get("compatible_candidates", 0)))
        return {
            "estimate_kind": "bounded_placeholder",
            "selected_images": count,
            "note": "Execution hardware estimation is supplied by the local executor.",
        }

    def build_draft_specification(
        self,
        *,
        annotation_source: str,
        selected_candidate_ids: list[str],
        parameters: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        return {
            "schema_version": 1,
            "adapter_id": self.adapter_id,
            "family_id": self.family_id,
            "task": self.training_task,
            "annotation_source": annotation_source,
            "selected_candidate_ids": list(selected_candidate_ids),
            "parameters": self.validate_parameters(parameters),
            "mask_policy": self.mask_policy,
        }

    @staticmethod
    def _deferred(operation: str) -> None:
        raise DeferredTrainingOperation(
            f"{operation} is handled by the snapshot/execution service layer."
        )

    def materialize_native_snapshot(
        self, frozen_specification: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        del frozen_specification
        self._deferred("Snapshot materialization")

    def build_execution_bundle(
        self, frozen_specification: Mapping[str, Any]
    ) -> ExecutionBundleDescriptor:
        del frozen_specification
        self._deferred("Execution bundle construction")

    def normalize_event(self, framework_event: Mapping[str, Any]) -> TrainingEvent:
        del framework_event
        self._deferred("Event normalization")

    def collect_and_validate_artifacts(
        self, artifact_inventory: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        del artifact_inventory
        self._deferred("Artifact collection")

    def evaluate_checkpoint(
        self, checkpoint_artifact: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        del checkpoint_artifact
        self._deferred("Checkpoint evaluation")

    def build_model_registration_candidate(
        self, validated_artifacts: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        del validated_artifacts
        self._deferred("Model registration")

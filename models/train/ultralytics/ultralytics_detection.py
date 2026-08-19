"""Bounded Ultralytics YOLO11 object-detection planning/training adapter."""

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

ADAPTER_ID = "ultralytics-yolo-detection"
FAMILY_ID = "yolo11-detection"


class DeferredTrainingOperation(NotImplementedError):
    """Raised when an execution-phase method is called before Phase 1D+."""


class ParameterValidationError(ValueError):
    """Adapter parameters do not match the bounded planning schema."""


class UltralyticsYoloDetectionAdapter(TrainingAdapter):
    """Validate and construct plans; never import or invoke Ultralytics."""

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
        return TrainingAdapterDescriptor(
            adapter_id=ADAPTER_ID,
            display_name="Ultralytics YOLO Detection Planning Adapter",
            supported_family_ids=(FAMILY_ID,),
        )

    def capabilities(self) -> tuple[TrainingCapability, ...]:
        # Effective capability is assembled by the family/executor registries.
        return ()

    def parameter_schema(self) -> Mapping[str, Any]:
        return {
            "schema_version": 1,
            "adapter_id": ADAPTER_ID,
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
            raise ParameterValidationError("AMP is currently supported only with the validated CUDA device.")
        return result

    def validate_model(self, model_specification: Mapping[str, Any]) -> None:
        if model_specification.get("family_id") != FAMILY_ID:
            raise ParameterValidationError("This adapter supports YOLO11 Detection only.")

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
            "note": "Execution hardware estimation is deferred until an executor exists.",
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
            "adapter_id": ADAPTER_ID,
            "family_id": FAMILY_ID,
            "task": "object_detection",
            "annotation_source": annotation_source,
            "selected_candidate_ids": list(selected_candidate_ids),
            "parameters": self.validate_parameters(parameters),
            "mask_policy": "conservative_requires_resolved_class_and_instance_policy",
        }

    @staticmethod
    def _deferred(operation: str) -> None:
        raise DeferredTrainingOperation(
            f"{operation} is deferred until snapshot and execution phases."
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

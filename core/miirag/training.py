"""Safe orchestration of MIIRAG candidate-model training.

This module joins three already-tested pieces: a frozen feedback batch, its
train/validation manifest, and a registered training adapter.  Training produces
a versioned *candidate* entry only; activation remains a separate evaluation and
promotion decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .adapters import TrainingAdapterRegistry, TrainingRequest, TrainingResult
from .feedback_split import FeedbackSplitManifest
from .lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from .store import FrozenFeedbackBatch


@dataclass(frozen=True)
class CandidateTrainingSpec:
    """Configuration for one feedback-driven candidate fine-tuning run."""

    model_family: str
    candidate_version: str
    parent_version: str
    base_checkpoint: Path
    data_config: Path
    output_dir: Path
    epochs: int = 20
    image_size: int = 640
    batch_size: int | None = None
    learning_rate: float | None = None
    device: str | None = None
    extra_args: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("model_family", "candidate_version", "parent_version"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must not be empty.")
        if self.candidate_version == self.parent_version:
            raise ValueError("Candidate version must differ from the parent version.")


@dataclass(frozen=True)
class CandidateTrainingOutcome:
    """Candidate checkpoint plus the registry entry created for it."""

    training_result: TrainingResult
    model_entry: ModelVersionEntry


class CandidateTrainingCoordinator:
    """Coordinate feedback-driven training without activating the candidate."""

    def __init__(
        self,
        adapter_registry: TrainingAdapterRegistry,
        model_registry: ModelVersionRegistry,
    ) -> None:
        self.adapter_registry = adapter_registry
        self.model_registry = model_registry

    @staticmethod
    def _normalise_family(value: str) -> str:
        return str(value or "").strip().lower().replace("_", "-")

    def train_candidate(
        self,
        spec: CandidateTrainingSpec,
        batch: FrozenFeedbackBatch,
        feedback_split: FeedbackSplitManifest,
        *,
        created_at: datetime | None = None,
    ) -> CandidateTrainingOutcome:
        """Fine-tune from the active parent and register the result as candidate.

        The method deliberately performs validation before invoking the adapter so
        a stale feedback manifest or incorrect parent version cannot start an
        expensive model-training job.
        """

        feedback_split.verify_batch(batch)
        parent = self.model_registry.get(spec.parent_version)
        if parent.status is not ModelVersionStatus.ACTIVE:
            raise ValueError(
                f"Parent model '{spec.parent_version}' must be active before candidate training."
            )
        if self._normalise_family(parent.model_family) != self._normalise_family(spec.model_family):
            raise ValueError(
                "Candidate model family does not match the active parent model family."
            )
        if batch.model_version != spec.parent_version:
            raise ValueError(
                "Frozen feedback batch model version must match the candidate parent version."
            )

        try:
            self.model_registry.get(spec.candidate_version)
        except KeyError:
            pass
        else:
            raise ValueError(f"Candidate version '{spec.candidate_version}' is already registered.")

        adapter = self.adapter_registry.adapter_for(spec.model_family)
        request = TrainingRequest(
            run_id=spec.candidate_version,
            base_model_version=spec.parent_version,
            base_checkpoint=spec.base_checkpoint,
            data_config=spec.data_config,
            output_dir=spec.output_dir,
            epochs=spec.epochs,
            image_size=spec.image_size,
            batch_size=spec.batch_size,
            learning_rate=spec.learning_rate,
            device=spec.device,
            extra_args=spec.extra_args,
        )
        result = adapter.train(request)

        entry = ModelVersionEntry(
            version_id=spec.candidate_version,
            model_family=self._normalise_family(spec.model_family),
            adapter_id=result.adapter_id,
            checkpoint_path=str(result.candidate_checkpoint),
            parent_version=spec.parent_version,
            created_at=created_at or datetime.now(timezone.utc),
            status=ModelVersionStatus.CANDIDATE,
            metrics=dict(result.metrics),
            metadata={
                "feedback_batch_id": batch.batch_id,
                "feedback_train_count": len(feedback_split.train_session_ids),
                "feedback_validation_count": len(feedback_split.validation_session_ids),
                "data_config": str(spec.data_config),
                "training": dict(result.metadata),
            },
        )
        self.model_registry.register(entry)
        return CandidateTrainingOutcome(training_result=result, model_entry=entry)

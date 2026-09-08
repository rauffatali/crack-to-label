"""Core domain types for the MIIRAG human-feedback loop.

The classes in this module are intentionally framework independent.  They define
what a completed feedback record means before persistence, API, UI, or training
concerns are introduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping


class FeedbackOutcome(str, Enum):
    """Final human decision for one model-generated annotation proposal."""

    ACCEPTED = "accepted"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    REDRAWN = "redrawn"

    @property
    def contains_validated_annotation(self) -> bool:
        """Return whether the outcome normally has a supervised target mask."""

        return self is not FeedbackOutcome.REJECTED

    @property
    def is_correction(self) -> bool:
        """Return whether the annotator materially changed the model proposal."""

        return self in {FeedbackOutcome.CORRECTED, FeedbackOutcome.REDRAWN}


_DEFAULT_ELIGIBLE_OUTCOMES = frozenset(
    {
        FeedbackOutcome.ACCEPTED,
        FeedbackOutcome.CORRECTED,
        FeedbackOutcome.REJECTED,
        FeedbackOutcome.REDRAWN,
    }
)


@dataclass(frozen=True)
class HumanLoopConfig:
    """Configuration controlling when a MIIRAG adaptation batch is ready.

    The default configuration matches the current capstone plan: the loop is
    opt-in and the first batch threshold is 50 human-reviewed images. Rejected
    proposals count as explicit negative segmentation examples.
    """

    enabled: bool = False
    threshold: int = 50
    eligible_outcomes: frozenset[FeedbackOutcome] = _DEFAULT_ELIGIBLE_OUTCOMES
    minimum_corrected: int = 1
    manual_promotion: bool = True

    def __post_init__(self) -> None:
        # Rejection is a mandatory Human Loop signal. Persisted settings from
        # the earlier positive-only policy may omit it, so normalise every
        # construction path to keep existing workspaces compatible.
        object.__setattr__(
            self,
            "eligible_outcomes",
            frozenset(self.eligible_outcomes) | {FeedbackOutcome.REJECTED},
        )
        if self.threshold <= 0:
            raise ValueError("Human Loop threshold must be greater than zero.")
        if self.minimum_corrected < 0:
            raise ValueError("minimum_corrected cannot be negative.")
        if self.minimum_corrected > self.threshold:
            raise ValueError("minimum_corrected cannot exceed the threshold.")
        if not self.eligible_outcomes:
            raise ValueError("At least one feedback outcome must be eligible.")

    def is_outcome_eligible(self, outcome: FeedbackOutcome | str) -> bool:
        """Return whether an outcome counts toward the next training batch."""

        parsed = outcome if isinstance(outcome, FeedbackOutcome) else FeedbackOutcome(str(outcome))
        return parsed in self.eligible_outcomes

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the configuration."""

        return {
            "enabled": self.enabled,
            "threshold": self.threshold,
            "eligible_outcomes": sorted(item.value for item in self.eligible_outcomes),
            "minimum_corrected": self.minimum_corrected,
            "manual_promotion": self.manual_promotion,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HumanLoopConfig":
        """Build a validated configuration from persisted/API data."""

        raw_outcomes = value.get("eligible_outcomes")
        outcomes = (
            _DEFAULT_ELIGIBLE_OUTCOMES
            if raw_outcomes is None
            else frozenset(FeedbackOutcome(str(item)) for item in raw_outcomes)
        )
        return cls(
            enabled=bool(value.get("enabled", False)),
            threshold=int(value.get("threshold", 50)),
            eligible_outcomes=outcomes,
            minimum_corrected=int(value.get("minimum_corrected", 1)),
            manual_promotion=bool(value.get("manual_promotion", True)),
        )


@dataclass(frozen=True)
class FeedbackRecord:
    """Immutable record describing one completed human review session.

    ``campaign_id`` and ``dataset_id`` are optional for backwards compatibility
    with pre-Barbosa records.  New Human Loop campaigns always populate both,
    making records unambiguous even when several datasets contain the same
    relative image path.
    """

    feedback_session_id: str
    proposal_id: str
    image_id: str
    model_version: str
    outcome: FeedbackOutcome
    initial_proposal: Mapping[str, Any]
    final_annotation: Mapping[str, Any] | None
    started_at: datetime
    completed_at: datetime
    edit_count: int | None = None
    interaction_rounds: int | None = None
    annotator_id: str | None = None
    campaign_id: str | None = None
    dataset_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("feedback_session_id", "proposal_id", "image_id", "model_version"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must not be empty.")
        if self.campaign_id is not None and not str(self.campaign_id).strip():
            raise ValueError("campaign_id must be non-empty when provided.")
        if self.dataset_id is not None and not str(self.dataset_id).strip():
            raise ValueError("dataset_id must be non-empty when provided.")
        if (self.campaign_id is None) != (self.dataset_id is None):
            raise ValueError("campaign_id and dataset_id must be provided together.")
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at.")
        if self.edit_count is not None and self.edit_count < 0:
            raise ValueError("edit_count cannot be negative.")
        if self.interaction_rounds is not None and self.interaction_rounds < 0:
            raise ValueError("interaction_rounds cannot be negative.")
        if self.outcome.contains_validated_annotation and self.final_annotation is None:
            raise ValueError(f"{self.outcome.value} feedback requires a final annotation.")

    @property
    def duration_seconds(self) -> float:
        """Elapsed review time represented by the record."""

        return (self.completed_at - self.started_at).total_seconds()

    def is_training_eligible(self, config: HumanLoopConfig) -> bool:
        """Return whether this review can safely enter a segmentation batch.

        Human Loop records every review, including a reviewer drawing only a
        bounding box after a missed detection. The current training adapter is
        segmentation-only, however, so box-only final annotations must not be
        converted into fake empty-mask negatives. A truly empty final annotation
        is eligible only when it validates an equally empty model proposal.
        """

        if not config.is_outcome_eligible(self.outcome):
            return False
        # A rejected proposal is explicit supervision that none of its proposed
        # foreground instances belong in the target. Pre-existing human geometry
        # may still remain and is preserved by ``training_annotation``.
        if self.outcome is FeedbackOutcome.REJECTED:
            return True
        if self.final_annotation is None:
            return False
        final = dict(self.final_annotation)
        polygons = list(final.get("polygons") or [])
        boxes = list(final.get("boxes") or [])
        if polygons:
            return True
        if boxes:
            return False
        if self.outcome is not FeedbackOutcome.ACCEPTED:
            return False
        initial = dict(self.initial_proposal or {})
        return not list(initial.get("polygons") or []) and not list(initial.get("boxes") or [])

    @property
    def training_annotation(self) -> Mapping[str, Any]:
        """Return the authoritative segmentation target for materialisation."""

        if self.outcome is FeedbackOutcome.REJECTED:
            if self.final_annotation is not None:
                return self.final_annotation
            # Older automatic-capture records intentionally stored no final
            # annotation for rejection, but retained the pre-inference state in
            # metadata. Recover it so valid existing objects are not relabelled
            # as background during migration.
            before = self.metadata.get("before_annotation")
            if isinstance(before, Mapping):
                return before
            return {
                "boxes": [],
                "box_labels": [],
                "polygons": [],
                "polygon_labels": [],
            }
        if self.final_annotation is None:
            raise ValueError(f"{self.outcome.value} feedback has no final annotation.")
        return self.final_annotation

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of this record."""

        return {
            "feedback_session_id": self.feedback_session_id,
            "proposal_id": self.proposal_id,
            "image_id": self.image_id,
            "model_version": self.model_version,
            "campaign_id": self.campaign_id,
            "dataset_id": self.dataset_id,
            "outcome": self.outcome.value,
            "initial_proposal": dict(self.initial_proposal),
            "final_annotation": None if self.final_annotation is None else dict(self.final_annotation),
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "edit_count": self.edit_count,
            "interaction_rounds": self.interaction_rounds,
            "annotator_id": self.annotator_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeedbackRecord":
        """Reconstruct a validated feedback record from persisted/API data."""

        return cls(
            feedback_session_id=str(value["feedback_session_id"]),
            proposal_id=str(value["proposal_id"]),
            image_id=str(value["image_id"]),
            model_version=str(value["model_version"]),
            outcome=FeedbackOutcome(str(value["outcome"])),
            initial_proposal=dict(value.get("initial_proposal") or {}),
            final_annotation=(
                None if value.get("final_annotation") is None else dict(value.get("final_annotation") or {})
            ),
            started_at=datetime.fromisoformat(str(value["started_at"])),
            completed_at=datetime.fromisoformat(str(value["completed_at"])),
            edit_count=None if value.get("edit_count") is None else int(value["edit_count"]),
            interaction_rounds=(
                None if value.get("interaction_rounds") is None else int(value["interaction_rounds"])
            ),
            annotator_id=None if value.get("annotator_id") is None else str(value["annotator_id"]),
            campaign_id=None if value.get("campaign_id") is None else str(value["campaign_id"]),
            dataset_id=None if value.get("dataset_id") is None else str(value["dataset_id"]),
            metadata=dict(value.get("metadata") or {}),
        )

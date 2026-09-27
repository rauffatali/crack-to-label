"""Baseline-split eligibility guard for MIIRAG Human Loop feedback.

The guard is intentionally independent from the annotation UI.  It consumes a
validated frozen baseline split manifest and permits supervised feedback only
for image IDs assigned to the baseline training role.  Validation/test images
remain available for evaluation but can never silently enter adaptation data.
"""

from __future__ import annotations

from dataclasses import dataclass

from .splits import DatasetSplitManifest


def _normalise_image_id(value: str) -> str:
    return str(value or "").replace("\\", "/").strip()


@dataclass(frozen=True)
class FeedbackSplitGuard:
    """Allow Human Loop feedback only from the frozen baseline training split."""

    source_digest: str
    train: frozenset[str]
    validation: frozenset[str]
    test: frozenset[str]

    @classmethod
    def from_manifest(cls, manifest: DatasetSplitManifest) -> "FeedbackSplitGuard":
        return cls(
            source_digest=manifest.source_digest,
            train=frozenset(_normalise_image_id(item) for item in manifest.train),
            validation=frozenset(_normalise_image_id(item) for item in manifest.validation),
            test=frozenset(_normalise_image_id(item) for item in manifest.test),
        )

    def role_for(self, image_id: str) -> str | None:
        """Return the frozen baseline role for an image ID, if known."""

        normalized = _normalise_image_id(image_id)
        if normalized in self.train:
            return "train"
        if normalized in self.validation:
            return "validation"
        if normalized in self.test:
            return "test"
        return None

    def is_train(self, image_id: str) -> bool:
        """Return whether the image may contribute Human Loop adaptation data."""

        return self.role_for(image_id) == "train"

    def require_train(self, image_id: str) -> None:
        """Reject feedback that would contaminate validation/test or unknown data."""

        normalized = _normalise_image_id(image_id)
        role = self.role_for(normalized)
        if role == "train":
            return
        if role in {"validation", "test"}:
            raise ValueError(
                f"MIIRAG feedback blocked for '{normalized}': image belongs to the frozen baseline {role} split, not train."
            )
        raise ValueError(
            f"MIIRAG feedback blocked for '{normalized}': image is not present in the frozen baseline split manifest."
        )

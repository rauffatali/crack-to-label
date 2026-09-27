"""Reproducible train/validation manifests for frozen MIIRAG feedback batches.

A frozen threshold batch is not the baseline dataset.  It is split separately so
most validated human corrections can fine-tune the candidate while a held-out
portion checks whether the candidate improves on newly collected feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping

from .store import FrozenFeedbackBatch


@dataclass(frozen=True)
class FeedbackSplitConfig:
    """Configuration for splitting one frozen feedback batch."""

    train_fraction: float = 0.80
    validation_fraction: float = 0.20
    seed: int = 42

    def __post_init__(self) -> None:
        if self.train_fraction <= 0 or self.validation_fraction <= 0:
            raise ValueError("Feedback train and validation fractions must both be positive.")
        if not math.isclose(
            self.train_fraction + self.validation_fraction,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("Feedback train and validation fractions must sum to 1.0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeedbackSplitConfig":
        return cls(
            train_fraction=float(value.get("train_fraction", 0.80)),
            validation_fraction=float(value.get("validation_fraction", 0.20)),
            seed=int(value.get("seed", 42)),
        )


def _batch_digest(batch: FrozenFeedbackBatch) -> str:
    payload = "\n".join(
        [batch.batch_id, batch.model_version, *sorted(batch.feedback_session_ids)]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FeedbackSplitManifest:
    """Immutable train/validation assignment for one frozen feedback batch."""

    batch_id: str
    model_version: str
    created_at: datetime
    source_digest: str
    source_count: int
    config: FeedbackSplitConfig
    train_session_ids: tuple[str, ...]
    validation_session_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        train = set(self.train_session_ids)
        validation = set(self.validation_session_ids)
        if not self.batch_id.strip() or not self.model_version.strip():
            raise ValueError("batch_id and model_version must not be empty.")
        if not self.source_digest.strip():
            raise ValueError("source_digest must not be empty.")
        if not train or not validation:
            raise ValueError("Feedback train and validation splits must both be non-empty.")
        if len(train) != len(self.train_session_ids) or len(validation) != len(self.validation_session_ids):
            raise ValueError("Feedback split contains duplicate session IDs.")
        if train & validation:
            raise ValueError("Feedback train and validation splits must not overlap.")
        if self.source_count != len(train | validation):
            raise ValueError("source_count does not match feedback split membership.")

    def verify_batch(self, batch: FrozenFeedbackBatch) -> None:
        """Reject a manifest if the referenced frozen feedback batch has changed."""

        if batch.batch_id != self.batch_id or batch.model_version != self.model_version:
            raise ValueError("Feedback split manifest belongs to a different frozen batch.")
        if self.source_count != len(batch.feedback_session_ids) or self.source_digest != _batch_digest(batch):
            raise ValueError("Frozen feedback batch no longer matches its train/validation manifest.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "model_version": self.model_version,
            "created_at": self.created_at.isoformat(),
            "source_digest": self.source_digest,
            "source_count": self.source_count,
            "config": self.config.to_dict(),
            "train_session_ids": list(self.train_session_ids),
            "validation_session_ids": list(self.validation_session_ids),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeedbackSplitManifest":
        return cls(
            batch_id=str(value["batch_id"]),
            model_version=str(value["model_version"]),
            created_at=datetime.fromisoformat(str(value["created_at"])),
            source_digest=str(value["source_digest"]),
            source_count=int(value["source_count"]),
            config=FeedbackSplitConfig.from_dict(dict(value["config"])),
            train_session_ids=tuple(str(item) for item in value["train_session_ids"]),
            validation_session_ids=tuple(str(item) for item in value["validation_session_ids"]),
        )


def build_feedback_split_manifest(
    batch: FrozenFeedbackBatch,
    config: FeedbackSplitConfig | None = None,
    *,
    created_at: datetime | None = None,
) -> FeedbackSplitManifest:
    """Create a deterministic train/validation split from a frozen feedback batch."""

    config = config or FeedbackSplitConfig()
    session_ids = list(batch.feedback_session_ids)
    if len(session_ids) < 2:
        raise ValueError("At least two feedback records are required for train/validation splitting.")
    if len(session_ids) != len(set(session_ids)):
        raise ValueError("Frozen feedback batch contains duplicate session IDs.")

    shuffled = sorted(session_ids)
    random.Random(config.seed).shuffle(shuffled)
    validation_count = max(1, int(round(len(shuffled) * config.validation_fraction)))
    validation_count = min(validation_count, len(shuffled) - 1)
    train_count = len(shuffled) - validation_count

    manifest = FeedbackSplitManifest(
        batch_id=batch.batch_id,
        model_version=batch.model_version,
        created_at=created_at or datetime.now(timezone.utc),
        source_digest=_batch_digest(batch),
        source_count=len(shuffled),
        config=config,
        train_session_ids=tuple(shuffled[:train_count]),
        validation_session_ids=tuple(shuffled[train_count:]),
    )
    manifest.verify_batch(batch)
    return manifest


def save_feedback_split_manifest(
    path: str | Path,
    manifest: FeedbackSplitManifest,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a feedback split atomically without replacing a frozen manifest."""

    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Feedback split manifest already exists at '{destination}'. Use a new versioned path instead."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(destination)
    return destination


def load_feedback_split_manifest(path: str | Path) -> FeedbackSplitManifest:
    """Load and validate a persisted feedback train/validation manifest."""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Feedback split manifest must be a JSON object.")
    return FeedbackSplitManifest.from_dict(payload)

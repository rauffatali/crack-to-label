"""Reproducible baseline train/validation/test split manifests for MIIRAG.

The baseline split is a research/evaluation control, not the live Human Loop
feedback buffer.  A manifest records the exact image IDs used by each role so
V0 and all later candidates are compared against the same untouched test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class DatasetSplitConfig:
    """Ratios and random seed used to create a baseline dataset split."""

    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        fractions = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if any(value < 0 or value > 1 for value in fractions):
            raise ValueError("Dataset split fractions must be between 0 and 1.")
        if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Dataset split fractions must sum to 1.0.")
        if self.train_fraction <= 0:
            raise ValueError("The training split must contain a positive fraction.")
        if self.validation_fraction <= 0:
            raise ValueError("The validation split must contain a positive fraction.")
        if self.test_fraction <= 0:
            raise ValueError("The untouched test split must contain a positive fraction.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
            "test_fraction": self.test_fraction,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DatasetSplitConfig":
        return cls(
            train_fraction=float(value.get("train_fraction", 0.70)),
            validation_fraction=float(value.get("validation_fraction", 0.15)),
            test_fraction=float(value.get("test_fraction", 0.15)),
            seed=int(value.get("seed", 42)),
        )


def _source_digest(image_ids: Iterable[str]) -> str:
    """Hash the sorted source IDs so a changed dataset cannot reuse a manifest silently."""

    encoded = "\n".join(sorted(image_ids)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _allocate_counts(total: int, config: DatasetSplitConfig) -> tuple[int, int, int]:
    """Allocate integer counts with deterministic largest-remainder rounding."""

    if total < 3:
        raise ValueError("At least three images are required to create train/validation/test splits.")

    fractions = [config.train_fraction, config.validation_fraction, config.test_fraction]
    raw = [total * fraction for fraction in fractions]
    counts = [max(1, int(math.floor(value))) for value in raw]

    while sum(counts) > total:
        candidates = [index for index, count in enumerate(counts) if count > 1]
        if not candidates:
            raise ValueError("Dataset is too small for the requested split fractions.")
        # Remove from the split that was rounded furthest above its ideal size.
        index = max(candidates, key=lambda idx: (counts[idx] - raw[idx], counts[idx], -idx))
        counts[index] -= 1

    while sum(counts) < total:
        index = max(range(3), key=lambda idx: (raw[idx] - counts[idx], fractions[idx], -idx))
        counts[index] += 1

    return counts[0], counts[1], counts[2]


@dataclass(frozen=True)
class DatasetSplitManifest:
    """Immutable assignment of baseline image IDs to train/validation/test roles."""

    created_at: datetime
    source_digest: str
    source_count: int
    config: DatasetSplitConfig
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    evaluation_only: bool = False

    def __post_init__(self) -> None:
        train_set = set(self.train)
        validation_set = set(self.validation)
        test_set = set(self.test)
        if not self.source_digest.strip():
            raise ValueError("source_digest must not be empty.")
        if self.source_count != len(train_set | validation_set | test_set):
            raise ValueError("source_count does not match the unique IDs in the manifest.")
        if len(train_set) != len(self.train) or len(validation_set) != len(self.validation) or len(test_set) != len(self.test):
            raise ValueError("A split contains duplicate image IDs.")
        if train_set & validation_set or train_set & test_set or validation_set & test_set:
            raise ValueError("Train, validation, and test splits must not overlap.")
        if not self.train or not self.validation or (not self.test and not self.evaluation_only):
            raise ValueError("Train, validation, and untouched test splits must all be non-empty.")

    @property
    def all_image_ids(self) -> tuple[str, ...]:
        """Return every image ID in the manifest without changing split order."""

        return self.train + self.validation + self.test

    def verify_source(self, image_ids: Iterable[str]) -> None:
        """Reject dataset drift against the source set used to create this manifest."""

        normalized = _normalise_image_ids(image_ids)
        if len(normalized) != self.source_count or _source_digest(normalized) != self.source_digest:
            raise ValueError(
                "The dataset image set no longer matches the frozen split manifest. "
                "Create a new versioned manifest instead of reusing this one."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at.isoformat(),
            "source_digest": self.source_digest,
            "source_count": self.source_count,
            "config": self.config.to_dict(),
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
            "evaluation_only": self.evaluation_only,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DatasetSplitManifest":
        return cls(
            created_at=datetime.fromisoformat(str(value["created_at"])),
            source_digest=str(value["source_digest"]),
            source_count=int(value["source_count"]),
            config=DatasetSplitConfig.from_dict(dict(value["config"])),
            train=tuple(str(item) for item in value["train"]),
            validation=tuple(str(item) for item in value["validation"]),
            test=tuple(str(item) for item in value["test"]),
            evaluation_only=bool(value.get("evaluation_only", False)),
        )


def _normalise_image_ids(image_ids: Iterable[str]) -> list[str]:
    """Validate source IDs and return a stable sorted list."""

    normalized = [str(item).replace("\\", "/").strip() for item in image_ids]
    if any(not item for item in normalized):
        raise ValueError("Dataset image IDs must not be empty.")
    if len(normalized) != len(set(normalized)):
        raise ValueError("Dataset image IDs must be unique before splitting.")
    return sorted(normalized)


def split_manifest_digest(manifest: DatasetSplitManifest) -> str:
    """Hash the exact semantic train/validation/test role assignment."""
    payload = {
        "schema_version": 1,
        "source_digest": manifest.source_digest,
        "source_count": manifest.source_count,
        "train": sorted(manifest.train),
        "validation": sorted(manifest.validation),
        "test": sorted(manifest.test),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def build_split_manifest(
    image_ids: Iterable[str],
    config: DatasetSplitConfig | None = None,
    *,
    created_at: datetime | None = None,
) -> DatasetSplitManifest:
    """Create a deterministic baseline split from relative image IDs."""

    config = config or DatasetSplitConfig()
    source = _normalise_image_ids(image_ids)
    train_count, validation_count, test_count = _allocate_counts(len(source), config)

    shuffled = list(source)
    random.Random(config.seed).shuffle(shuffled)
    train_end = train_count
    validation_end = train_count + validation_count

    manifest = DatasetSplitManifest(
        created_at=created_at or datetime.now(timezone.utc),
        source_digest=_source_digest(source),
        source_count=len(source),
        config=config,
        train=tuple(shuffled[:train_end]),
        validation=tuple(shuffled[train_end:validation_end]),
        test=tuple(shuffled[validation_end : validation_end + test_count]),
    )
    manifest.verify_source(source)
    return manifest


def save_split_manifest(
    path: str | Path,
    manifest: DatasetSplitManifest,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a versioned split manifest atomically.

    Overwrite is disabled by default because changing a frozen test assignment
    invalidates fair comparisons between model versions.
    """

    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Split manifest already exists at '{destination}'. Use a new versioned path instead."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(destination)
    return destination


def load_split_manifest(path: str | Path) -> DatasetSplitManifest:
    """Load and validate a previously frozen baseline split manifest."""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Dataset split manifest must be a JSON object.")
    return DatasetSplitManifest.from_dict(payload)

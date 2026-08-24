"""Dataset-role provenance and overlap guards for MIIRAG experiments.

The same physical dataset may contribute to several workflows, but the same
image identity must never silently cross a frozen evaluation boundary into
training or Human Loop feedback.  These primitives are intentionally storage-
agnostic so campaign, Trainer and evaluation code can share one policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
from typing import Iterable


class DatasetRole(str, Enum):
    ANNOTATION = "annotation"
    BASELINE_TRAIN = "baseline_train"
    BASELINE_VALIDATION = "baseline_validation"
    HUMAN_FEEDBACK = "human_feedback"
    CANDIDATE_TRAIN = "candidate_train"
    FROZEN_EVALUATION = "frozen_evaluation"


TRAINING_ROLES = frozenset(
    {
        DatasetRole.BASELINE_TRAIN,
        DatasetRole.HUMAN_FEEDBACK,
        DatasetRole.CANDIDATE_TRAIN,
    }
)


@dataclass(frozen=True)
class DatasetRoleAssignment:
    dataset_id: str
    path: str
    role: DatasetRole
    item_ids: frozenset[str]
    campaign_id: str | None = None
    model_version: str | None = None
    snapshot_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "path": self.path,
            "role": self.role.value,
            "item_ids": sorted(self.item_ids),
            "campaign_id": self.campaign_id,
            "model_version": self.model_version,
            "snapshot_id": self.snapshot_id,
        }


def canonical_dataset_id(path: str | Path) -> str:
    normalized = str(Path(path).expanduser().resolve(strict=False)).replace("\\", "/").casefold()
    return "dataset-" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


def canonical_item_id(dataset_id: str, rel_path: str) -> str:
    normalized = str(rel_path or "").replace("\\", "/").strip().casefold()
    digest = hashlib.sha256(f"{dataset_id}\0{normalized}".encode("utf-8")).hexdigest()
    return "item-" + digest[:24]


def make_assignment(
    path: str | Path,
    role: DatasetRole | str,
    rel_paths: Iterable[str],
    *,
    campaign_id: str | None = None,
    model_version: str | None = None,
    snapshot_id: str | None = None,
) -> DatasetRoleAssignment:
    dataset_id = canonical_dataset_id(path)
    resolved_role = role if isinstance(role, DatasetRole) else DatasetRole(str(role))
    items = frozenset(canonical_item_id(dataset_id, rel) for rel in rel_paths)
    return DatasetRoleAssignment(
        dataset_id=dataset_id,
        path=str(Path(path).expanduser().resolve(strict=False)),
        role=resolved_role,
        item_ids=items,
        campaign_id=campaign_id,
        model_version=model_version,
        snapshot_id=snapshot_id,
    )


def evaluation_leakage(
    candidate: DatasetRoleAssignment,
    existing: Iterable[DatasetRoleAssignment],
) -> list[str]:
    """Return deterministic leakage reasons; empty means the assignment is safe."""
    reasons: list[str] = []
    for other in existing:
        if candidate.dataset_id != other.dataset_id:
            continue
        overlap = candidate.item_ids.intersection(other.item_ids)
        if not overlap:
            continue
        if candidate.role == DatasetRole.FROZEN_EVALUATION and other.role in TRAINING_ROLES:
            reasons.append(
                f"{len(overlap)} frozen evaluation image(s) already participate in {other.role.value}."
            )
        elif other.role == DatasetRole.FROZEN_EVALUATION and candidate.role in TRAINING_ROLES:
            reasons.append(
                f"{len(overlap)} image(s) are reserved for frozen evaluation and cannot enter {candidate.role.value}."
            )
    return sorted(set(reasons))


def assert_no_evaluation_leakage(
    candidate: DatasetRoleAssignment,
    existing: Iterable[DatasetRoleAssignment],
) -> None:
    reasons = evaluation_leakage(candidate, existing)
    if reasons:
        raise ValueError("Evaluation leakage blocked: " + " ".join(reasons))

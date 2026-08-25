"""Dataset identity, role provenance, compatibility and overlap guards.

Task Barbosa keeps two related concerns in one small policy module:

* ``DatasetIdentity`` describes whether a dataset may join a model-bound Human
  Loop campaign (task, model family, ordered classes, annotation representation).
* ``DatasetRoleAssignment`` records which concrete images participate in
  training/evaluation roles so frozen evaluation data cannot leak into feedback
  or candidate training.

The lightweight assignment API is preserved for existing callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from pathlib import Path
from typing import Iterable, Sequence


class DatasetRole(str, Enum):
    ANNOTATION = "annotation"
    BASELINE_TRAIN = "baseline_train"
    BASELINE_VALIDATION = "baseline_validation"
    HUMAN_FEEDBACK = "human_feedback"
    CANDIDATE_TRAIN = "candidate_train"
    FROZEN_EVALUATION = "frozen_evaluation"

    @property
    def can_collect_feedback(self) -> bool:
        return self in {DatasetRole.ANNOTATION, DatasetRole.HUMAN_FEEDBACK}


TRAINING_ROLES = frozenset(
    {
        DatasetRole.BASELINE_TRAIN,
        DatasetRole.HUMAN_FEEDBACK,
        DatasetRole.CANDIDATE_TRAIN,
    }
)


def canonical_dataset_id(path: str | Path) -> str:
    normalized = str(Path(path).expanduser().resolve(strict=False)).replace("\\", "/").casefold()
    return "dataset-" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class DatasetIdentity:
    """Compatibility contract for one concrete annotation/feedback dataset."""

    dataset_id: str
    path: str
    role: DatasetRole = DatasetRole.ANNOTATION
    task: str = "segmentation"
    model_family: str = "yolo-segmentation"
    class_names: tuple[str, ...] = ("crack",)
    annotation_format: str = "polygon"
    split_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.dataset_id.strip() or not self.path.strip():
            raise ValueError("Dataset identity and path must not be empty.")
        if not self.task.strip() or not self.model_family.strip():
            raise ValueError("Dataset task and model family must not be empty.")
        if not self.class_names or any(not str(name).strip() for name in self.class_names):
            raise ValueError("Dataset class semantics must contain at least one class.")
        if not self.annotation_format.strip():
            raise ValueError("Dataset annotation representation must not be empty.")

    @classmethod
    def for_path(
        cls,
        path: str | Path,
        *,
        role: DatasetRole = DatasetRole.ANNOTATION,
        task: str = "segmentation",
        model_family: str = "yolo-segmentation",
        class_names: Sequence[str] = ("crack",),
        annotation_format: str = "polygon",
        split_digest: str | None = None,
    ) -> "DatasetIdentity":
        resolved = Path(path).expanduser().resolve(strict=False)
        return cls(
            dataset_id=canonical_dataset_id(resolved),
            path=str(resolved),
            role=role,
            task=str(task),
            model_family=str(model_family),
            class_names=tuple(str(item).strip() for item in class_names if str(item).strip()),
            annotation_format=str(annotation_format),
            split_digest=split_digest,
        )

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "path": self.path,
            "role": self.role.value,
            "task": self.task,
            "model_family": self.model_family,
            "class_names": list(self.class_names),
            "annotation_format": self.annotation_format,
            "split_digest": self.split_digest,
        }


def compatibility_errors(reference: DatasetIdentity, candidate: DatasetIdentity) -> tuple[str, ...]:
    """Return deterministic reasons two datasets cannot share a review campaign."""

    errors: list[str] = []
    if candidate.task.casefold() != reference.task.casefold():
        errors.append(f"Task mismatch: expected {reference.task}, got {candidate.task}.")
    if candidate.model_family.casefold() != reference.model_family.casefold():
        errors.append(
            f"Model family mismatch: expected {reference.model_family}, got {candidate.model_family}."
        )
    if tuple(name.casefold() for name in candidate.class_names) != tuple(
        name.casefold() for name in reference.class_names
    ):
        errors.append("Class map mismatch: campaign datasets must use the same ordered classes.")
    if candidate.annotation_format.casefold() != reference.annotation_format.casefold():
        errors.append(
            "Annotation representation mismatch: campaign datasets must use the same annotation format."
        )
    if not candidate.role.can_collect_feedback:
        errors.append(
            f"Dataset role '{candidate.role.value}' is isolated from Human Loop feedback collection."
        )
    return tuple(errors)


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

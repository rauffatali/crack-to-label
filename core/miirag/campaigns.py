"""Durable model-bound Human Loop review campaigns.

A campaign belongs to one model version, not one dataset. Compatible datasets
may be enrolled over time while every feedback record retains dataset provenance.
The campaign file lives with the model registry (the experiment workspace), so
changing the dataset currently open in Annotator does not change lifecycle state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Sequence
from uuid import uuid4

from .dataset_roles import DatasetIdentity, DatasetRole, compatibility_errors
from .workspace_lock import shared_workspace_lock


SCHEMA_VERSION = 3
ACTIVE = "active"
FEEDBACK_READY = "feedback_ready"
FROZEN = "frozen"
COMPLETED = "completed"
_ACTIVE_STATUSES = {ACTIVE, FEEDBACK_READY}
_DEFAULT_ELIGIBLE_OUTCOMES = ("accepted", "corrected", "rejected", "redrawn")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_classes(values: Sequence[str]) -> tuple[str, ...]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw or "").strip()
        key = value.casefold()
        if value and key not in seen:
            output.append(value)
            seen.add(key)
    return tuple(output)


def _normalise_outcomes(values: Sequence[str]) -> tuple[str, ...]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw or "").strip().casefold()
        if value and value not in seen:
            output.append(value)
            seen.add(value)
    return tuple(output)


@dataclass(frozen=True)
class CampaignDataset:
    dataset_id: str
    path: str
    class_names: tuple[str, ...]
    enrolled_at: str
    task: str = "segmentation"
    model_family: str = "yolo-segmentation"
    annotation_format: str = "polygon"

    def identity(self) -> DatasetIdentity:
        return DatasetIdentity(
            dataset_id=self.dataset_id,
            path=self.path,
            role=DatasetRole.ANNOTATION,
            task=self.task,
            model_family=self.model_family,
            class_names=self.class_names,
            annotation_format=self.annotation_format,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "path": self.path,
            "class_names": list(self.class_names),
            "enrolled_at": self.enrolled_at,
            "task": self.task,
            "model_family": self.model_family,
            "annotation_format": self.annotation_format,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CampaignDataset":
        return cls(
            dataset_id=str(value["dataset_id"]),
            path=str(value["path"]),
            class_names=_normalise_classes(list(value.get("class_names") or [])),
            enrolled_at=str(value["enrolled_at"]),
            task=str(value.get("task") or "segmentation"),
            model_family=str(value.get("model_family") or "yolo-segmentation"),
            annotation_format=str(value.get("annotation_format") or "polygon"),
        )


@dataclass(frozen=True)
class ReviewCampaign:
    campaign_id: str
    model_version: str
    model_family: str
    task: str
    feedback_target: int
    class_names: tuple[str, ...]
    status: str
    created_at: str
    datasets: tuple[CampaignDataset, ...] = field(default_factory=tuple)
    completed_at: str | None = None
    minimum_corrected: int = 0
    eligible_outcomes: tuple[str, ...] = _DEFAULT_ELIGIBLE_OUTCOMES
    annotation_format: str = "polygon"

    def __post_init__(self) -> None:
        # Rejected images are mandatory negative supervision for every Human
        # Loop campaign, including campaigns restored from older schemas.
        object.__setattr__(
            self,
            "eligible_outcomes",
            _normalise_outcomes((*self.eligible_outcomes, "rejected")),
        )
        if not self.campaign_id.strip() or not self.model_version.strip():
            raise ValueError("Campaign and model identifiers must not be empty.")
        if self.feedback_target <= 0:
            raise ValueError("Campaign feedback target must be positive.")
        if self.minimum_corrected < 0 or self.minimum_corrected > self.feedback_target:
            raise ValueError("Campaign minimum_corrected must be between zero and the feedback target.")
        if self.status not in {ACTIVE, FEEDBACK_READY, FROZEN, COMPLETED}:
            raise ValueError("Campaign status is invalid.")
        if self.task != "segmentation":
            raise ValueError("Task Barbosa campaigns currently support segmentation review only.")
        if not self.class_names:
            raise ValueError("Campaign class semantics must not be empty.")
        if not self.annotation_format.strip():
            raise ValueError("Campaign annotation representation must not be empty.")
        if not self.eligible_outcomes:
            raise ValueError("Campaign must define at least one eligible feedback outcome.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.campaign_id,
            "model_version": self.model_version,
            "model_family": self.model_family,
            "task": self.task,
            "feedback_target": self.feedback_target,
            "minimum_corrected": self.minimum_corrected,
            "eligible_outcomes": list(self.eligible_outcomes),
            "annotation_format": self.annotation_format,
            "class_names": list(self.class_names),
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "datasets": [item.to_dict() for item in self.datasets],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ReviewCampaign":
        version = int(value.get("schema_version", 1) or 1)
        if version not in {1, 2, SCHEMA_VERSION}:
            raise ValueError("Review campaign schema is incompatible.")
        return cls(
            campaign_id=str(value["campaign_id"]),
            model_version=str(value["model_version"]),
            model_family=str(value.get("model_family") or "yolo-segmentation"),
            task=str(value.get("task") or "segmentation"),
            feedback_target=int(value["feedback_target"]),
            minimum_corrected=int(value.get("minimum_corrected", 0) or 0),
            eligible_outcomes=_normalise_outcomes(
                [
                    *list(value.get("eligible_outcomes") or _DEFAULT_ELIGIBLE_OUTCOMES),
                    "rejected",
                ]
            ),
            annotation_format=str(value.get("annotation_format") or "polygon"),
            class_names=_normalise_classes(list(value.get("class_names") or [])),
            status=str(value.get("status") or ACTIVE),
            created_at=str(value["created_at"]),
            completed_at=None if value.get("completed_at") is None else str(value["completed_at"]),
            datasets=tuple(CampaignDataset.from_dict(dict(item)) for item in list(value.get("datasets") or [])),
        )


class ReviewCampaignStore:
    """Atomic campaign persistence rooted in the model experiment workspace."""

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace)
        self.root = self.workspace / "campaigns"
        self._lock = shared_workspace_lock(self.workspace)

    @property
    def active_path(self) -> Path:
        return self.root / "active.json"

    def _write(self, campaign: ReviewCampaign, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(campaign.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)

    def active(self) -> ReviewCampaign | None:
        with self._lock:
            if not self.active_path.is_file():
                return None
            try:
                payload = json.loads(self.active_path.read_text(encoding="utf-8"))
                campaign = ReviewCampaign.from_dict(dict(payload))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return None
            return campaign if campaign.status in _ACTIVE_STATUSES else None

    def start(
        self,
        *,
        model_version: str,
        model_family: str,
        feedback_target: int,
        class_names: Sequence[str],
        dataset_path: str | Path,
        task: str = "segmentation",
        campaign_id: str | None = None,
        minimum_corrected: int = 0,
        eligible_outcomes: Sequence[str] = _DEFAULT_ELIGIBLE_OUTCOMES,
        annotation_format: str = "polygon",
    ) -> ReviewCampaign:
        with self._lock:
            existing = self.active()
            if existing is not None:
                if existing.model_version == str(model_version):
                    return self.enroll_dataset(
                        existing.campaign_id,
                        dataset_path,
                        class_names,
                        task=task,
                        model_family=model_family,
                        annotation_format=annotation_format,
                    )
                raise ValueError(
                    f"Campaign '{existing.campaign_id}' is still active for model '{existing.model_version}'."
                )
            classes = _normalise_classes(class_names)
            resolved_model_family = str(model_family)
            dataset = CampaignDataset(
                dataset_id=DatasetIdentity.for_path(dataset_path).dataset_id,
                path=str(Path(dataset_path).expanduser().resolve(strict=False)),
                class_names=classes,
                enrolled_at=_now(),
                task=str(task),
                model_family=resolved_model_family,
                annotation_format=str(annotation_format),
            )
            campaign = ReviewCampaign(
                campaign_id=str(campaign_id or f"campaign-{uuid4().hex[:12]}"),
                model_version=str(model_version),
                model_family=resolved_model_family,
                task=str(task),
                feedback_target=int(feedback_target),
                minimum_corrected=int(minimum_corrected),
                eligible_outcomes=_normalise_outcomes(eligible_outcomes),
                annotation_format=str(annotation_format),
                class_names=classes,
                status=ACTIVE,
                created_at=_now(),
                datasets=(dataset,),
            )
            self._write(campaign, self.active_path)
            return campaign

    def compatibility(
        self,
        campaign: ReviewCampaign,
        *,
        dataset_path: str | Path,
        class_names: Sequence[str],
        task: str = "segmentation",
        model_family: str | None = None,
        annotation_format: str = "polygon",
    ) -> dict[str, Any]:
        reasons: list[str] = []
        if campaign.status not in _ACTIVE_STATUSES:
            reasons.append("This review campaign is no longer active.")
        reference = DatasetIdentity(
            dataset_id="campaign-reference",
            path=campaign.datasets[0].path if campaign.datasets else ".",
            role=DatasetRole.ANNOTATION,
            task=campaign.task,
            model_family=campaign.model_family,
            class_names=campaign.class_names,
            annotation_format=campaign.annotation_format,
        )
        candidate = DatasetIdentity.for_path(
            dataset_path,
            role=DatasetRole.ANNOTATION,
            task=str(task),
            model_family=str(model_family or campaign.model_family),
            class_names=_normalise_classes(class_names),
            annotation_format=str(annotation_format),
        )
        reasons.extend(compatibility_errors(reference, candidate))
        return {
            "compatible": not reasons,
            "reasons": reasons,
            "dataset_id": candidate.dataset_id,
            "already_enrolled": any(item.dataset_id == candidate.dataset_id for item in campaign.datasets),
        }

    def enroll_dataset(
        self,
        campaign_id: str,
        dataset_path: str | Path,
        class_names: Sequence[str],
        *,
        task: str = "segmentation",
        model_family: str | None = None,
        annotation_format: str = "polygon",
    ) -> ReviewCampaign:
        with self._lock:
            campaign = self.active()
            if campaign is None or campaign.campaign_id != str(campaign_id):
                raise ValueError("The requested review campaign is not active.")
            result = self.compatibility(
                campaign,
                dataset_path=dataset_path,
                class_names=class_names,
                task=task,
                model_family=model_family,
                annotation_format=annotation_format,
            )
            if not result["compatible"]:
                raise ValueError("Dataset is not compatible with this campaign: " + " ".join(result["reasons"]))
            if result["already_enrolled"]:
                return campaign
            dataset = CampaignDataset(
                dataset_id=str(result["dataset_id"]),
                path=str(Path(dataset_path).expanduser().resolve(strict=False)),
                class_names=_normalise_classes(class_names),
                enrolled_at=_now(),
                task=str(task),
                model_family=str(model_family or campaign.model_family),
                annotation_format=str(annotation_format),
            )
            updated = ReviewCampaign(
                **{
                    **campaign.__dict__,
                    "datasets": (*campaign.datasets, dataset),
                }
            )
            self._write(updated, self.active_path)
            return updated

    def mark_feedback_ready(self, campaign_id: str) -> ReviewCampaign:
        with self._lock:
            campaign = self.active()
            if campaign is None or campaign.campaign_id != str(campaign_id):
                raise ValueError("The requested review campaign is not active.")
            if campaign.status == FEEDBACK_READY:
                return campaign
            ready = ReviewCampaign(**{**campaign.__dict__, "status": FEEDBACK_READY})
            self._write(ready, self.active_path)
            return ready

    def freeze(self, campaign_id: str) -> ReviewCampaign:
        return self._finish(campaign_id, FROZEN)

    def complete(self, campaign_id: str) -> ReviewCampaign:
        return self._finish(campaign_id, COMPLETED)

    def _finish(self, campaign_id: str, status: str) -> ReviewCampaign:
        with self._lock:
            campaign = self.active()
            if campaign is None or campaign.campaign_id != str(campaign_id):
                raise ValueError("The requested review campaign is not active.")
            finished = ReviewCampaign(
                **{
                    **campaign.__dict__,
                    "status": status,
                    "completed_at": _now(),
                }
            )
            archive = self.root / f"{finished.campaign_id}.json"
            self._write(finished, archive)
            self.active_path.unlink(missing_ok=True)
            return finished


def feedback_counts_by_dataset(campaign: ReviewCampaign, records: Iterable[Any]) -> dict[str, int]:
    counts = {dataset.dataset_id: 0 for dataset in campaign.datasets}
    for record in records:
        if str(getattr(record, "campaign_id", "") or "") != campaign.campaign_id:
            continue
        dataset_id = str(getattr(record, "dataset_id", "") or "")
        if dataset_id in counts:
            counts[dataset_id] += 1
    return counts

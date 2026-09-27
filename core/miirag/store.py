"""Local persistence and threshold management for MIIRAG feedback records.

JSONL keeps raw feedback auditable, while immutable batch manifests reserve exact
records for adaptation.  Task Barbosa adds an optional campaign filter: existing
single-dataset/model pools remain valid, while a model-bound campaign can freeze
only the feedback collected inside that campaign across enrolled datasets.

Campaign feedback is append-only for audit, but lifecycle counters and training
batches use one authoritative record per (campaign, dataset, image). The latest
review for an image wins until the image is frozen into an immutable batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from .domain import FeedbackRecord, HumanLoopConfig
from .workspace_lock import shared_workspace_lock


_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_component(value: str) -> str:
    """
    Sanitize a path component and append a hash derived from its original value.

    Args:
        value: The value to sanitize.

    Returns:
        The sanitized path component with a uniqueness-preserving hash suffix.

    Raises:
        ValueError: If the value is empty or contains only whitespace.
    """
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Model version must not be empty.")
    cleaned = _SAFE_COMPONENT_RE.sub("-", raw).strip("-._") or "model"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:80]}-{digest}"


def _normalise_image_id(value: str) -> str:
    """Normalize an image identifier while preserving case-sensitive dataset identity.

    Returns:
        The identifier with backslashes converted to forward slashes and leading
        whitespace or slashes removed.
    """

    return str(value or "").replace("\\", "/").strip().lstrip("/")


def _authoritative_key(record: FeedbackRecord) -> tuple[str, ...]:
    """Return the lifecycle identity used for latest-review-wins projection.

    New campaign records always carry campaign_id + dataset_id, so the same
    relative path in two enrolled datasets stays distinct. Legacy records lack
    that identity; they intentionally remain session-distinct for backwards
    compatibility rather than being deduplicated on an ambiguous image path.
    """

    if record.campaign_id is not None and record.dataset_id is not None:
        return (
            "campaign-image",
            str(record.campaign_id),
            str(record.dataset_id),
            _normalise_image_id(record.image_id),
        )
    return ("legacy-session", record.feedback_session_id)


@dataclass(frozen=True)
class FeedbackPoolStatus:
    model_version: str
    total_records: int
    available_records: int
    eligible_records: int
    corrected_records: int
    threshold: int
    minimum_corrected: int
    enabled: bool
    campaign_id: str | None = None

    @property
    def ready(self) -> bool:
        return (
            self.enabled
            and self.eligible_records >= self.threshold
            and self.corrected_records >= self.minimum_corrected
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "campaign_id": self.campaign_id,
            "total_records": self.total_records,
            "available_records": self.available_records,
            "eligible_records": self.eligible_records,
            "corrected_records": self.corrected_records,
            "threshold": self.threshold,
            "minimum_corrected": self.minimum_corrected,
            "enabled": self.enabled,
            "ready": self.ready,
        }


@dataclass(frozen=True)
class FrozenFeedbackBatch:
    batch_id: str
    model_version: str
    created_at: datetime
    feedback_session_ids: tuple[str, ...]
    threshold: int
    corrected_records: int
    campaign_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "model_version": self.model_version,
            "campaign_id": self.campaign_id,
            "created_at": self.created_at.isoformat(),
            "feedback_session_ids": list(self.feedback_session_ids),
            "threshold": self.threshold,
            "corrected_records": self.corrected_records,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FrozenFeedbackBatch":
        return cls(
            batch_id=str(value["batch_id"]),
            model_version=str(value["model_version"]),
            campaign_id=None if value.get("campaign_id") is None else str(value["campaign_id"]),
            created_at=datetime.fromisoformat(str(value["created_at"])),
            feedback_session_ids=tuple(str(item) for item in value["feedback_session_ids"]),
            threshold=int(value["threshold"]),
            corrected_records=int(value["corrected_records"]),
        )


class FeedbackStore:
    """Persist feedback history and freeze authoritative threshold batches."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.records_dir = self.root / "records"
        self.batches_dir = self.root / "batches"
        self._lock = shared_workspace_lock(self.root, component="feedback")

    def _records_path(self, model_version: str) -> Path:
        return self.records_dir / f"{_safe_component(model_version)}.jsonl"

    def _batch_dir(self, model_version: str) -> Path:
        """Return the directory used to store frozen batch manifests for a model version.

        Parameters:
            model_version (str): Model version identifying the batch directory.

        Returns:
            Path: Path to the model version's batch directory.
        """
        return self.batches_dir / _safe_component(model_version)

    def _cancelled_campaign_ids(self) -> set[str]:
        """Return campaign ids explicitly retired by the user.

        Cancellation markers live beside the feedback store so raw JSONL history
        remains append-only and auditable while lifecycle projections and future
        adaptation batches ignore cancelled work.
        """

        root = self.root.parent / "campaign_cancellations"
        if not root.is_dir():
            return set()
        cancelled: set[str] = set()
        for path in root.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            campaign_id = str(payload.get("campaign_id") or "").strip()
            if campaign_id:
                cancelled.add(campaign_id)
        return cancelled

    def append(self, record: FeedbackRecord) -> None:
        """Append raw audit history without rewriting previous image reviews."""

        with self._lock:
            path = self._records_path(record.model_version)
            path.parent.mkdir(parents=True, exist_ok=True)
            if any(existing.feedback_session_id == record.feedback_session_id for existing in self.records(record.model_version)):
                raise ValueError(f"Feedback session '{record.feedback_session_id}' already exists.")
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")))
                handle.write("\n")

    def append_if_open(
        self,
        record: FeedbackRecord,
        config: HumanLoopConfig,
        *,
        campaign_id: str | None = None,
    ) -> tuple[FeedbackPoolStatus, bool]:
        """
        Atomically append a feedback record while the configured campaign gate remains open.

        Parameters:
            campaign_id (str | None): Optional campaign identifier used to determine the
                feedback pool; defaults to the record's campaign.

        Returns:
            tuple[FeedbackPoolStatus, bool]: The resulting pool status and whether the
            record was appended.
        """

        with self._lock:
            effective_campaign = campaign_id if campaign_id is not None else record.campaign_id
            before = self.status(record.model_version, config, campaign_id=effective_campaign)
            if before.ready:
                return before, False
            self.append(record)
            after = self.status(record.model_version, config, campaign_id=effective_campaign)
            return after, True

    def records(self, model_version: str) -> list[FeedbackRecord]:
        """Return immutable append-only raw history for audit."""

        with self._lock:
            path = self._records_path(model_version)
            if not path.exists():
                return []
            output: list[FeedbackRecord] = []
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        output.append(FeedbackRecord.from_dict(json.loads(line)))
                    except Exception as exc:
                        raise ValueError(f"Invalid feedback record in {path} at line {line_number}.") from exc
            return output

    def frozen_batches(self, model_version: str) -> list[FrozenFeedbackBatch]:
        with self._lock:
            directory = self._batch_dir(model_version)
            if not directory.exists():
                return []
            batches: list[FrozenFeedbackBatch] = []
            for path in sorted(directory.glob("*.json")):
                with path.open("r", encoding="utf-8") as handle:
                    batches.append(FrozenFeedbackBatch.from_dict(json.load(handle)))
            return sorted(batches, key=lambda item: (item.created_at, item.batch_id))

    def _assigned_session_ids(self, model_version: str) -> set[str]:
        """Collect the feedback session identifiers reserved by frozen batches for a model version.

        Parameters:
            model_version (str): Model version whose frozen batches are inspected.

        Returns:
            set[str]: Session identifiers assigned to frozen batches.
        """
        assigned: set[str] = set()
        for batch in self.frozen_batches(model_version):
            assigned.update(batch.feedback_session_ids)
        return assigned

    def authoritative_records(
        self,
        model_version: str,
        *,
        campaign_id: str | None = None,
        include_assigned: bool = False,
    ) -> list[FeedbackRecord]:
        """Select the latest authoritative review for each campaign, dataset, and image.

        Parameters:
            model_version (str): Model version whose feedback history is projected.
            campaign_id (str | None): Optional campaign used to filter records.
            include_assigned (bool): Whether to include records already assigned to a frozen batch.

        Returns:
            list[FeedbackRecord]: Authoritative feedback records in their original history order.
        """

        with self._lock:
            records = self.records(model_version)
            cancelled_campaigns = self._cancelled_campaign_ids()
            if cancelled_campaigns:
                records = [
                    record
                    for record in records
                    if record.campaign_id is None or str(record.campaign_id) not in cancelled_campaigns
                ]
            if campaign_id is not None:
                records = [record for record in records if record.campaign_id == str(campaign_id)]

            assigned_ids = self._assigned_session_ids(model_version)
            assigned_keys = {
                _authoritative_key(record)
                for record in records
                if record.feedback_session_id in assigned_ids
            }

            latest: dict[tuple[str, ...], tuple[int, FeedbackRecord]] = {}
            for index, record in enumerate(records):
                key = _authoritative_key(record)
                if not include_assigned and (
                    record.feedback_session_id in assigned_ids or key in assigned_keys
                ):
                    continue
                latest[key] = (index, record)

            return [
                record
                for _index, record in sorted(latest.values(), key=lambda item: item[0])
            ]

    def available_records(
        self,
        model_version: str,
        *,
        campaign_id: str | None = None,
    ) -> list[FeedbackRecord]:
        """Return unfrozen authoritative feedback eligible for lifecycle use."""

        return self.authoritative_records(
            model_version,
            campaign_id=campaign_id,
            include_assigned=False,
        )

    def status(
        self,
        model_version: str,
        config: HumanLoopConfig,
        *,
        campaign_id: str | None = None,
    ) -> FeedbackPoolStatus:
        """
        Compute the current feedback pool status for a model and optional campaign.

        Parameters:
            model_version (str): Model version whose feedback records are evaluated.
            config (HumanLoopConfig): Threshold and eligibility settings for the feedback pool.
            campaign_id (str | None): Optional campaign used to scope the records.

        Returns:
            FeedbackPoolStatus: Pool counts, thresholds, campaign scope, and enablement state.
        """
        with self._lock:
            all_records = self.records(model_version)
            cancelled_campaigns = self._cancelled_campaign_ids()
            if cancelled_campaigns:
                all_records = [
                    record
                    for record in all_records
                    if record.campaign_id is None or str(record.campaign_id) not in cancelled_campaigns
                ]
            if campaign_id is not None:
                all_records = [record for record in all_records if record.campaign_id == str(campaign_id)]
            available = self.available_records(model_version, campaign_id=campaign_id)
            eligible = [record for record in available if record.is_training_eligible(config)]
            corrected = [record for record in eligible if record.outcome.is_correction]

            # Lifecycle progress is a bounded gate, not a raw event counter. Old
            # pre-fix workspaces may already contain more than threshold unique
            # eligible reviews. Preserve that evidence in raw history, but never
            # expose or propagate progress such as 12/10.
            eligible_progress = min(len(eligible), config.threshold)
            corrected_progress = min(len(corrected), eligible_progress)
            return FeedbackPoolStatus(
                model_version=model_version,
                campaign_id=campaign_id,
                total_records=len(all_records),
                available_records=len(available),
                eligible_records=eligible_progress,
                corrected_records=corrected_progress,
                threshold=config.threshold,
                minimum_corrected=config.minimum_corrected,
                enabled=config.enabled,
            )

    def freeze_batch(
        self,
        model_version: str,
        config: HumanLoopConfig,
        *,
        batch_id: str | None = None,
        created_at: datetime | None = None,
        campaign_id: str | None = None,
    ) -> FrozenFeedbackBatch:
        """
        Reserve and persist an immutable feedback batch that satisfies the configured gate.

        Parameters:
            model_version (str): Model version whose feedback records are selected.
            config (HumanLoopConfig): Threshold and correction requirements for the batch.
            batch_id (str | None): Optional identifier for the batch.
            created_at (datetime | None): Optional creation timestamp.
            campaign_id (str | None): Optional campaign used to scope record selection.

        Returns:
            FrozenFeedbackBatch: The persisted batch manifest.

        Raises:
            ValueError: If the gate is not ready, the batch identifier is empty or already exists.
            RuntimeError: If a valid threshold-sized batch cannot be constructed or contains duplicate dataset-image identities.
        """

        with self._lock:
            status = self.status(model_version, config, campaign_id=campaign_id)
            if not status.ready:
                raise ValueError(
                    "Feedback threshold is not ready: "
                    f"eligible={status.eligible_records}/{status.threshold}, "
                    f"corrected={status.corrected_records}/{status.minimum_corrected}, "
                    f"enabled={status.enabled}."
                )

            available = self.available_records(model_version, campaign_id=campaign_id)
            eligible = [record for record in available if record.is_training_eligible(config)]
            corrections = [record for record in eligible if record.outcome.is_correction]

            selected_ids = {
                record.feedback_session_id
                for record in corrections[: config.minimum_corrected]
            }
            for record in eligible:
                if len(selected_ids) >= config.threshold:
                    break
                selected_ids.add(record.feedback_session_id)

            selected = [record for record in eligible if record.feedback_session_id in selected_ids]
            selected = selected[: config.threshold]
            correction_count = sum(record.outcome.is_correction for record in selected)
            if len(selected) != config.threshold or correction_count < config.minimum_corrected:
                raise RuntimeError("Unable to construct a feedback batch satisfying the configured gate.")

            campaign_keys = [
                _authoritative_key(record)
                for record in selected
                if record.campaign_id is not None and record.dataset_id is not None
            ]
            if len(campaign_keys) != len(set(campaign_keys)):
                raise RuntimeError("Authoritative feedback selection contains a duplicate dataset image.")

            now = created_at or datetime.now(timezone.utc)
            identifier = batch_id or f"{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
            if not identifier.strip():
                raise ValueError("batch_id must not be empty.")

            batch = FrozenFeedbackBatch(
                batch_id=identifier,
                model_version=model_version,
                campaign_id=campaign_id,
                created_at=now,
                feedback_session_ids=tuple(record.feedback_session_id for record in selected),
                threshold=config.threshold,
                corrected_records=correction_count,
            )

            directory = self._batch_dir(model_version)
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{_safe_component(identifier)}.json"
            if destination.exists():
                raise ValueError(f"Feedback batch '{identifier}' already exists.")
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(batch.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            temporary.replace(destination)
            return batch

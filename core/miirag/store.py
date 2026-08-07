"""Local persistence and threshold management for MIIRAG feedback records.

The store is intentionally file based because Crack-to-Label is a local-first
application.  JSONL keeps raw feedback auditable, while small JSON batch
manifests make threshold freezes reproducible without moving or rewriting the
source records.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any, Iterable
from uuid import uuid4

from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig


_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_component(value: str) -> str:
    """Return a filesystem-safe component with a collision-resistant suffix."""

    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Model version must not be empty.")
    cleaned = _SAFE_COMPONENT_RE.sub("-", raw).strip("-._") or "model"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:80]}-{digest}"


@dataclass(frozen=True)
class FeedbackPoolStatus:
    """Current threshold status for one model-version feedback pool."""

    model_version: str
    total_records: int
    available_records: int
    eligible_records: int
    corrected_records: int
    threshold: int
    minimum_corrected: int
    enabled: bool

    @property
    def ready(self) -> bool:
        """Return whether a new adaptation batch may be frozen."""

        return (
            self.enabled
            and self.eligible_records >= self.threshold
            and self.corrected_records >= self.minimum_corrected
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable status payload."""

        return {
            "model_version": self.model_version,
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
    """Immutable manifest identifying feedback reserved for one adaptation run."""

    batch_id: str
    model_version: str
    created_at: datetime
    feedback_session_ids: tuple[str, ...]
    threshold: int
    corrected_records: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable batch manifest."""

        return {
            "batch_id": self.batch_id,
            "model_version": self.model_version,
            "created_at": self.created_at.isoformat(),
            "feedback_session_ids": list(self.feedback_session_ids),
            "threshold": self.threshold,
            "corrected_records": self.corrected_records,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "FrozenFeedbackBatch":
        """Restore a batch manifest from disk."""

        return cls(
            batch_id=str(value["batch_id"]),
            model_version=str(value["model_version"]),
            created_at=datetime.fromisoformat(str(value["created_at"])),
            feedback_session_ids=tuple(str(item) for item in value["feedback_session_ids"]),
            threshold=int(value["threshold"]),
            corrected_records=int(value["corrected_records"]),
        )


class FeedbackStore:
    """Persist feedback and freeze threshold batches under a local directory.

    Layout::

        <root>/
          records/<safe-model-version>.jsonl
          batches/<safe-model-version>/<batch-id>.json

    Frozen batches reference source records by `feedback_session_id`.  The raw
    JSONL history remains append-only so the audit trail is preserved.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.records_dir = self.root / "records"
        self.batches_dir = self.root / "batches"
        self._lock = threading.RLock()

    def _records_path(self, model_version: str) -> Path:
        return self.records_dir / f"{_safe_component(model_version)}.jsonl"

    def _batch_dir(self, model_version: str) -> Path:
        return self.batches_dir / _safe_component(model_version)

    def append(self, record: FeedbackRecord) -> None:
        """Append one completed record, rejecting duplicate session IDs."""

        with self._lock:
            path = self._records_path(record.model_version)
            path.parent.mkdir(parents=True, exist_ok=True)
            if any(existing.feedback_session_id == record.feedback_session_id for existing in self.records(record.model_version)):
                raise ValueError(f"Feedback session '{record.feedback_session_id}' already exists.")
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")))
                handle.write("\n")

    def records(self, model_version: str) -> list[FeedbackRecord]:
        """Load all feedback records for a model version in append order."""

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
        """Load frozen batch manifests for a model version in creation order."""

        directory = self._batch_dir(model_version)
        if not directory.exists():
            return []
        batches: list[FrozenFeedbackBatch] = []
        for path in sorted(directory.glob("*.json")):
            with path.open("r", encoding="utf-8") as handle:
                batches.append(FrozenFeedbackBatch.from_dict(json.load(handle)))
        return sorted(batches, key=lambda item: (item.created_at, item.batch_id))

    def _assigned_session_ids(self, model_version: str) -> set[str]:
        assigned: set[str] = set()
        for batch in self.frozen_batches(model_version):
            assigned.update(batch.feedback_session_ids)
        return assigned

    def available_records(self, model_version: str) -> list[FeedbackRecord]:
        """Return records that are not already reserved by a frozen batch."""

        assigned = self._assigned_session_ids(model_version)
        return [
            record
            for record in self.records(model_version)
            if record.feedback_session_id not in assigned
        ]

    def status(self, model_version: str, config: HumanLoopConfig) -> FeedbackPoolStatus:
        """Calculate threshold readiness from unassigned feedback records."""

        all_records = self.records(model_version)
        available = self.available_records(model_version)
        eligible = [record for record in available if record.is_training_eligible(config)]
        corrected = [record for record in eligible if record.outcome.is_correction]
        return FeedbackPoolStatus(
            model_version=model_version,
            total_records=len(all_records),
            available_records=len(available),
            eligible_records=len(eligible),
            corrected_records=len(corrected),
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
    ) -> FrozenFeedbackBatch:
        """Reserve one threshold-sized feedback batch for candidate training.

        Corrected/redrawn examples are selected first to guarantee the configured
        minimum correction signal.  Remaining slots are filled in original append
        order from other eligible records.  The resulting manifest is immutable;
        subsequent batches cannot reuse the same feedback sessions.
        """

        with self._lock:
            status = self.status(model_version, config)
            if not status.ready:
                raise ValueError(
                    "Feedback threshold is not ready: "
                    f"eligible={status.eligible_records}/{status.threshold}, "
                    f"corrected={status.corrected_records}/{status.minimum_corrected}, "
                    f"enabled={status.enabled}."
                )

            available = self.available_records(model_version)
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

            # Preserve append order in the manifest even though corrections were
            # prioritised while deciding membership.
            selected = [record for record in eligible if record.feedback_session_id in selected_ids]
            selected = selected[: config.threshold]
            correction_count = sum(record.outcome.is_correction for record in selected)
            if len(selected) != config.threshold or correction_count < config.minimum_corrected:
                raise RuntimeError("Unable to construct a feedback batch satisfying the configured gate.")

            now = created_at or datetime.now(timezone.utc)
            identifier = batch_id or f"{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
            if not identifier.strip():
                raise ValueError("batch_id must not be empty.")

            batch = FrozenFeedbackBatch(
                batch_id=identifier,
                model_version=model_version,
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

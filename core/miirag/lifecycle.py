"""Versioned candidate lifecycle and rollback support for MIIRAG models.

The registry is local and deliberately independent from inference model loading.
It records which checkpoint is candidate/active/superseded/rejected so a
training job never overwrites the model that annotators are currently using.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping

from .workspace_lock import shared_workspace_lock


class ModelVersionStatus(str, Enum):
    """Lifecycle state for one versioned model checkpoint."""

    CANDIDATE = "candidate"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ModelVersionEntry:
    """Persistent metadata describing a model checkpoint known to MIIRAG."""

    version_id: str
    model_family: str
    adapter_id: str
    checkpoint_path: str
    parent_version: str | None
    created_at: datetime
    status: ModelVersionStatus = ModelVersionStatus.CANDIDATE
    metrics: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("version_id", "model_family", "adapter_id", "checkpoint_path"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""

        return {
            "version_id": self.version_id,
            "model_family": self.model_family,
            "adapter_id": self.adapter_id,
            "checkpoint_path": self.checkpoint_path,
            "parent_version": self.parent_version,
            "created_at": self.created_at.isoformat(),
            "status": self.status.value,
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ModelVersionEntry":
        """Restore an entry from registry JSON."""

        return cls(
            version_id=str(value["version_id"]),
            model_family=str(value["model_family"]),
            adapter_id=str(value["adapter_id"]),
            checkpoint_path=str(value["checkpoint_path"]),
            parent_version=None if value.get("parent_version") is None else str(value["parent_version"]),
            created_at=datetime.fromisoformat(str(value["created_at"])),
            status=ModelVersionStatus(str(value["status"])),
            metrics={str(key): float(val) for key, val in dict(value.get("metrics") or {}).items()},
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ModelLifecycleEvent:
    """Audit event describing a promotion, rejection, or rollback."""

    action: str
    version_id: str
    occurred_at: datetime
    previous_active: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "version_id": self.version_id,
            "occurred_at": self.occurred_at.isoformat(),
            "previous_active": self.previous_active,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ModelLifecycleEvent":
        return cls(
            action=str(value["action"]),
            version_id=str(value["version_id"]),
            occurred_at=datetime.fromisoformat(str(value["occurred_at"])),
            previous_active=None if value.get("previous_active") is None else str(value["previous_active"]),
            reason=None if value.get("reason") is None else str(value["reason"]),
        )


class ModelVersionRegistry:
    """Persist model-version state and support safe promotion/rollback."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.path = self.root / "model_registry.json"
        self._lock = shared_workspace_lock(self.root, component="models")

    def _load(self) -> tuple[list[ModelVersionEntry], list[ModelLifecycleEvent]]:
        if not self.path.exists():
            return [], []
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        versions = [ModelVersionEntry.from_dict(item) for item in payload.get("versions", [])]
        history = [ModelLifecycleEvent.from_dict(item) for item in payload.get("history", [])]
        return versions, history

    def _save(self, versions: list[ModelVersionEntry], history: list[ModelLifecycleEvent]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        payload = {
            "versions": [entry.to_dict() for entry in versions],
            "history": [event.to_dict() for event in history],
        }
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(self.path)

    def versions(self) -> tuple[ModelVersionEntry, ...]:
        """Return all registered versions in creation order."""

        with self._lock:
            versions, _ = self._load()
        return tuple(sorted(versions, key=lambda item: (item.created_at, item.version_id)))

    def history(self) -> tuple[ModelLifecycleEvent, ...]:
        """Return lifecycle events in occurrence order."""

        with self._lock:
            _, history = self._load()
        return tuple(sorted(history, key=lambda item: item.occurred_at))

    def get(self, version_id: str) -> ModelVersionEntry:
        """Return one registered version."""

        for entry in self.versions():
            if entry.version_id == version_id:
                return entry
        raise KeyError(f"Unknown model version '{version_id}'.")

    def active(self, model_family: str | None = None) -> ModelVersionEntry | None:
        """Return the active version, optionally scoped to one model family."""

        active = [entry for entry in self.versions() if entry.status is ModelVersionStatus.ACTIVE]
        if model_family is not None:
            family = str(model_family).strip().lower().replace("_", "-")
            active = [
                entry
                for entry in active
                if entry.model_family.strip().lower().replace("_", "-") == family
            ]
        if len(active) > 1 and model_family is None:
            raise RuntimeError("Multiple model families are active; specify model_family.")
        if len(active) > 1:
            raise RuntimeError(f"Multiple active versions exist for model family '{model_family}'.")
        return active[0] if active else None

    def register(self, entry: ModelVersionEntry) -> None:
        """Register a new version without changing the active model."""

        with self._lock:
            versions, history = self._load()
            if any(existing.version_id == entry.version_id for existing in versions):
                raise ValueError(f"Model version '{entry.version_id}' already exists.")
            if entry.status is ModelVersionStatus.ACTIVE:
                family_active = [
                    existing
                    for existing in versions
                    if existing.status is ModelVersionStatus.ACTIVE
                    and existing.model_family == entry.model_family
                ]
                if family_active:
                    raise ValueError(
                        f"Model family '{entry.model_family}' already has an active version; register as candidate then promote."
                    )
            versions.append(entry)
            self._save(versions, history)

    def update_metadata(
        self,
        version_id: str,
        patch: Mapping[str, Any],
    ) -> ModelVersionEntry:
        """Atomically merge metadata for an existing model version."""

        with self._lock:
            versions, history = self._load()
            target = next((entry for entry in versions if entry.version_id == version_id), None)
            if target is None:
                raise KeyError(f"Unknown model version '{version_id}'.")
            updated_entry = replace(
                target,
                metadata={**dict(target.metadata), **dict(patch)},
            )
            updated = [
                updated_entry if entry.version_id == version_id else entry
                for entry in versions
            ]
            self._save(updated, history)
            return updated_entry

    def promote(
        self,
        version_id: str,
        *,
        occurred_at: datetime | None = None,
        reason: str | None = None,
    ) -> ModelVersionEntry:
        """Promote a candidate and supersede the previous active family version."""

        with self._lock:
            versions, history = self._load()
            target = next((entry for entry in versions if entry.version_id == version_id), None)
            if target is None:
                raise KeyError(f"Unknown model version '{version_id}'.")
            if target.status is ModelVersionStatus.REJECTED:
                raise ValueError("A rejected model version cannot be promoted.")
            if target.status is ModelVersionStatus.ACTIVE:
                return target

            previous_active = next(
                (
                    entry
                    for entry in versions
                    if entry.model_family == target.model_family and entry.status is ModelVersionStatus.ACTIVE
                ),
                None,
            )
            updated: list[ModelVersionEntry] = []
            for entry in versions:
                if previous_active is not None and entry.version_id == previous_active.version_id:
                    updated.append(replace(entry, status=ModelVersionStatus.SUPERSEDED))
                elif entry.version_id == target.version_id:
                    updated.append(replace(entry, status=ModelVersionStatus.ACTIVE))
                else:
                    updated.append(entry)

            now = occurred_at or datetime.now(timezone.utc)
            history.append(
                ModelLifecycleEvent(
                    action="promote",
                    version_id=target.version_id,
                    occurred_at=now,
                    previous_active=None if previous_active is None else previous_active.version_id,
                    reason=reason,
                )
            )
            self._save(updated, history)
            return next(entry for entry in updated if entry.version_id == target.version_id)

    def reject(
        self,
        version_id: str,
        *,
        occurred_at: datetime | None = None,
        reason: str | None = None,
    ) -> ModelVersionEntry:
        """Reject a non-active candidate after evaluation failure."""

        with self._lock:
            versions, history = self._load()
            target = next((entry for entry in versions if entry.version_id == version_id), None)
            if target is None:
                raise KeyError(f"Unknown model version '{version_id}'.")
            if target.status is ModelVersionStatus.ACTIVE:
                raise ValueError("The active model cannot be rejected; promote/rollback another version first.")
            if target.status is ModelVersionStatus.REJECTED:
                return target

            updated = [
                replace(entry, status=ModelVersionStatus.REJECTED)
                if entry.version_id == version_id
                else entry
                for entry in versions
            ]
            history.append(
                ModelLifecycleEvent(
                    action="reject",
                    version_id=version_id,
                    occurred_at=occurred_at or datetime.now(timezone.utc),
                    reason=reason,
                )
            )
            self._save(updated, history)
            return next(entry for entry in updated if entry.version_id == version_id)

    def rollback(
        self,
        model_family: str,
        *,
        target_version: str | None = None,
        occurred_at: datetime | None = None,
        reason: str | None = None,
    ) -> ModelVersionEntry:
        """Reactivate a previously superseded version for one model family.

        When `target_version` is omitted, the most recently superseded version is
        selected.  Rejected candidates are never eligible for rollback.
        """

        with self._lock:
            versions, history = self._load()
            current = next(
                (
                    entry
                    for entry in versions
                    if entry.model_family == model_family and entry.status is ModelVersionStatus.ACTIVE
                ),
                None,
            )
            candidates = [
                entry
                for entry in versions
                if entry.model_family == model_family and entry.status is ModelVersionStatus.SUPERSEDED
            ]
            if target_version is not None:
                candidates = [entry for entry in candidates if entry.version_id == target_version]
            if not candidates:
                raise ValueError("No superseded model version is available for rollback.")
            target = sorted(candidates, key=lambda item: (item.created_at, item.version_id))[-1]

            updated: list[ModelVersionEntry] = []
            for entry in versions:
                if current is not None and entry.version_id == current.version_id:
                    updated.append(replace(entry, status=ModelVersionStatus.SUPERSEDED))
                elif entry.version_id == target.version_id:
                    updated.append(replace(entry, status=ModelVersionStatus.ACTIVE))
                else:
                    updated.append(entry)

            history.append(
                ModelLifecycleEvent(
                    action="rollback",
                    version_id=target.version_id,
                    occurred_at=occurred_at or datetime.now(timezone.utc),
                    previous_active=None if current is None else current.version_id,
                    reason=reason,
                )
            )
            self._save(updated, history)
            return next(entry for entry in updated if entry.version_id == target.version_id)

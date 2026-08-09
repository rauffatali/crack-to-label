"""Application-facing orchestration service for the MIIRAG backend.

`HumanLoopService` is the single entry point used by HTTP/background-job code.
It owns the local config file, feedback pool, model registry, and training
capability registry for one dataset-level MIIRAG workspace.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from .adapters import TrainingAdapterRegistry, YOLOSegmentationAdapter
from .domain import FeedbackRecord, HumanLoopConfig
from .feedback_guard import FeedbackSplitGuard
from .lifecycle import ModelVersionRegistry
from .splits import load_split_manifest
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch


DEFAULT_TRAINING_MODEL_FAMILY = "yolo-segmentation"
_REPO_EDMCRACK600_SPLIT = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "miirag"
    / "datasets"
    / "edmcrack600_baseline_split_v1.json"
)


class HumanLoopService:
    """Coordinate MIIRAG state for one local dataset workspace."""

    def __init__(
        self,
        root: str | Path,
        *,
        adapter_registry: TrainingAdapterRegistry | None = None,
        feedback_guard: FeedbackSplitGuard | None = None,
    ) -> None:
        self.root = Path(root)
        self.config_path = self.root / "human_loop_config.json"
        self.feedback_store = FeedbackStore(self.root / "feedback")
        self.model_registry = ModelVersionRegistry(self.root / "models")
        self.adapter_registry = adapter_registry or self._default_adapter_registry()
        self.feedback_guard = feedback_guard or self._discover_feedback_guard()
        self._lock = threading.RLock()

    @staticmethod
    def _default_adapter_registry() -> TrainingAdapterRegistry:
        registry = TrainingAdapterRegistry()
        registry.register(DEFAULT_TRAINING_MODEL_FAMILY, YOLOSegmentationAdapter())
        return registry

    def _split_manifest_candidates(self) -> tuple[Path, ...]:
        """Return local-first frozen baseline manifests that may guard this dataset."""

        candidates: list[Path] = []
        local = self.root / "baseline_split.json"
        if local.is_file():
            candidates.append(local)
        # Existing EdmCrack600 experiments predate dataset-local split persistence.
        # Keep the committed authoritative manifest as a backwards-compatible
        # candidate, but use it only when a registry digest matches exactly.
        if _REPO_EDMCRACK600_SPLIT.is_file():
            candidates.append(_REPO_EDMCRACK600_SPLIT)
        return tuple(candidates)

    def _discover_feedback_guard(self) -> FeedbackSplitGuard | None:
        """Enable train-only feedback from whichever frozen split owns this registry."""

        try:
            registry_digests = {
                str(entry.metadata.get("source_split_digest", "") or "").strip()
                for entry in self.model_registry.versions()
            }
        except (OSError, ValueError):
            return None
        registry_digests.discard("")
        if not registry_digests:
            return None

        for path in self._split_manifest_candidates():
            try:
                manifest = load_split_manifest(path)
            except (OSError, ValueError, KeyError):
                continue
            if manifest.source_digest in registry_digests:
                return FeedbackSplitGuard.from_manifest(manifest)
        return None

    def load_config(self) -> HumanLoopConfig:
        """Load persisted Human Loop settings or return validated safe defaults."""

        if not self.config_path.exists():
            return HumanLoopConfig()
        with self.config_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("MIIRAG Human Loop configuration must be a JSON object.")
        return HumanLoopConfig.from_dict(payload)

    def save_config(self, config: HumanLoopConfig) -> HumanLoopConfig:
        """Persist Human Loop settings atomically and return the saved config."""

        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.config_path.with_suffix(".json.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(config.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            temporary.replace(self.config_path)
        return config

    def capabilities(self) -> dict[str, Any]:
        """Return training capability data without importing/loading model weights."""

        families = self.adapter_registry.supported_families()
        return {
            "human_loop_available": bool(families),
            "supported_training_families": list(families),
            "adapters": {
                family: self.adapter_registry.adapter_for(family).adapter_id
                for family in families
            },
            "feedback_train_split_guard": self.feedback_guard is not None,
            "feedback_split_source_digest": (
                None if self.feedback_guard is None else self.feedback_guard.source_digest
            ),
        }

    def feedback_image_eligible(self, image_id: str) -> bool:
        """Return whether an image may contribute Human Loop adaptation feedback."""

        if self.feedback_guard is None:
            return True
        return self.feedback_guard.is_train(image_id)

    def require_feedback_image_eligible(self, image_id: str) -> None:
        """Raise when feedback would violate the configured baseline split guard."""

        if self.feedback_guard is not None:
            self.feedback_guard.require_train(image_id)

    def append_feedback(self, record: FeedbackRecord) -> FeedbackPoolStatus:
        """Persist one completed review and return the updated pool status."""

        self.require_feedback_image_eligible(record.image_id)
        self.feedback_store.append(record)
        return self.feedback_store.status(record.model_version, self.load_config())

    def feedback_status(self, model_version: str) -> FeedbackPoolStatus:
        """Return current threshold readiness for one model version."""

        return self.feedback_store.status(model_version, self.load_config())

    def freeze_feedback_batch(
        self,
        model_version: str,
        *,
        batch_id: str | None = None,
    ) -> FrozenFeedbackBatch:
        """Freeze the next threshold-sized batch using the persisted config."""

        return self.feedback_store.freeze_batch(
            model_version,
            self.load_config(),
            batch_id=batch_id,
        )

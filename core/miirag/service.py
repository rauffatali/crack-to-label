"""Application-facing orchestration service for the MIIRAG backend.

`HumanLoopService` owns one experiment workspace: model lineage, configuration,
feedback history and frozen batches. Task Barbosa allows that model-bound
workspace to receive provenance-rich feedback from several compatible datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .adapters import TrainingAdapterRegistry, YOLOSegmentationAdapter
from .campaigns import ReviewCampaignStore
from .dataset_roles import canonical_dataset_id
from .domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from .feedback_guard import FeedbackSplitGuard
from .lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from .proposals import PendingProposalStore
from .review_session import complete_review_session
from .splits import load_split_manifest, split_manifest_digest
from .store import FeedbackPoolStatus, FeedbackStore, FrozenFeedbackBatch
from .workspace_lock import shared_workspace_lock


DEFAULT_TRAINING_MODEL_FAMILY = "yolo-segmentation"
_REPO_EDMCRACK600_SPLIT = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "miirag"
    / "datasets"
    / "edmcrack600_baseline_split_v1.json"
)


class HumanLoopService:
    """Coordinate MIIRAG state for one model experiment workspace."""

    def __init__(
        self,
        root: str | Path,
        *,
        adapter_registry: TrainingAdapterRegistry | None = None,
        feedback_guard: FeedbackSplitGuard | None = None,
    ) -> None:
        self.root = Path(root)
        self._lock = shared_workspace_lock(self.root)
        self.config_path = self.root / "human_loop_config.json"
        self.feedback_store = FeedbackStore(self.root / "feedback")
        self.model_registry = ModelVersionRegistry(self.root / "models")
        self.adapter_registry = adapter_registry or self._default_adapter_registry()
        self.feedback_guard = feedback_guard or self._discover_feedback_guard()

    @property
    def experiment_dataset_path(self) -> Path:
        # <dataset>/output/miirag
        return self.root.parent.parent.resolve(strict=False)

    @staticmethod
    def _default_adapter_registry() -> TrainingAdapterRegistry:
        registry = TrainingAdapterRegistry()
        registry.register(DEFAULT_TRAINING_MODEL_FAMILY, YOLOSegmentationAdapter())
        return registry

    def _split_manifest_candidates(self) -> tuple[Path, ...]:
        """Return trusted baseline split evidence in deterministic preference order.

        Trainer-adopted baselines may use a configured split outside the legacy
        workspace/repository locations. Adoption persists that resolved path in
        model metadata so later service instances can reconstruct the train-only
        feedback guard without re-reading mutable project configuration.
        """

        candidates: list[Path] = []
        seen: set[Path] = set()

        def add(path: Path) -> None:
            candidate = Path(path).expanduser()
            if not candidate.is_absolute():
                return
            try:
                resolved = candidate.resolve(strict=False)
            except OSError:
                return
            if resolved in seen or not resolved.is_file():
                return
            seen.add(resolved)
            candidates.append(resolved)

        add((self.root / "baseline_split.json").resolve(strict=False))
        try:
            versions = self.model_registry.versions()
        except (OSError, ValueError):
            versions = ()
        for entry in versions:
            raw = str(entry.metadata.get("source_split_manifest", "") or "").strip()
            if raw:
                add(Path(raw))
        add(_REPO_EDMCRACK600_SPLIT.resolve(strict=False))
        return tuple(candidates)

    def _discover_feedback_guard(self) -> FeedbackSplitGuard | None:
        try:
            versions = self.model_registry.versions()
        except (OSError, ValueError):
            return None

        exact_assignments: set[tuple[str, str]] = set()
        legacy_source_digests: set[str] = set()
        for entry in versions:
            source_digest = str(
                entry.metadata.get("source_split_digest", "") or ""
            ).strip()
            assignment_digest = str(
                entry.metadata.get("source_split_manifest_digest", "") or ""
            ).strip()
            if not source_digest:
                continue
            if assignment_digest:
                exact_assignments.add((source_digest, assignment_digest))
            else:
                # Preserve pre-existing workspaces that only recorded the source
                # inventory digest. New Trainer adoptions always use the exact
                # semantic assignment digest above.
                legacy_source_digests.add(source_digest)

        if not exact_assignments and not legacy_source_digests:
            return None

        for path in self._split_manifest_candidates():
            try:
                manifest = load_split_manifest(path)
            except (OSError, ValueError, KeyError):
                continue
            assignment = split_manifest_digest(manifest)
            if (
                (manifest.source_digest, assignment) in exact_assignments
                or manifest.source_digest in legacy_source_digests
            ):
                return FeedbackSplitGuard.from_manifest(manifest)
        return None

    def load_config(self) -> HumanLoopConfig:
        with self._lock:
            if not self.config_path.exists():
                return HumanLoopConfig()
            with self.config_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("MIIRAG Human Loop configuration must be a JSON object.")
            return HumanLoopConfig.from_dict(payload)

    def save_config(self, config: HumanLoopConfig) -> HumanLoopConfig:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = self.config_path.with_suffix(".json.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(config.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            temporary.replace(self.config_path)
        return config

    def _feedback_config(self, campaign_id: str | None) -> HumanLoopConfig:
        """Resolve the immutable policy for an active campaign when available."""
        current = self.load_config()
        if not campaign_id:
            return current
        campaign = ReviewCampaignStore(self.root).active()
        if campaign is None or campaign.campaign_id != str(campaign_id):
            return current
        return HumanLoopConfig(
            enabled=True,
            threshold=campaign.feedback_target,
            eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
            minimum_corrected=campaign.minimum_corrected,
            manual_promotion=current.manual_promotion,
        )

    def capabilities(self) -> dict[str, Any]:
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
            "multi_dataset_campaigns": True,
        }

    def replace_active_baseline(
        self,
        entry: ModelVersionEntry,
        *,
        reason: str = "Replaced Human Loop baseline with another verified Trainer run",
    ) -> ModelVersionEntry:
        """Replace the active baseline while preserving old evidence and lineage.

        This operation intentionally closes the current review campaign/session,
        clears only unresolved proposals, registers the new checkpoint as a
        candidate, then promotes it through the normal lineage registry. Existing
        feedback and archived campaign files remain untouched. Frozen Trainer
        handoffs/candidates are rejected by the API before this method is called.
        """

        with self._lock:
            current = self.model_registry.active(DEFAULT_TRAINING_MODEL_FAMILY)
            if current is None:
                raise ValueError("No active Human Loop baseline exists to replace.")
            if entry.model_family != current.model_family:
                raise ValueError("A replacement baseline must use the active model family.")
            if entry.status is not ModelVersionStatus.CANDIDATE:
                raise ValueError("A replacement baseline must be registered as a candidate before promotion.")

            versions = self.model_registry.versions()
            if any(item.version_id == entry.version_id for item in versions):
                raise ValueError(f"Model version '{entry.version_id}' already exists.")
            if any(item.status is ModelVersionStatus.CANDIDATE for item in versions):
                raise ValueError("Resolve the current candidate before replacing the baseline.")

            campaign_store = ReviewCampaignStore(self.root)
            campaign = campaign_store.active()
            if campaign is not None and campaign.model_version != current.version_id:
                raise ValueError(
                    "The active review campaign is already inconsistent with the active model; repair the lifecycle before replacing the baseline."
                )

            # Close review state before switching the active model. If a later
            # registry write fails, the old model remains active and the user can
            # safely start a fresh campaign; we never leave a campaign bound to a
            # different active model.
            complete_review_session(self.root, reason="baseline-replaced")
            if campaign is not None:
                campaign_store.complete(campaign.campaign_id)
            PendingProposalStore(self.root / "proposals").clear()

            self.model_registry.register(entry)
            return self.model_registry.promote(entry.version_id, reason=reason)

    def feedback_image_eligible(
        self,
        image_id: str,
        *,
        dataset_id: str | None = None,
    ) -> bool:
        """Return whether an image may contribute Human Loop feedback.

        The frozen baseline split guard applies to the experiment's original
        dataset. A separately enrolled compatible dataset has no membership in
        that split; campaign compatibility/evaluation-role guards govern it.
        """
        if self.feedback_guard is None:
            return True
        if dataset_id and dataset_id != canonical_dataset_id(self.experiment_dataset_path):
            return True
        return self.feedback_guard.is_train(image_id)

    def require_feedback_image_eligible(
        self,
        image_id: str,
        *,
        dataset_id: str | None = None,
    ) -> None:
        """
        Require an image to belong to the protected training split when applicable.
        
        Parameters:
            image_id (str): Identifier of the image to check.
            dataset_id (str | None): Dataset identifier associated with the image.
        """
        if self.feedback_guard is None:
            return
        if dataset_id and dataset_id != canonical_dataset_id(self.experiment_dataset_path):
            return
        self.feedback_guard.require_train(image_id)

    def append_feedback_if_open(
        self,
        record: FeedbackRecord,
        *,
        config: HumanLoopConfig | None = None,
    ) -> tuple[FeedbackPoolStatus, bool]:
        """
        Append a feedback record while the associated feedback gate remains open.
        
        Parameters:
        	record (FeedbackRecord): Feedback record to append.
        	config (HumanLoopConfig | None): Optional configuration to use instead of the campaign configuration.
        
        Returns:
        	tuple[FeedbackPoolStatus, bool]: The updated feedback-pool status and whether the record was appended.
        """

        with self._lock:
            self.require_feedback_image_eligible(record.image_id, dataset_id=record.dataset_id)
            effective_config = config or self._feedback_config(record.campaign_id)
            status, appended = self.feedback_store.append_if_open(
                record,
                effective_config,
                campaign_id=record.campaign_id,
            )
            if record.campaign_id and appended and status.ready:
                campaign_store = ReviewCampaignStore(self.root)
                campaign = campaign_store.active()
                if campaign is not None and campaign.campaign_id == record.campaign_id:
                    campaign_store.mark_feedback_ready(record.campaign_id)
            return status, appended

    def append_feedback(self, record: FeedbackRecord) -> FeedbackPoolStatus:
        """
        Persist one feedback record while the feedback target remains open.
        
        Returns:
            FeedbackPoolStatus: The updated feedback-pool status.
        
        Raises:
            ValueError: If the feedback target has already reached its limit.
        """

        status, appended = self.append_feedback_if_open(record)
        if not appended:
            raise ValueError(
                "The feedback target is already reached. Prepare the next model instead of adding more campaign feedback."
            )
        return status

    def feedback_status(
        self,
        model_version: str,
        *,
        campaign_id: str | None = None,
    ) -> FeedbackPoolStatus:
        """
        Get the current feedback-pool status for a model version.
        
        Parameters:
        	model_version (str): Identifier of the model version.
        	campaign_id (str | None): Optional campaign identifier used to resolve the feedback configuration.
        
        Returns:
        	FeedbackPoolStatus: Current feedback-pool status for the model version.
        """
        with self._lock:
            return self.feedback_store.status(
                model_version,
                self._feedback_config(campaign_id),
                campaign_id=campaign_id,
            )

    def freeze_feedback_batch(
        self,
        model_version: str,
        *,
        batch_id: str | None = None,
        campaign_id: str | None = None,
    ) -> FrozenFeedbackBatch:
        """
        Freeze and return a feedback batch for a model version.
        
        Parameters:
        	model_version (str): Identifier of the model version whose feedback batch is frozen.
        	batch_id (str | None): Optional identifier for the batch.
        	campaign_id (str | None): Optional campaign identifier used to resolve feedback settings.
        
        Returns:
        	FrozenFeedbackBatch: The frozen feedback batch.
        """
        with self._lock:
            return self.feedback_store.freeze_batch(
                model_version,
                self._feedback_config(campaign_id),
                batch_id=batch_id,
                campaign_id=campaign_id,
            )
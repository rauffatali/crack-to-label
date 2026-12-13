"""
Server-side singleton session state for the crack-to-label web backend.
"""

from __future__ import annotations

import logging
import threading
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .services.review_cache import ReviewReadCache


logger = logging.getLogger(__name__)


# Keep enough terminal history for normal HTTP/WebSocket polling while
# preventing process-lifetime growth. Queued/running entries never count
# toward this bound and are never evicted.
MAX_RETAINED_TERMINAL_JOBS = 64


def _prune_terminal_jobs(registry: Dict[str, Dict]) -> None:
    terminal_ids = [
        job_id
        for job_id, entry in registry.items()
        if bool(entry.get("done", False))
    ]
    excess = len(terminal_ids) - MAX_RETAINED_TERMINAL_JOBS
    for job_id in terminal_ids[: max(0, excess)]:
        registry.pop(job_id, None)


def _update_existing_job(
    registry: Dict[str, Dict], job_id: str, updates: Dict[str, Any]
) -> bool:
    entry = registry.get(job_id)
    if entry is None:
        return False
    was_done = bool(entry.get("done", False))
    entry.update(updates)
    if bool(entry.get("done", False)) and not was_done:
        # Plain dicts preserve insertion order. Reinsert on the terminal
        # transition so capacity eviction follows completion order rather
        # than creation order (a long-running old job remains recent).
        registry[job_id] = registry.pop(job_id)
    _prune_terminal_jobs(registry)
    return True


@dataclass
class SessionState:
    """Mutable server-side state for the current annotation session."""

    # Dataset
    dataset_path: Optional[Path] = None
    images: List[str] = field(
        default_factory=list
    )  # relative paths like "images/img001.jpg"
    labels: List[str] = field(default_factory=list)
    source_labels: List[str] = field(default_factory=list)
    label_aliases: Dict[str, str] = field(default_factory=dict)

    # Distinguish explicit clears from empty geometry hydrated for a metadata-only image.
    review_cleared: set[str] = field(default_factory=set)
    review_generation: str = field(default_factory=lambda: uuid.uuid4().hex)
    review_reads: Optional[ReviewReadCache] = field(default=None, repr=False, compare=False)

    # Monotonic identity for ordering concurrent dataset-load attempts.
    _dataset_load_attempt_id: int = field(default=0, repr=False, compare=False)

    # Core state objects
    app_state: Optional[Any] = None  # AppState instance
    controller: Optional[Any] = None  # AnnotationController instance

    # AI model runner
    ai_runner: Optional[Any] = None  # BaseModelRunner instance
    ai_config: Optional[Dict] = None  # model selection plus derived checkpoint source
    ai_active_config: Optional[Dict] = None  # config associated with ai_runner
    ai_loading: bool = False
    ai_loading_progress: float = 0.0
    ai_loading_message: str = ""
    ai_attempt_id: Optional[str] = None
    ai_loaded_generation: Optional[str] = None
    ai_requested_config: Optional[Dict] = None
    ai_error_code: Optional[str] = None

    # Hugging Face authentication is deliberately kept separate from the
    # serializable AI configuration.  The raw token is process-memory only.
    hf_token: Optional[str] = field(default=None, repr=False)
    hf_token_source: str = "none"
    hf_token_validation: str = "unknown"
    hf_account: Optional[str] = None
    hf_persistence_confirmed: bool = False

    # User-tunable settings (mirrors CTk SettingsWindow defaults)
    settings: Dict = field(
        default_factory=lambda: {
            "mask": {
                "polygon_detail": 0.1,
                "polygon_min_area": 10,
                "use_connected_components": False,
                "connectivity": 8,
                "min_area_px": 100,
                "gap_closing": 2,
            },
            "ai": {
                "min_area": 0,
                "confidence": 0.25,
                "iou_threshold": 0.45,
                "model_params": {},
            },
        }
    )

    # Background job tracking: job_id -> {progress, message, done, error}
    export_jobs: Dict[str, Dict] = field(default_factory=dict)
    dataset_jobs: Dict[str, Dict] = field(default_factory=dict)
    collector_jobs: Dict[str, Dict] = field(default_factory=dict)

    # Cached class-count payload used by /api/annotations/class-counts
    class_counts_cache: Optional[Dict[str, Any]] = None
    class_counts_cache_dirty: bool = True
    # Cached review-index payload used by /api/annotations/review-index
    review_index_cache: Optional[Dict[str, Any]] = None
    review_index_cache_dirty: bool = True

    # Cached dataset-analytics payloads (invalidated by annotation_mutation_ts).
    analytics_cache: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    # Monotonic counter bumped when annotations change on disk.
    annotation_mutation_ts: int = 0

    # Thread-safety lock (excluded from repr/eq).
    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )
    # Runner-scoped inference locks.  The mapping is protected by ``_lock``;
    # the locks themselves are held only around model inference.
    _ai_prediction_locks: Dict[
        int, Tuple[weakref.ReferenceType[Any], threading.Lock]
    ] = field(
        default_factory=dict, repr=False, compare=False
    )

    def is_loaded(self) -> bool:
        """Return True when a dataset has been successfully loaded."""
        with self._lock:
            return self.app_state is not None and bool(self.images)

    def get_mask_settings(self) -> Dict:
        return self.settings.get("mask", {})

    def get_ai_settings(self) -> Dict:
        return self.settings.get("ai", {})

    def create_export_job(self, job_id: str, **kwargs) -> None:
        """Create one export job and prune only eligible terminal history."""
        with self._lock:
            entry = {
                "progress": 0.0,
                "message": "",
                "done": False,
                "error": None,
            }
            entry.update(kwargs)
            self.export_jobs[job_id] = entry
            _prune_terminal_jobs(self.export_jobs)

    def update_export_job(self, job_id: str, **kwargs) -> bool:
        """Update an existing export job without reviving reset work."""
        with self._lock:
            return _update_existing_job(self.export_jobs, job_id, kwargs)

    def get_export_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self.export_jobs.get(job_id)
            return dict(entry) if entry is not None else None

    def create_dataset_job(self, job_id: str, **kwargs) -> None:
        """Create one dataset job and prune only eligible terminal history."""
        with self._lock:
            entry = {
                "progress": 0.0,
                "message": "",
                "done": False,
                "error": None,
                "stats": None,
            }
            entry.update(kwargs)
            self.dataset_jobs[job_id] = entry
            _prune_terminal_jobs(self.dataset_jobs)

    def update_dataset_job(self, job_id: str, **kwargs) -> bool:
        """Update an existing dataset job without reviving reset work."""
        with self._lock:
            return _update_existing_job(self.dataset_jobs, job_id, kwargs)

    def get_dataset_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self.dataset_jobs.get(job_id)
            return dict(entry) if entry is not None else None

    def create_collector_job(self, job_id: str, **kwargs) -> None:
        """Create one collector job and prune only eligible terminal history."""
        with self._lock:
            entry = {
                "progress": 0.0,
                "message": "",
                "done": False,
                "error": None,
                "images_added": 0,
                "collected_rel_paths": [],
                "stop_requested": False,
                "stopped": False,
            }
            entry.update(kwargs)
            self.collector_jobs[job_id] = entry
            _prune_terminal_jobs(self.collector_jobs)

    def update_collector_job(self, job_id: str, **kwargs) -> bool:
        """Update an existing collector job without reviving reset work."""
        with self._lock:
            return _update_existing_job(self.collector_jobs, job_id, kwargs)

    def get_collector_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Thread-safe read of collector job payload."""
        with self._lock:
            entry = self.collector_jobs.get(job_id)
            if entry is None:
                return None
            return dict(entry)

    def request_collector_stop(self, job_id: str) -> bool:
        """Mark a collector job as stop-requested if it exists and still running."""
        with self._lock:
            entry = self.collector_jobs.get(job_id)
            if entry is None:
                return False
            if bool(entry.get("done", False)):
                return False
            entry["stop_requested"] = True
            if not entry.get("message") or str(entry.get("message", "")).startswith("Collecting"):
                entry["message"] = "Stopping collector…"
            return True

    def set_ai_loading(
        self, loading: bool, progress: float = 0.0, message: str = ""
    ) -> None:
        """Thread-safe setter for AI loading state."""
        with self._lock:
            self.ai_loading = loading
            self.ai_loading_progress = progress
            self.ai_loading_message = message
            if loading:
                self.ai_error_code = None

    def begin_ai_attempt(self, config: Dict) -> str:
        """Invalidate all previous loaders and return the active attempt ID."""
        attempt_id = uuid.uuid4().hex
        with self._lock:
            self.ai_attempt_id = attempt_id
            self.ai_requested_config = dict(config)
            self.ai_loading = True
            self.ai_loading_progress = 0.0
            self.ai_loading_message = "Starting…"
            self.ai_error_code = None
            self.ai_config = config
        return attempt_id

    def is_current_ai_attempt(self, attempt_id: str) -> bool:
        with self._lock:
            return bool(attempt_id) and attempt_id == self.ai_attempt_id

    def prediction_lock_for(self, runner: Any) -> threading.Lock:
        """Return the process-local lock associated with one runner instance."""
        key = id(runner)
        with self._lock:
            entry = self._ai_prediction_locks.get(key)
            if entry is not None and entry[0]() is runner:
                return entry[1]

            def _remove(dead_ref: weakref.ReferenceType[Any]) -> None:
                with self._lock:
                    current = self._ai_prediction_locks.get(key)
                    if current is not None and current[0] is dead_ref:
                        self._ai_prediction_locks.pop(key, None)

            runner_ref = weakref.ref(runner, _remove)
            lock = threading.Lock()
            self._ai_prediction_locks[key] = (runner_ref, lock)
            return lock

    def is_current_runner(self, runner: Any, attempt_id: Optional[str]) -> bool:
        """Check that a captured runner and load generation are still active."""
        with self._lock:
            return (
                runner is not None
                and runner is self.ai_runner
                and bool(attempt_id)
                and attempt_id == self.ai_attempt_id
                and self._runner_classes_current()
            )

    def _runner_classes_current(self) -> bool:
        classes = (self.ai_active_config or {}).get("registered_classes")
        if not classes:
            return True
        from .services.model_lake_inference import compatible_classes

        return compatible_classes(classes, self.labels)

    def discard_prediction_lock(
        self, runner: Any, lock: threading.Lock
    ) -> None:
        """Remove a retired runner's lock after cleanup has acquired that lock."""
        key = id(runner)
        with self._lock:
            entry = self._ai_prediction_locks.get(key)
            if entry is not None and entry[0]() is runner and entry[1] is lock:
                self._ai_prediction_locks.pop(key, None)

    def set_hf_session(self, token: str, *, source: str, account: Optional[str]) -> None:
        with self._lock:
            self.hf_token = token
            self.hf_token_source = source
            self.hf_token_validation = "valid"
            self.hf_account = account
            self.hf_persistence_confirmed = False

    def set_hf_persistence_confirmed(self, confirmed: bool) -> None:
        with self._lock:
            self.hf_persistence_confirmed = bool(confirmed)

    def clear_hf_session(self) -> None:
        with self._lock:
            self.hf_token = None
            self.hf_token_source = "none"
            self.hf_token_validation = "unknown"
            self.hf_account = None
            self.hf_persistence_confirmed = False

    def set_ai_runner(
        self, runner: Optional[Any], config: Optional[Dict] = None
    ) -> Optional[Any]:
        """Thread-safe setter for the AI runner."""
        with self._lock:
            previous = self.ai_runner
            self.ai_runner = runner
            self.ai_loaded_generation = (self.ai_attempt_id or uuid.uuid4().hex) if runner is not None else None
            if runner is None:
                self.ai_active_config = None
            if config is not None:
                self.ai_config = config
                self.ai_active_config = config
            self.ai_loading = False
            self.ai_loading_progress = 1.0 if runner is not None else 0.0
            if runner is not None:
                self.ai_error_code = None
            return previous

    def invalidate_class_counts(self) -> None:
        """Mark cached class counts as stale after dataset/annotation mutations.

        Also bumps ``annotation_mutation_ts`` so any cached analytics payloads
        are invalidated. This is called whenever annotation files are written,
        deleted, or otherwise mutated on disk.
        """
        with self._lock:
            self.class_counts_cache_dirty = True
            self.review_index_cache_dirty = True
            self.annotation_mutation_ts += 1
            if self.review_reads is not None:
                if self.review_reads.generation == self.review_generation:
                    self.review_reads = ReviewReadCache(
                        self.review_generation, self.annotation_mutation_ts, self.review_reads.thumbnails
                    )
                else:
                    self.review_reads = None
            # Analytics cache is purged eagerly: size is small (a handful of
            # param combinations) and purging here keeps memory flat.
            self.analytics_cache = {}

    def get_analytics_cache(self, key: Any) -> Optional[Dict[str, Any]]:
        """Return a cached analytics payload if its timestamp is still current."""
        with self._lock:
            entry = self.analytics_cache.get(key)
            if entry is None:
                return None
            if entry.get("ts") != self.annotation_mutation_ts:
                return None
            payload = entry.get("payload")
            return payload if isinstance(payload, dict) else None

    def set_analytics_cache(self, key: Any, payload: Dict[str, Any]) -> None:
        """Store an analytics payload tagged with the current mutation timestamp."""
        with self._lock:
            # Cap cache at 16 entries — plenty for the (grid_size, max_points,
            # class_filter) matrix the page emits.
            if len(self.analytics_cache) >= 16:
                # Evict oldest (arbitrary: drop an entry).
                try:
                    self.analytics_cache.pop(next(iter(self.analytics_cache)))
                except StopIteration:
                    pass
            self.analytics_cache[key] = {
                "ts": self.annotation_mutation_ts,
                "payload": payload,
            }

    def get_class_counts_cache(self) -> Optional[Dict[str, Any]]:
        """Return cached class-count payload when still valid."""
        with self._lock:
            if self.class_counts_cache_dirty:
                return None
            return self.class_counts_cache

    def set_class_counts_cache(self, payload: Dict[str, Any]) -> None:
        """Store class-count payload and mark cache clean."""
        with self._lock:
            self.class_counts_cache = payload
            self.class_counts_cache_dirty = False

    def get_review_index_cache(self) -> Optional[Dict[str, Any]]:
        """Return cached review-index payload when still valid."""
        with self._lock:
            if self.review_index_cache_dirty:
                return None
            return self.review_index_cache

    def set_review_index_cache(self, payload: Dict[str, Any]) -> None:
        """Store review-index payload and mark cache clean."""
        with self._lock:
            self.review_index_cache = payload
            self.review_index_cache_dirty = False

    def begin_dataset_load_attempt(self) -> int:
        """Register a load attempt, even when it does not commit."""
        with self._lock:
            self._dataset_load_attempt_id += 1
            return self._dataset_load_attempt_id

    def is_current_dataset_load_attempt(self, attempt_id: int) -> bool:
        with self._lock:
            return attempt_id == self._dataset_load_attempt_id

    def replace_dataset(
        self,
        attempt_id: int,
        *,
        app_state: Any,
        controller: Any,
        source_labels: List[str],
        label_aliases: Dict[str, str],
        review_generation: Optional[str] = None,
    ) -> bool:
        """Install current state and drain the retired runner outside the lock."""
        dataset_path = app_state.dataset_path
        images = list(app_state.images)
        labels = list(app_state.class_labels)
        source_labels = list(source_labels)
        label_aliases = dict(label_aliases)
        with self._lock:
            if attempt_id != self._dataset_load_attempt_id:
                return False
            retired_runner, retired_runner_lock = self._reset_dataset_resources_locked()
            self.review_generation = review_generation or uuid.uuid4().hex
            self.dataset_path = dataset_path
            self.images = images
            self.labels = labels
            self.source_labels = source_labels
            self.label_aliases = label_aliases
            self.app_state = app_state
            self.controller = controller
        self._dispose_retired_runner(retired_runner, retired_runner_lock)
        return True

    def reset(self) -> None:
        """Clear session state and invalidate any pending dataset load."""
        with self._lock:
            self._dataset_load_attempt_id += 1
            retired_runner, retired_runner_lock = self._reset_dataset_resources_locked()
            self.dataset_path = None
            self.images = []
            self.labels = []
            self.source_labels = []
            self.label_aliases = {}
            self.app_state = None
            self.controller = None
        self._dispose_retired_runner(retired_runner, retired_runner_lock)

    def _reset_dataset_resources_locked(self) -> Tuple[Any, Any]:
        """Clear dataset-scoped resources while holding the session lock."""
        retired_runner_lock = None
        previous_dataset = self.dataset_path
        retired_runner = self.ai_runner
        if retired_runner is not None:
            entry = self._ai_prediction_locks.get(id(retired_runner))
            if entry is not None and entry[0]() is retired_runner:
                retired_runner_lock = entry[1]
            else:
                retired_runner_lock = threading.Lock()
        self.ai_runner = None
        self._ai_prediction_locks = {}
        self.ai_config = None
        self.ai_active_config = None
        self.ai_loading = False
        self.ai_loading_progress = 0.0
        self.ai_loading_message = ""
        self.ai_attempt_id = None
        self.ai_loaded_generation = None
        self.ai_requested_config = None
        self.ai_error_code = None
        self.export_jobs = {}
        self.dataset_jobs = {}
        self.collector_jobs = {}
        self.class_counts_cache = None
        self.class_counts_cache_dirty = True
        self.review_cleared.clear()
        self.review_reads = None
        self.review_index_cache = None
        self.review_index_cache_dirty = True
        self.analytics_cache = {}
        self.annotation_mutation_ts = 0
        # settings intentionally preserved across dataset loads
        if previous_dataset is not None:
            try:
                from .services.annotation_persistence.save_coordination import (
                    clear_dataset_export_generation,
                )

                clear_dataset_export_generation(str(previous_dataset))
            except Exception:
                # Process-local bookkeeping must not prevent a dataset switch.
                pass
        return retired_runner, retired_runner_lock

    @staticmethod
    def _dispose_retired_runner(retired_runner: Any, retired_runner_lock: Any) -> None:
        if retired_runner is not None and retired_runner_lock is not None:
            # Inference may need the session lock to observe invalidation.
            try:
                with retired_runner_lock:
                    from .api.ai import _dispose_runner

                    _dispose_runner(retired_runner)
            except Exception:
                # Cleanup failure cannot undo the committed replacement.
                logger.exception("Failed to dispose the retired inference runner")


# ---------------------------------------------------------------------------
# Global singleton
# ---------------------------------------------------------------------------

_session = SessionState()


def get_session() -> SessionState:
    """Return the process-wide session singleton."""
    return _session

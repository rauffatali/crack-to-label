"""Transactional dataset-load route.

This dispatch shadows only ``POST /api/dataset/load``.  The legacy loader used
``session.reset()`` before ``AppState`` / ``AnnotationController`` construction
had completed, so a failed replacement could destroy an otherwise usable
session.  This route prepares the complete replacement first and commits it in
one lock-protected state transition.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
from typing import List, Optional
import uuid

from fastapi import APIRouter, HTTPException

from ..schemas import DatasetLoadRequest, DatasetLoadResponse, DatasetStats
from ..session import get_session
from . import dataset as legacy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


def _canonical_dataset_path(raw_path: str | Path) -> Path:
    """Return one stable path identity without requiring the target to exist."""
    candidate = Path(str(raw_path)).expanduser()
    try:
        return candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        # ``resolve`` can fail for malformed/inaccessible network paths.  Keep
        # comparison deterministic while allowing normal validation to report
        # the real filesystem error.
        return Path(os.path.abspath(os.path.normpath(str(candidate))))


def _same_dataset_path(left: Path | str | None, right: Path | str | None) -> bool:
    if left is None or right is None:
        return False
    try:
        return _canonical_dataset_path(left) == _canonical_dataset_path(right)
    except Exception:
        return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(
            os.path.normpath(str(right))
        )


def _copy_request_with_path(body: DatasetLoadRequest, path: str) -> DatasetLoadRequest:
    """Support both Pydantic v2 and the older compatibility API."""
    if hasattr(body, "model_copy"):
        return body.model_copy(update={"path": path})
    return body.copy(update={"path": path})


def _commit_dataset_session(
    session,
    *,
    dataset_path: Path,
    images: List[str],
    labels: List[str],
    source_labels: List[str],
    label_aliases: dict[str, str],
    app_state,
    controller,
) -> None:
    """Replace the live dataset only after the replacement is fully prepared.

    All lock-aware readers observe either the old or the new dataset state.  AI
    disposal is intentionally performed after the state transition while using
    the retired runner's prediction lock, matching ``SessionState.reset``'s
    drain-before-dispose contract without exposing an intermediate empty
    dataset session.
    """
    retired_runner = None
    retired_runner_lock: threading.Lock | None = None
    previous_dataset: Path | None = None

    with session._lock:
        previous_dataset = session.dataset_path
        retired_runner = session.ai_runner
        if retired_runner is not None:
            entry = session._ai_prediction_locks.get(id(retired_runner))
            if entry is not None and entry[0]() is retired_runner:
                retired_runner_lock = entry[1]
            else:
                retired_runner_lock = threading.Lock()

        # Dataset state is installed directly rather than reset-to-empty first.
        session.dataset_path = dataset_path
        session.dataset_generation = uuid.uuid4().hex
        session.images = list(images)
        session.labels = list(labels)
        session.source_labels = list(source_labels)
        session.label_aliases = dict(label_aliases)
        session.app_state = app_state
        session.controller = controller

        # The remaining fields mirror SessionState.reset().  Settings and the
        # process-memory Hugging Face session are intentionally preserved.
        session.ai_runner = None
        session._ai_prediction_locks = {}
        session.ai_config = None
        session.ai_active_config = None
        session.ai_loading = False
        session.ai_loading_progress = 0.0
        session.ai_loading_message = ""
        session.ai_attempt_id = None
        session.ai_error_code = None
        session.training_inference_blocked = False
        session.export_jobs = {}
        session.dataset_jobs = {}
        session.collector_jobs = {}
        session.class_counts_cache = None
        session.class_counts_cache_dirty = True
        session.review_index_cache = None
        session.review_index_cache_dirty = True
        session.analytics_cache = {}
        session.annotation_mutation_ts = 0

    if retired_runner is not None and retired_runner_lock is not None:
        try:
            with retired_runner_lock:
                from models.base import dispose_model_runner

                dispose_model_runner(retired_runner, logger=logger)
        except Exception:
            # The dataset has already been committed.  A cleanup failure must
            # not be reported as a failed load and tempt the caller to retry a
            # transition that actually succeeded.
            logger.exception("Failed to dispose the retired inference runner")

    if previous_dataset is not None:
        try:
            from ..services.annotation_persistence.save_coordination import (
                clear_dataset_export_generation,
            )

            clear_dataset_export_generation(str(previous_dataset))
        except Exception:
            logger.debug(
                "Could not clear previous dataset export generation",
                exc_info=True,
            )


@router.post("/load", response_model=DatasetLoadResponse)
def load_dataset(body: DatasetLoadRequest) -> DatasetLoadResponse:
    """Prepare, validate, and transactionally replace the active dataset."""
    legacy._require_core()

    raw_path = body.path.strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="path must not be empty.")

    dataset_path = _canonical_dataset_path(raw_path)
    session = get_session()

    # Preserve all established same-dataset semantics (label changes, optional
    # annotation reset, cached stats), but compare canonical identities so
    # equivalent relative/absolute path spellings do not trigger a destructive
    # replacement.
    if session.is_loaded() and _same_dataset_path(session.dataset_path, dataset_path):
        return legacy.load_dataset(
            _copy_request_with_path(body, str(session.dataset_path))
        )

    persisted_aliases = legacy._load_persisted_label_aliases(dataset_path)
    requested_labels = legacy._normalize_labels(list(body.labels or []))

    index = None
    if not body.skip_validation:
        try:
            is_valid, message, index = legacy.validate_dataset_structure(
                str(dataset_path)
            )
        except Exception as exc:
            logger.exception("validate_dataset_structure raised")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not is_valid:
            return DatasetLoadResponse(
                success=False,
                message=message,
                images=[],
                labels=[],
                stats=None,
            )
    else:
        if not dataset_path.exists():
            raise HTTPException(status_code=400, detail="Dataset path does not exist.")
        if not dataset_path.is_dir():
            raise HTTPException(status_code=400, detail="Dataset path is not a directory.")

    try:
        images: List[str] = legacy.load_images(str(dataset_path))
    except Exception as exc:
        logger.exception("load_images raised")
        raise HTTPException(
            status_code=500, detail=f"Failed to load images: {exc}"
        ) from exc

    # ``skip_validation`` is a performance hint, not permission to install an
    # unusable session.  SessionState.is_loaded() requires non-empty images, so
    # fail before touching the current session if the target has none.
    if not images:
        return DatasetLoadResponse(
            success=False,
            message="No image files found in images/ directory or train/test/valid splits.",
            images=[],
            labels=[],
            stats=None,
        )

    try:
        source_labels: List[str] = legacy.extract_dataset_labels(str(dataset_path))
    except Exception as exc:
        logger.warning("extract_dataset_labels raised: %s – using defaults", exc)
        source_labels = []

    labels: List[str] = list(requested_labels)
    if not labels:
        labels = legacy._normalize_labels(list(source_labels or []))
    if not labels:
        labels = list(legacy.DEFAULT_LABELS)
    labels = legacy._apply_aliases_to_label_list(labels, persisted_aliases)
    persisted_aliases = legacy._sanitize_aliases_for_active_labels(
        persisted_aliases, labels
    )
    source_labels = legacy._apply_aliases_to_label_list(
        legacy._normalize_labels(list(source_labels or [])),
        persisted_aliases,
    )

    stats: Optional[DatasetStats] = None
    if body.skip_validation:
        stats = legacy._latest_cached_validation_stats(dataset_path)
        if stats is None:
            stats = legacy._minimal_stats_from_images(dataset_path, images)
        else:
            stats = legacy._apply_precise_annotated_count(stats, dataset_path, images)
    else:
        stats = legacy._build_dataset_stats_from_index(index)
        if stats is None:
            try:
                info = legacy.get_dataset_info(str(dataset_path))
                stats = legacy._build_dataset_stats(info)
            except Exception as exc:
                logger.warning("get_dataset_info raised: %s", exc)
        stats = legacy._apply_precise_annotated_count(stats, dataset_path, images)

    # Everything below this point is prepared off-session.  If construction
    # fails, the previous dataset remains fully usable.
    try:
        app_state = legacy.AppState()
        app_state.reset(
            dataset_path=dataset_path,
            images=images,
            class_labels=labels,
        )
        controller = legacy.AnnotationController(app_state)
    except Exception as exc:
        logger.exception("Failed to initialise AppState / AnnotationController")
        raise HTTPException(
            status_code=500, detail=f"Session init failed: {exc}"
        ) from exc

    _commit_dataset_session(
        session,
        dataset_path=dataset_path,
        images=images,
        labels=labels,
        source_labels=list(source_labels or []),
        label_aliases=dict(persisted_aliases),
        app_state=app_state,
        controller=controller,
    )

    return DatasetLoadResponse(
        success=True,
        message=f"Loaded {len(images)} image(s) from '{dataset_path.name}'.",
        images=legacy._build_image_list(images),
        labels=labels,
        source_labels=list(source_labels or []),
        stats=stats,
    )

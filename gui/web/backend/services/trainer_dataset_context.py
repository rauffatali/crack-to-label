"""Trainer-only dataset context.

Human Loop adaptation batches are immutable Trainer inputs, not annotation
sessions.  This module keeps that distinction explicit: binding a frozen batch
never mutates ``SessionState.dataset_path`` or the Annotator image index.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Callable

from core.io.data_loader import extract_dataset_labels, load_images


@dataclass(frozen=True)
class TrainerDatasetContext:
    dataset_path: Path
    images: tuple[str, ...]
    labels: tuple[str, ...]
    handoff_id: str
    source_dataset_path: Path | None
    role: str
    bound_at: str

    def to_dict(self) -> dict:
        return {
            "dataset_path": str(self.dataset_path),
            "image_count": len(self.images),
            "labels": list(self.labels),
            "handoff_id": self.handoff_id,
            "source_dataset_path": None if self.source_dataset_path is None else str(self.source_dataset_path),
            "role": self.role,
            "bound_at": self.bound_at,
        }


_LOCK = threading.RLock()
_CONTEXT: TrainerDatasetContext | None = None
_INSTALLED = False
_ORIGINAL_PLANNING_SESSION: Callable | None = None


def bind_trainer_dataset(
    dataset_path: str | Path,
    *,
    handoff_id: str,
    source_dataset_path: str | Path | None = None,
    role: str = "human-loop-feedback",
) -> TrainerDatasetContext:
    """Bind an immutable Trainer input without changing the annotation session."""
    path = Path(dataset_path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError("The Trainer dataset path is unavailable.")
    clean_handoff = str(handoff_id or "").strip()
    if not clean_handoff:
        raise ValueError("A durable Human Loop handoff id is required.")

    images = tuple(str(item) for item in load_images(str(path)))
    if not images:
        raise ValueError("The Trainer dataset contains no images.")
    try:
        labels = tuple(str(item).strip() for item in (extract_dataset_labels(str(path)) or []) if str(item).strip())
    except Exception:
        labels = ()

    source = None
    if source_dataset_path is not None and str(source_dataset_path).strip():
        source = Path(source_dataset_path).expanduser().resolve()

    context = TrainerDatasetContext(
        dataset_path=path,
        images=images,
        labels=labels,
        handoff_id=clean_handoff,
        source_dataset_path=source,
        role=str(role or "human-loop-feedback"),
        bound_at=datetime.now(timezone.utc).isoformat(),
    )
    global _CONTEXT
    with _LOCK:
        _CONTEXT = context
    return context


def current_trainer_dataset() -> TrainerDatasetContext | None:
    with _LOCK:
        return _CONTEXT


def clear_trainer_dataset(*, handoff_id: str | None = None) -> bool:
    """Clear the isolated context, optionally only for the matching handoff."""
    global _CONTEXT
    with _LOCK:
        if _CONTEXT is None:
            return False
        if handoff_id and _CONTEXT.handoff_id != str(handoff_id):
            return False
        _CONTEXT = None
        return True


def install_trainer_planning_context(legacy_trainer_module) -> None:
    """Make Trainer planning context-aware while leaving Annotator state alone.

    Task-aware Trainer routes call ``legacy._planning_session`` dynamically, so
    one narrow override covers readiness, compatibility, split planning and
    snapshot revalidation without replacing any public route.
    """
    global _INSTALLED, _ORIGINAL_PLANNING_SESSION
    with _LOCK:
        if _INSTALLED:
            return
        original = legacy_trainer_module._planning_session
        _ORIGINAL_PLANNING_SESSION = original

        def _planning_session():
            context = current_trainer_dataset()
            if context is not None:
                return (
                    context.dataset_path,
                    list(context.images),
                    list(context.labels),
                )
            return original()

        legacy_trainer_module._planning_session = _planning_session
        _INSTALLED = True


def reset_for_tests() -> None:
    global _CONTEXT
    with _LOCK:
        _CONTEXT = None

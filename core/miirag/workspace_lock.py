"""Process-local shared locks for one MIIRAG experiment workspace.

The Human Loop persistence objects are intentionally lightweight and may be
reconstructed by different API calls.  A lock stored only on one object instance
therefore does not serialize two requests that mutate the same on-disk state.
This module provides one re-entrant lock per canonical experiment workspace so
independent service/store instances coordinate their read-modify-write cycles.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Final


_LOCKS_GUARD: Final[threading.Lock] = threading.Lock()
_WORKSPACE_LOCKS: dict[str, threading.RLock] = {}


def canonical_workspace_root(root: str | Path, *, component: str | None = None) -> Path:
    """Return the canonical experiment workspace for a component root.

    ``ModelVersionRegistry`` is normally rooted at ``<workspace>/models`` and
    ``FeedbackStore`` at ``<workspace>/feedback``.  ``ReviewCampaignStore`` and
    ``HumanLoopService`` already receive the workspace itself.  Keeping this
    normalization explicit lets all of those objects share the same lock while
    preserving isolated locks for staging registries rooted elsewhere.
    """

    path = Path(root).expanduser().resolve(strict=False)
    if component and path.name.casefold() == component.casefold():
        return path.parent
    return path


def shared_workspace_lock(root: str | Path, *, component: str | None = None) -> threading.RLock:
    """Return the process-wide re-entrant lock for one canonical workspace."""

    workspace = canonical_workspace_root(root, component=component)
    key = str(workspace)
    with _LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_LOCKS[key] = lock
        return lock


def _clear_workspace_locks_for_tests() -> None:
    """Reset the registry for isolated unit tests only."""

    with _LOCKS_GUARD:
        _WORKSPACE_LOCKS.clear()

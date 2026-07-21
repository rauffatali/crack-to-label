"""Process-local coordination for writers that share dataset export targets."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, Tuple


_locks_guard = threading.Lock()
# The reference count includes holders and waiters. Entries are removed only
# after the last participant releases, preventing two locks for one dataset.
_dataset_locks: Dict[str, Tuple[threading.RLock, int]] = {}
_dataset_generations: Dict[str, int] = {}
_generation_sequence = 0


def _dataset_key(dataset_path: str) -> str:
    return os.path.normcase(os.path.realpath(str(dataset_path)))


@contextmanager
def dataset_export_lock(dataset_path: str) -> Iterator[None]:
    """Serialize save-time and dataset-wide exporters for one dataset."""
    key = _dataset_key(dataset_path)
    with _locks_guard:
        entry = _dataset_locks.get(key)
        lock, users = entry if entry is not None else (threading.RLock(), 0)
        _dataset_locks[key] = (lock, users + 1)
    acquired = False
    try:
        lock.acquire()
        acquired = True
        yield
    finally:
        if acquired:
            lock.release()
        with _locks_guard:
            current = _dataset_locks.get(key)
            if current is not None and current[0] is lock:
                remaining = current[1] - 1
                if remaining <= 0:
                    _dataset_locks.pop(key, None)
                else:
                    _dataset_locks[key] = (lock, remaining)


def current_dataset_export_generation(dataset_path: str) -> int:
    """Return the current process-local export generation for one dataset."""
    key = _dataset_key(dataset_path)
    with _locks_guard:
        return int(_dataset_generations.get(key, 0))


def advance_dataset_export_generation(dataset_path: str) -> int:
    """Advance a dataset generation; callers must hold ``dataset_export_lock``."""
    global _generation_sequence
    key = _dataset_key(dataset_path)
    with _locks_guard:
        _generation_sequence += 1
        _dataset_generations[key] = _generation_sequence
        return _generation_sequence


def clear_dataset_export_generation(dataset_path: str) -> None:
    """Forget generation state when a session discards a dataset."""
    key = _dataset_key(dataset_path)
    with _locks_guard:
        _dataset_generations.pop(key, None)

"""Process-local coordination for writers that share dataset export targets."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator


_locks_guard = threading.Lock()
_dataset_locks: Dict[str, threading.RLock] = {}


@contextmanager
def dataset_export_lock(dataset_path: str) -> Iterator[None]:
    """Serialize save-time and dataset-wide exporters for one dataset."""
    key = os.path.normcase(os.path.realpath(str(dataset_path)))
    with _locks_guard:
        lock = _dataset_locks.setdefault(key, threading.RLock())
    with lock:
        yield

"""Bounded, read-only file caches for the current dataset review session."""
from collections import OrderedDict
from pathlib import Path
from sys import getsizeof
from threading import Lock


def file_identity(path):
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return (str(resolved), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def _weight(value, limit):
    """Account for retained Python containers as well as their payloads."""
    pending = [value]
    seen = set()
    total = 0
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += getsizeof(item)
        if total > limit:
            return total
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (tuple, list, set, frozenset)):
            pending.extend(item)
    return total


class ReviewFileCache:
    def __init__(self, max_bytes, max_entries):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._values = OrderedDict()
        self._bytes = 0
        self._lock = Lock()
        # Bound synchronization objects and avoid serializing unrelated files.
        self._stripes = [Lock() for _ in range(8)]

    def read(self, path, kind, build):
        identity = file_identity(path)
        key = (identity, kind)
        with self._stripes[hash(key) % len(self._stripes)]:
            with self._lock:
                cached = self._values.get(key)
                if cached is not None:
                    self._values.move_to_end(key)
            if cached is not None:
                if file_identity(path) != identity:
                    raise OSError('Review file changed while reading')
                return cached[0]
            value = build()
            if file_identity(path) != identity:
                raise OSError("Review file changed while reading")
            weight = _weight(value, self.max_bytes)
            if weight <= self.max_bytes:
                with self._lock:
                    while self._values and (
                        self._bytes + weight > self.max_bytes
                        or len(self._values) >= self.max_entries
                    ):
                        _, (_, removed) = self._values.popitem(last=False)
                        self._bytes -= removed
                    self._values[key] = (value, weight)
                    self._bytes += weight
            return value


class ReviewReadCache:
    def __init__(self, generation, mutation, thumbnails=None):
        self.generation = generation
        self.mutation = mutation
        self.thumbnails = thumbnails if thumbnails is not None else ReviewFileCache(32 * 1024**2, 256)
        self.documents = ReviewFileCache(64 * 1024**2, 8)

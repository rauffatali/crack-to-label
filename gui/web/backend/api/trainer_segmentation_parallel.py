"""Bounded deterministic parallel helpers for Trainer segmentation preparation.

Only independent per-image candidate work belongs here. The scientific split,
coverage checks, checkpoint validation, and final specification stay serial and
unchanged. Results are returned in input order even when workers finish out of order.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from typing import Callable, Sequence, TypeVar


T = TypeVar("T")
R = TypeVar("R")
_MAX_WORKERS = 4


def recommended_worker_count(candidate_count: int, *, cpu_count: int | None = None) -> int:
    """Use spare CPU capacity without monopolizing a small desktop machine."""
    count = max(0, int(candidate_count))
    if count <= 1:
        return max(1, count)
    logical = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    # Keep one logical CPU available for FastAPI/browser/OS responsiveness.
    usable = max(1, logical - 1)
    return max(1, min(count, usable, _MAX_WORKERS))


def map_ordered_bounded(
    items: Sequence[T],
    worker: Callable[[T], R],
    *,
    max_workers: int | None = None,
    on_complete: Callable[[], None] | None = None,
) -> tuple[tuple[R, ...], int]:
    """Process independent items concurrently while preserving deterministic order."""
    ordered = tuple(items)
    workers = (
        recommended_worker_count(len(ordered))
        if max_workers is None
        else max(1, min(len(ordered) or 1, int(max_workers), _MAX_WORKERS))
    )
    if not ordered:
        return (), workers

    if workers <= 1:
        results: list[R] = []
        for item in ordered:
            results.append(worker(item))
            if on_complete is not None:
                on_complete()
        return tuple(results), workers

    results: list[R | None] = [None] * len(ordered)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trainer-seg-plan") as executor:
        futures = {
            executor.submit(worker, item): index
            for index, item in enumerate(ordered)
        }
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
            if on_complete is not None:
                on_complete()

    # Every slot is filled before the executor exits successfully.
    return tuple(result for result in results if result is not None), workers

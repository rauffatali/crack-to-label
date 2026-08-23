"""Deterministic ordered helpers for Trainer segmentation preparation.

Thread-based per-image parallelism is intentionally disabled. Clean-machine testing
showed this mask/vectorization path is GIL-bound: multiple Python worker threads added
contention, slowed preparation, and delayed backend health/progress responses.
Performance optimization belongs in the deterministic geometry/cache layer instead.
"""

from __future__ import annotations

from typing import Callable, Sequence, TypeVar


T = TypeVar("T")
R = TypeVar("R")


def recommended_worker_count(candidate_count: int, *, cpu_count: int | None = None) -> int:
    """Return one worker for non-empty work so the backend remains responsive."""
    del cpu_count
    return 1 if int(candidate_count) > 0 else 0


def map_ordered_bounded(
    items: Sequence[T],
    worker: Callable[[T], R],
    *,
    max_workers: int | None = None,
    on_complete: Callable[[], None] | None = None,
) -> tuple[tuple[R, ...], int]:
    """Process candidates deterministically without GIL-contention fan-out."""
    del max_workers
    ordered = tuple(items)
    results: list[R] = []
    for item in ordered:
        results.append(worker(item))
        if on_complete is not None:
            on_complete()
    return tuple(results), recommended_worker_count(len(ordered))

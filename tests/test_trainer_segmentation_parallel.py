"""Regression tests for bounded deterministic segmentation preparation parallelism."""

from __future__ import annotations

import threading
import time
import unittest

from gui.web.backend.api.trainer_segmentation_parallel import (
    map_ordered_bounded,
    recommended_worker_count,
)


class TrainerSegmentationParallelTests(unittest.TestCase):
    def test_worker_count_reserves_capacity_on_four_thread_machine(self) -> None:
        self.assertEqual(recommended_worker_count(300, cpu_count=4), 3)
        self.assertEqual(recommended_worker_count(300, cpu_count=2), 1)
        self.assertEqual(recommended_worker_count(300, cpu_count=8), 4)
        self.assertEqual(recommended_worker_count(2, cpu_count=16), 2)
        self.assertEqual(recommended_worker_count(1, cpu_count=16), 1)

    def test_parallel_map_preserves_input_order_despite_out_of_order_completion(self) -> None:
        items = tuple(range(8))
        completion_order: list[int] = []
        completion_lock = threading.Lock()

        def worker(value: int) -> tuple[int, int]:
            # Earlier inputs deliberately sleep longer so completion order differs
            # from deterministic returned order.
            time.sleep((8 - value) * 0.004)
            with completion_lock:
                completion_order.append(value)
            return value, value * value

        results, workers = map_ordered_bounded(items, worker, max_workers=3)

        self.assertEqual(workers, 3)
        self.assertEqual(results, tuple((value, value * value) for value in items))
        self.assertNotEqual(completion_order, list(items))

    def test_parallel_map_is_bounded_and_actually_concurrent(self) -> None:
        state_lock = threading.Lock()
        active = 0
        maximum_active = 0
        completed = 0

        def worker(value: int) -> int:
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                time.sleep(0.02)
                return value
            finally:
                with state_lock:
                    active -= 1

        def on_complete() -> None:
            nonlocal completed
            with state_lock:
                completed += 1

        results, workers = map_ordered_bounded(
            tuple(range(9)),
            worker,
            max_workers=3,
            on_complete=on_complete,
        )

        self.assertEqual(results, tuple(range(9)))
        self.assertEqual(workers, 3)
        self.assertEqual(completed, 9)
        self.assertGreaterEqual(maximum_active, 2)
        self.assertLessEqual(maximum_active, 3)

    def test_parallel_map_preserves_none_results_without_dropping_positions(self) -> None:
        results, workers = map_ordered_bounded(
            (0, 1, 2, 3),
            lambda value: None if value % 2 else value,
            max_workers=2,
        )
        self.assertEqual(workers, 2)
        self.assertEqual(results, (0, None, 2, None))

    def test_sequential_and_parallel_results_are_identical(self) -> None:
        items = tuple(range(20))

        def deterministic_candidate(value: int) -> tuple[str, int]:
            return f"candidate-{value:03d}", (value * 2654435761) % 2**32

        sequential, sequential_workers = map_ordered_bounded(
            items,
            deterministic_candidate,
            max_workers=1,
        )
        parallel, parallel_workers = map_ordered_bounded(
            items,
            deterministic_candidate,
            max_workers=3,
        )

        self.assertEqual(sequential_workers, 1)
        self.assertEqual(parallel_workers, 3)
        self.assertEqual(parallel, sequential)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for responsive deterministic segmentation candidate preparation."""

from __future__ import annotations

import unittest

from gui.web.backend.api.trainer_segmentation_parallel import (
    map_ordered_bounded,
    recommended_worker_count,
)


class TrainerSegmentationParallelTests(unittest.TestCase):
    def test_candidate_workers_remain_single_threaded_on_all_cpu_sizes(self) -> None:
        self.assertEqual(recommended_worker_count(300, cpu_count=2), 1)
        self.assertEqual(recommended_worker_count(300, cpu_count=4), 1)
        self.assertEqual(recommended_worker_count(300, cpu_count=8), 1)
        self.assertEqual(recommended_worker_count(1, cpu_count=16), 1)
        self.assertEqual(recommended_worker_count(0, cpu_count=16), 0)

    def test_ordered_map_preserves_input_order_and_progress(self) -> None:
        completed = 0

        def on_complete() -> None:
            nonlocal completed
            completed += 1

        results, workers = map_ordered_bounded(
            tuple(range(9)),
            lambda value: (value, value * value),
            max_workers=4,
            on_complete=on_complete,
        )

        self.assertEqual(workers, 1)
        self.assertEqual(results, tuple((value, value * value) for value in range(9)))
        self.assertEqual(completed, 9)

    def test_none_results_are_not_dropped(self) -> None:
        results, workers = map_ordered_bounded(
            (0, 1, 2, 3),
            lambda value: None if value % 2 else value,
            max_workers=4,
        )
        self.assertEqual(workers, 1)
        self.assertEqual(results, (0, None, 2, None))

    def test_requested_parallelism_cannot_reenable_thread_fanout(self) -> None:
        active = 0
        maximum_active = 0

        def worker(value: int) -> int:
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            try:
                return value
            finally:
                active -= 1

        results, workers = map_ordered_bounded(tuple(range(20)), worker, max_workers=16)
        self.assertEqual(results, tuple(range(20)))
        self.assertEqual(workers, 1)
        self.assertEqual(maximum_active, 1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from core.trainer.nonblocking_segmentation_checkpoint_acquisition import (
    NonBlockingSegmentationCheckpointAcquisitionService,
)


class NonBlockingSegmentationCheckpointAcquisitionTests(unittest.TestCase):
    def test_start_acknowledges_before_slow_preflight_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            gate = threading.Event()
            service = NonBlockingSegmentationCheckpointAcquisitionService(Path(temporary))

            def slow_available(_model_size: str):
                gate.wait(timeout=5)
                return None

            service._available = slow_available  # type: ignore[method-assign]

            started = time.perf_counter()
            state = service.start("nano")
            elapsed = time.perf_counter() - started

            self.assertLess(elapsed, 0.5)
            self.assertEqual(state["status"], "downloading")
            self.assertTrue(state["cancellable"])
            self.assertIsNotNone(state["acquisition_id"])

            cancelling = service.cancel("nano")
            self.assertEqual(cancelling["status"], "cancelling")
            gate.set()

            deadline = time.time() + 3
            final_state = cancelling
            while time.time() < deadline:
                final_state = service.list_states("yolo11-segmentation")[0]
                if final_state["status"] == "cancelled":
                    break
                time.sleep(0.02)

            self.assertEqual(final_state["status"], "cancelled")
            service.close()

    def test_destination_conflict_is_reported_by_background_job(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            weights_root = Path(temporary)
            service = NonBlockingSegmentationCheckpointAcquisitionService(weights_root)
            service._available = lambda _model_size: None  # type: ignore[method-assign]
            (weights_root / "yolo11n-seg.pt").write_bytes(b"conflict")

            state = service.start("nano")
            self.assertEqual(state["status"], "downloading")

            deadline = time.time() + 3
            final_state = state
            while time.time() < deadline:
                final_state = service.list_states("yolo11-segmentation")[0]
                if final_state["status"] == "failed":
                    break
                time.sleep(0.02)

            self.assertEqual(final_state["status"], "failed")
            self.assertEqual(
                final_state["error_code"],
                "CHECKPOINT_DESTINATION_CONFLICT",
            )
            self.assertTrue(final_state["retryable"])
            service.close()


if __name__ == "__main__":
    unittest.main()

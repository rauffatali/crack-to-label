"""Segmentation checkpoint acquisition and shared API routing regressions."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from core.trainer.segmentation_checkpoint_acquisition import (
    SegmentationCheckpointAcquisitionError,
    SegmentationCheckpointAcquisitionService,
)
from core.trainer.segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    segmentation_checkpoint_registry_id,
)


class SegmentationCheckpointAcquisitionTests(unittest.TestCase):
    def test_success_promotes_local_hashed_checkpoint_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def download(_url, destination, progress, cancellation):
                self.assertFalse(cancellation.is_set())
                payload = b"segmentation-checkpoint-test-bytes" * 100
                destination.write_bytes(payload)
                progress(len(payload), len(payload))
                return {"downloaded_bytes": len(payload)}

            service = SegmentationCheckpointAcquisitionService(
                root, download_implementation=download
            )
            started = service.start("nano")
            self.assertEqual(started["status"], "downloading")
            deadline = time.monotonic() + 5
            state = started
            while time.monotonic() < deadline:
                state = service.list_states(SEGMENTATION_FAMILY_ID)[0]
                if state["status"] == "available":
                    break
                time.sleep(0.01)
            service.close()
            self.assertEqual(state["status"], "available")
            self.assertEqual(
                state["registry_id"], segmentation_checkpoint_registry_id("nano")
            )
            self.assertTrue((root / "yolo11n-seg.pt").is_file())
            self.assertTrue(state["checkpoint"]["sha256"])
            self.assertFalse(any(path.suffix == ".part" for path in root.iterdir()))

    def test_cancel_removes_partial_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entered = threading.Event()

            def slow_download(_url, destination, progress, cancellation):
                with destination.open("xb") as handle:
                    entered.set()
                    for index in range(100):
                        if cancellation.is_set():
                            from core.trainer.segmentation_checkpoint_acquisition import _Cancelled

                            raise _Cancelled()
                        handle.write(b"x" * 1024)
                        progress((index + 1) * 1024, 100 * 1024)
                        time.sleep(0.005)
                return None

            service = SegmentationCheckpointAcquisitionService(
                root, download_implementation=slow_download
            )
            service.start("small")
            self.assertTrue(entered.wait(1))
            cancelled = service.cancel("small")
            self.assertIn(cancelled["status"], {"cancelling", "cancelled"})
            deadline = time.monotonic() + 5
            state = cancelled
            while time.monotonic() < deadline:
                state = service.list_states(SEGMENTATION_FAMILY_ID)[1]
                if state["status"] == "cancelled":
                    break
                time.sleep(0.01)
            self.assertEqual(state["status"], "cancelled")
            self.assertFalse((root / "yolo11s-seg.pt").exists())
            self.assertFalse(any(path.name.endswith(".part") for path in root.iterdir()))
            retry = service.start("small")
            self.assertEqual(retry["status"], "downloading")
            service.close()

    def test_medium_is_not_downloadable(self):
        with tempfile.TemporaryDirectory() as directory:
            service = SegmentationCheckpointAcquisitionService(Path(directory))
            with self.assertRaises(SegmentationCheckpointAcquisitionError) as caught:
                service.start("medium")
            service.close()
        self.assertEqual(caught.exception.code, "CHECKPOINT_ACQUISITION_UNSUPPORTED")

    def test_destination_conflict_never_overwrites_unknown_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "yolo11n-seg.pt"
            destination.write_bytes(b"")
            service = SegmentationCheckpointAcquisitionService(root)
            with self.assertRaises(SegmentationCheckpointAcquisitionError) as caught:
                service.start("nano")
            service.close()
            self.assertEqual(destination.read_bytes(), b"")
        self.assertEqual(caught.exception.code, "CHECKPOINT_DESTINATION_CONFLICT")


class SegmentationCheckpointApiRoutingTests(unittest.TestCase):
    def test_task_checkpoint_router_precedes_detection_only_legacy_route(self):
        # Prove precedence through the public HTTP contract rather than FastAPI
        # route-table internals. If the legacy Detection handler is touched for
        # a segmentation request, this test fails immediately.
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_service = SegmentationCheckpointAcquisitionService(
                root,
                download_implementation=lambda *_args: None,
            )
            with (
                patch.object(dispatch, "get_weights_dir", return_value=root),
                patch.object(dispatch, "_service", return_value=fake_service),
                patch.object(
                    dispatch.legacy,
                    "trainer_base_checkpoints",
                    side_effect=AssertionError("legacy Detection route was invoked"),
                ),
            ):
                with TestClient(app) as client:
                    response = client.get(
                        "/api/trainer/base-checkpoints",
                        params={"family_id": SEGMENTATION_FAMILY_ID},
                    )
            fake_service.close()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["family_id"], SEGMENTATION_FAMILY_ID)

    def test_segmentation_checkpoint_list_exposes_downloadable_nano_small(self):
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_service = SegmentationCheckpointAcquisitionService(
                root,
                download_implementation=lambda *_args: None,
            )
            with (
                patch.object(dispatch, "get_weights_dir", return_value=root),
                patch.object(dispatch, "_service", return_value=fake_service),
            ):
                with TestClient(app) as client:
                    response = client.get(
                        "/api/trainer/base-checkpoints",
                        params={"family_id": SEGMENTATION_FAMILY_ID},
                    )
            fake_service.close()
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["family_id"], SEGMENTATION_FAMILY_ID)
        self.assertTrue(payload["download_available"])
        self.assertEqual(
            [item["model_size"] for item in payload["acquisitions"]],
            ["nano", "small"],
        )

    def test_segmentation_cancel_uses_segmentation_service_not_detection(self):
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        fake_service = Mock()
        fake_service.cancel.return_value = {
            "model_size": "nano",
            "status": "cancelled",
        }
        with (
            patch.object(dispatch, "_service", return_value=fake_service),
            patch.object(
                dispatch.legacy,
                "trainer_cancel_base_checkpoint_acquisition",
                side_effect=AssertionError("legacy Detection cancellation was invoked"),
            ),
        ):
            with TestClient(app) as client:
                response = client.delete(
                    "/api/trainer/base-checkpoints/acquire/nano",
                    params={"family_id": SEGMENTATION_FAMILY_ID},
                )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "cancelled")
        fake_service.cancel.assert_called_once_with("nano")

    def test_detection_cancel_delegates_to_legacy_service(self):
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        fake_service = Mock()
        fake_service.cancel.side_effect = AssertionError(
            "segmentation cancellation service was invoked"
        )
        with (
            patch.object(dispatch, "_service", return_value=fake_service),
            patch.object(
                dispatch.legacy,
                "trainer_cancel_base_checkpoint_acquisition",
                return_value={"model_size": "nano", "status": "cancelled"},
            ) as legacy_cancel,
        ):
            with TestClient(app) as client:
                response = client.delete(
                    "/api/trainer/base-checkpoints/acquire/nano",
                    params={"family_id": "yolo11-detection"},
                )
        self.assertEqual(response.status_code, 200, response.text)
        legacy_cancel.assert_called_once_with("nano")
        fake_service.cancel.assert_not_called()

    def test_legacy_cancel_without_family_infers_unique_segmentation_transfer(self):
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        segmentation = Mock()
        segmentation.list_states.return_value = (
            {"model_size": "nano", "status": "downloading"},
        )
        segmentation.cancel.return_value = {
            "model_size": "nano",
            "status": "cancelling",
        }
        detection = Mock()
        detection.list_states.return_value = (
            {"model_size": "nano", "status": "missing"},
        )
        with (
            patch.object(dispatch, "_service", return_value=segmentation),
            patch.object(
                dispatch.legacy,
                "_checkpoint_acquisition_service",
                return_value=detection,
            ),
            patch.object(
                dispatch.legacy,
                "trainer_cancel_base_checkpoint_acquisition",
                side_effect=AssertionError("legacy Detection cancellation was invoked"),
            ),
        ):
            with TestClient(app) as client:
                response = client.delete(
                    "/api/trainer/base-checkpoints/acquire/nano"
                )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "cancelling")
        segmentation.cancel.assert_called_once_with("nano")

    def test_legacy_cancel_without_family_rejects_ambiguous_active_transfers(self):
        from gui.web.backend.api import trainer_checkpoint_dispatch as dispatch
        from gui.web.backend.main import app

        segmentation = Mock()
        segmentation.list_states.return_value = (
            {"model_size": "nano", "status": "downloading"},
        )
        detection = Mock()
        detection.list_states.return_value = (
            {"model_size": "nano", "status": "downloading"},
        )
        with (
            patch.object(dispatch, "_service", return_value=segmentation),
            patch.object(
                dispatch.legacy,
                "_checkpoint_acquisition_service",
                return_value=detection,
            ),
        ):
            with TestClient(app) as client:
                response = client.delete(
                    "/api/trainer/base-checkpoints/acquire/nano"
                )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(
            response.json()["detail"]["code"],
            "CHECKPOINT_ACQUISITION_FAMILY_REQUIRED",
        )
        segmentation.cancel.assert_not_called()


if __name__ == "__main__":
    unittest.main()

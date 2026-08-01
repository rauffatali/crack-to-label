"""Mocked safety tests for explicit YOLO11 base-checkpoint acquisition."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.models.train.ultralytics import (
    CheckpointAcquisitionError,
    CheckpointAcquisitionService,
)
from core.trainer.checkpoints import resolve_trusted_checkpoint_path


class _Response:
    def __init__(
        self,
        payload: bytes,
        *,
        url: str = "https://release-assets.githubusercontent.com/asset",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.payload = payload
        self.offset = 0
        self.url = url
        self.headers = headers or {
            "Content-Length": str(len(payload)),
            "Content-Type": "application/octet-stream",
        }

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def geturl(self) -> str:
        return self.url

    def read(self, size: int) -> bytes:
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


class _Opener:
    def __init__(self, response: _Response) -> None:
        self.response = response

    def open(self, _request, timeout: int):
        if timeout != 20:
            raise AssertionError("unexpected download timeout")
        return self.response


class UltralyticsCheckpointAcquisitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.weights = Path(self.temporary.name) / "weights"
        self.services: list[CheckpointAcquisitionService] = []

    def tearDown(self) -> None:
        for service in self.services:
            service.close()
        self.temporary.cleanup()

    def service(
        self,
        implementation=None,
        *,
        expected_sha256_by_model_size=None,
    ) -> CheckpointAcquisitionService:
        service = CheckpointAcquisitionService(
            self.weights,
            download_implementation=implementation,
            expected_sha256_by_model_size=expected_sha256_by_model_size,
        )
        self.services.append(service)
        return service

    @staticmethod
    def wait_state(
        service: CheckpointAcquisitionService,
        expected: set[str],
        timeout: float = 2.0,
    ) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = service.list_states()[0]
            if state["status"] in expected:
                return state
            time.sleep(0.01)
        raise AssertionError(f"acquisition did not reach {expected}")

    def test_success_promotes_registers_sha256_and_resolves_worker_path(self):
        payload = b"mocked-yolo11-checkpoint" * 32

        def download(_url, destination, progress, cancellation):
            self.assertFalse(cancellation.is_set())
            destination.write_bytes(payload)
            progress(len(payload), len(payload))

        service = self.service(download)
        started = service.start("nano")
        self.assertIn(started["status"], {"downloading", "available"})
        available = self.wait_state(service, {"available"})
        self.assertEqual(available["checkpoint"]["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(
            available["checkpoint"]["trust_category"],
            "DOWNLOADED_AND_LOCALLY_HASHED",
        )
        self.assertEqual(
            available["checkpoint"]["checksum_status"],
            "local_hash_cached",
        )
        provenance = available["checkpoint"]["acquisition_provenance"]
        self.assertEqual(provenance["acquisition_schema_version"], 1)
        self.assertEqual(provenance["asset_version"], "v8.3.0")
        self.assertEqual(provenance["expected_sha256"], None)
        self.assertEqual(provenance["actual_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(provenance["verification_method"], "post_download_sha256")
        self.assertEqual(provenance["downloaded_byte_count"], len(payload))
        self.assertEqual(provenance["final_approved_host"], "github.com")
        self.assertNotIn(str(self.weights), repr(provenance))
        self.assertEqual((self.weights / "yolo11n.pt").read_bytes(), payload)
        resolved = resolve_trusted_checkpoint_path(
            weights_root=self.weights,
            registry_id=available["registry_id"],
            expected_sha256=available["checkpoint"]["sha256"],
        )
        self.assertEqual(resolved, (self.weights / "yolo11n.pt").resolve())
        self.assertEqual(list(self.weights.glob("*.part")), [])

    def test_authoritative_expected_digest_is_checked_before_promotion(self):
        payload = b"authority-pinned-checkpoint"
        digest = hashlib.sha256(payload).hexdigest()

        def download(_url, destination, progress, _cancellation):
            destination.write_bytes(payload)
            progress(len(payload), len(payload))

        service = self.service(
            download,
            expected_sha256_by_model_size={"nano": digest},
        )
        service.start("nano")
        available = self.wait_state(service, {"available"})
        checkpoint = available["checkpoint"]
        self.assertEqual(checkpoint["expected_sha256"], digest)
        self.assertEqual(
            checkpoint["trust_category"],
            "AUTHORITY_CHECKSUM_VERIFIED",
        )
        self.assertEqual(
            checkpoint["verification_method"],
            "authority_manifest_sha256",
        )

    def test_authoritative_digest_mismatch_rejects_without_promotion(self):
        payload = b"not-the-approved-release"

        def download(_url, destination, progress, _cancellation):
            destination.write_bytes(payload)
            progress(len(payload), len(payload))

        service = self.service(
            download,
            expected_sha256_by_model_size={"nano": "0" * 64},
        )
        service.start("nano")
        failed = self.wait_state(service, {"failed"})
        self.assertEqual(
            failed["error_code"],
            "CHECKPOINT_AUTHORITY_CHECKSUM_MISMATCH",
        )
        self.assertFalse((self.weights / "yolo11n.pt").exists())
        self.assertEqual(list(self.weights.rglob("*.part")), [])

    def test_acquired_checkpoint_is_idempotent_and_provenance_conflict_blocks(self):
        payload = b"idempotent-checkpoint"

        def download(_url, destination, progress, _cancellation):
            destination.write_bytes(payload)
            progress(len(payload), len(payload))

        first = self.service(download)
        first.start("nano")
        available = self.wait_state(first, {"available"})
        second = self.service(lambda *_args: self.fail("idempotent start downloaded again"))
        repeated = second.start("nano")
        self.assertEqual(repeated["status"], "available")
        self.assertEqual(
            repeated["checkpoint"]["sha256"],
            available["checkpoint"]["sha256"],
        )

        provenance_path = (
            self.weights / ".checkpoint-provenance" / "yolo11n.pt.json"
        )
        conflict = __import__("json").loads(provenance_path.read_text(encoding="utf-8"))
        conflict["actual_sha256"] = "f" * 64
        provenance_path.write_text(__import__("json").dumps(conflict), encoding="utf-8")
        conflicted = second.list_states()[0]
        self.assertEqual(conflicted["status"], "missing")
        with self.assertRaises(CheckpointAcquisitionError) as caught:
            second.start("nano")
        self.assertEqual(caught.exception.code, "CHECKPOINT_DESTINATION_CONFLICT")

    def test_cancellation_removes_interrupted_partial_and_allows_retry(self):
        wrote_partial = threading.Event()

        def download(_url, destination, progress, cancellation):
            destination.write_bytes(b"partial")
            progress(7, 70)
            wrote_partial.set()
            while not cancellation.wait(0.01):
                pass
            raise RuntimeError("mock interruption")

        service = self.service(download)
        service.start("nano")
        self.assertTrue(wrote_partial.wait(1.0))
        cancelling = service.cancel("nano")
        self.assertIn(cancelling["status"], {"cancelling", "cancelled"})
        cancelled = self.wait_state(service, {"cancelled"})
        self.assertTrue(cancelled["retryable"])
        self.assertFalse((self.weights / "yolo11n.pt").exists())
        self.assertEqual(list(self.weights.glob("*.part")), [])

    def test_failed_transfer_removes_partial_and_reports_only_safe_error(self):
        def download(_url, destination, _progress, _cancellation):
            destination.write_bytes(b"partial")
            raise OSError("secret upstream diagnostic")

        service = self.service(download)
        service.start("nano")
        failed = self.wait_state(service, {"failed"})
        self.assertEqual(failed["error_code"], "CHECKPOINT_DOWNLOAD_FAILED")
        self.assertNotIn("secret", failed["safe_error_message"])
        self.assertFalse((self.weights / "yolo11n.pt").exists())
        self.assertEqual(list(self.weights.glob("*.part")), [])

    def test_destination_race_never_overwrites_existing_file(self):
        existing = b"user-file-that-appeared"

        def download(_url, destination, progress, _cancellation):
            destination.write_bytes(b"downloaded")
            self.weights.mkdir(parents=True, exist_ok=True)
            (self.weights / "yolo11n.pt").write_bytes(existing)
            progress(10, 10)

        service = self.service(download)
        service.start("nano")
        failed = self.wait_state(service, {"failed"})
        self.assertEqual(failed["error_code"], "CHECKPOINT_DESTINATION_CONFLICT")
        self.assertEqual((self.weights / "yolo11n.pt").read_bytes(), existing)
        self.assertEqual(list(self.weights.glob("*.part")), [])

    def test_https_redirect_host_size_and_binary_content_are_bounded(self):
        target = self.weights / "fixture.part"
        cancel = threading.Event()
        progress = lambda _downloaded, _total: None
        cases = (
            _Response(b"payload", url="https://example.test/asset"),
            _Response(
                b"payload",
                headers={
                    "Content-Length": str(1024 * 1024 * 1024 + 1),
                    "Content-Type": "application/octet-stream",
                },
            ),
            _Response(
                b"<html>not a checkpoint</html>",
                headers={
                    "Content-Length": "29",
                    "Content-Type": "text/html",
                },
            ),
        )
        for response in cases:
            with self.subTest(url=response.url, headers=response.headers):
                target.unlink(missing_ok=True)
                with patch(
                    "core.models.train.ultralytics.checkpoint_acquisition.build_opener",
                    return_value=_Opener(response),
                ):
                    with self.assertRaises(OSError):
                        CheckpointAcquisitionService._download_https(
                            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
                            target,
                            progress,
                            cancel,
                        )
                self.assertFalse(target.exists())

    def test_only_nano_small_are_acquirable_and_worker_has_no_network_path(self):
        service = self.service(lambda *_args: None)
        with self.assertRaises(CheckpointAcquisitionError) as caught:
            service.start("medium")
        self.assertEqual(caught.exception.code, "CHECKPOINT_ACQUISITION_UNSUPPORTED")

        worker = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "train"
            / "ultralytics"
            / "ultralytics_training_worker.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("checkpoint_acquisition", worker)
        self.assertNotIn("urlopen", worker)
        self.assertNotIn("requests.", worker)
        self.assertNotIn("attempt_download", worker)


if __name__ == "__main__":
    unittest.main()

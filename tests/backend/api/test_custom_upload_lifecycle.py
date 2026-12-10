from __future__ import annotations

import asyncio
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gui.web.backend.api import ai
from gui.web.backend.schemas import AIConfigRequest
from gui.web.backend.services import custom_model_uploads as uploads
from gui.web.backend.session import SessionState


class FakeUpload:
    def __init__(
        self,
        data: bytes,
        filename: str = "model.pt",
        *,
        headers: dict[str, str] | None = None,
        fail_after_reads: int | None = None,
        on_read=None,
    ) -> None:
        self.filename = filename
        self.headers = headers or {}
        self._data = data
        self._offset = 0
        self._reads = 0
        self._fail_after_reads = fail_after_reads
        self._on_read = on_read
        self.read_sizes: list[int] = []
        self.closed = False

    async def read(self, size: int) -> bytes:
        self.read_sizes.append(size)
        if self._on_read is not None:
            self._on_read(self)
        if self._fail_after_reads is not None and self._reads >= self._fail_after_reads:
            raise OSError("synthetic stream failure")
        self._reads += 1
        result = self._data[self._offset : self._offset + size]
        self._offset += len(result)
        await asyncio.sleep(0)
        return result

    async def close(self) -> None:
        self.closed = True


def run(coro):
    return asyncio.run(coro)


class CustomUploadLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve() / "weights"
        self.enterContext(patch.dict(os.environ, {
            "CRACK_TO_LABEL_APP_ROOT": str(Path(self.temp_dir.name).resolve() / "app")
        }))
        self.policy = uploads.UploadPolicy(
            max_file_bytes=16,
            max_managed_bytes=32,
            chunk_bytes=4,
            stale_temp_age_seconds=10,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def artifacts(self) -> list[Path]:
        if not self.root.exists():
            return []
        lock = self.root / ".storage.lock"
        if lock.exists():
            self.assertEqual(lock.read_bytes(), b"\0")
            self.assertEqual(lock.stat().st_nlink, 1)
        return [path for path in self.root.iterdir() if path != lock]

    def test_small_upload_streams_and_promotes_atomically(self) -> None:
        observed_final_files: list[list[Path]] = []

        def observe(_upload) -> None:
            finals = [
                path
                for path in self.artifacts()
                if path.suffix.lower() in uploads.SUPPORTED_WEIGHT_EXTENSIONS
            ]
            observed_final_files.append(finals)

        source = FakeUpload(b"abcdefgh", on_read=observe)
        stored = run(
            uploads.store_custom_weights(source, self.root, policy=self.policy)
        )

        self.assertEqual(stored.path.read_bytes(), b"abcdefgh")
        self.assertEqual(stored.size, 8)
        self.assertTrue(all(not paths for paths in observed_final_files))
        self.assertTrue(all(size == 4 for size in source.read_sizes))
        self.assertFalse(any(path.name.startswith(uploads.TEMP_PREFIX) for path in self.artifacts()))

    def test_empty_and_unsupported_uploads_are_rejected_without_artifacts(self) -> None:
        for source, status in (
            (FakeUpload(b"", "empty.pt"), 400),
            (FakeUpload(b"data", "model.onnx"), 415),
        ):
            with self.subTest(filename=source.filename):
                with self.assertRaises(uploads.UploadPolicyError) as caught:
                    run(uploads.store_custom_weights(source, self.root, policy=self.policy))
                self.assertEqual(caught.exception.status_code, status)
                self.assertEqual(self.artifacts(), [])

    def test_extension_is_case_insensitive_and_unicode_name_is_safe(self) -> None:
        stored = run(
            uploads.store_custom_weights(
                FakeUpload(b"data", "mödel.PTH"), self.root, policy=self.policy
            )
        )
        self.assertEqual(stored.original_name, "mödel.PTH")
        self.assertEqual(stored.path.suffix, ".pth")
        self.assertEqual(stored.path.parent, self.root.resolve())

    def test_declared_and_streamed_size_limits_are_enforced(self) -> None:
        declared = FakeUpload(
            b"small", headers={"content-length": "17"}
        )
        streamed = FakeUpload(b"x" * 17)
        for source in (declared, streamed):
            with self.subTest(headers=source.headers):
                with self.assertRaises(uploads.UploadPolicyError) as caught:
                    run(uploads.store_custom_weights(source, self.root, policy=self.policy))
                self.assertEqual(caught.exception.status_code, 413)
                self.assertEqual(self.artifacts(), [])

    def test_limit_is_enforced_without_content_length_and_stops_reading(self) -> None:
        source = FakeUpload(b"x" * 40)
        with self.assertRaises(uploads.UploadPolicyError):
            run(uploads.store_custom_weights(source, self.root, policy=self.policy))
        self.assertEqual(len(source.read_sizes), 5)
        self.assertTrue(all(size == 4 for size in source.read_sizes))

    def test_path_like_client_names_cannot_escape_managed_root(self) -> None:
        for name in ("../model.pt", "..\\model.pt", "C:\\outside\\model.pt"):
            with self.subTest(name=name):
                stored = run(
                    uploads.store_custom_weights(
                        FakeUpload(b"data", name), self.root, policy=self.policy
                    )
                )
                self.assertEqual(stored.path.parent, self.root.resolve())
                self.assertNotIn("model", stored.path.stem)

    def test_managed_reference_is_safe_and_resolves_only_inside_root(self) -> None:
        stored = run(
            uploads.store_custom_weights(
                FakeUpload(b"data"), self.root, policy=self.policy
            )
        )
        reference = uploads.managed_upload_reference(stored.path, self.root)
        self.assertTrue(reference.startswith("managed:"))
        self.assertNotIn(str(self.root), reference)
        self.assertEqual(
            uploads.resolve_managed_upload_reference(reference, self.root),
            stored.path,
        )
        with self.assertRaises(uploads.UploadPolicyError):
            uploads.resolve_managed_upload_reference(
                "managed:../outside.pt", self.root
            )

    def test_duplicate_names_get_distinct_immutable_destinations(self) -> None:
        async def upload_both():
            return await asyncio.gather(
                uploads.store_custom_weights(
                    FakeUpload(b"first", "same.pt"), self.root, policy=self.policy
                ),
                uploads.store_custom_weights(
                    FakeUpload(b"second", "same.pt"), self.root, policy=self.policy
                ),
            )

        first, second = run(upload_both())
        self.assertNotEqual(first.path, second.path)
        self.assertEqual(first.path.read_bytes(), b"first")
        self.assertEqual(second.path.read_bytes(), b"second")

    def test_midstream_failure_removes_temp_and_preserves_existing_file(self) -> None:
        self.root.mkdir(parents=True)
        existing = self.root / "existing.pt"
        existing.write_bytes(b"working")
        source = FakeUpload(b"abcdefgh", fail_after_reads=1)
        with self.assertRaises(OSError):
            run(uploads.store_custom_weights(source, self.root, policy=self.policy))
        self.assertEqual(existing.read_bytes(), b"working")
        self.assertEqual(self.artifacts(), [existing])

    def test_promotion_failure_removes_temp_and_leaves_completed_files(self) -> None:
        self.root.mkdir(parents=True)
        existing = self.root / "existing.pt"
        existing.write_bytes(b"working")
        with patch.object(uploads.os, "replace", side_effect=OSError("promotion failed")):
            with self.assertRaises(OSError):
                run(
                    uploads.store_custom_weights(
                        FakeUpload(b"complete"), self.root, policy=self.policy
                    )
                )
        self.assertEqual(existing.read_bytes(), b"working")
        self.assertEqual(self.artifacts(), [existing])

    def test_total_quota_rejects_without_removing_valid_uploads(self) -> None:
        self.root.mkdir(parents=True)
        existing = self.root / "existing.pt"
        existing.write_bytes(b"x" * 29)
        with self.assertRaises(uploads.UploadPolicyError) as caught:
            run(
                uploads.store_custom_weights(
                    FakeUpload(b"data"), self.root, policy=self.policy
                )
            )
        self.assertEqual(caught.exception.status_code, 413)
        self.assertEqual(existing.stat().st_size, 29)
        self.assertEqual(self.artifacts(), [existing])

    def test_concurrent_uploads_cannot_overcommit_managed_quota(self) -> None:
        policy = uploads.UploadPolicy(
            max_file_bytes=8, max_managed_bytes=10, chunk_bytes=2
        )

        async def upload_both():
            return await asyncio.gather(
                uploads.store_custom_weights(
                    FakeUpload(b"a" * 6), self.root, policy=policy
                ),
                uploads.store_custom_weights(
                    FakeUpload(b"b" * 6), self.root, policy=policy
                ),
                return_exceptions=True,
            )

        results = run(upload_both())
        self.assertEqual(sum(isinstance(item, uploads.StoredUpload) for item in results), 1)
        errors = [item for item in results if isinstance(item, uploads.UploadPolicyError)]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].status_code, 413)
        self.assertLessEqual(sum(path.stat().st_size for path in self.artifacts()), 10)
        self.assertFalse(any(path.name.startswith(uploads.TEMP_PREFIX) for path in self.artifacts()))

    def test_stale_temp_cleanup_is_owned_bounded_and_preserves_final_files(self) -> None:
        self.root.mkdir(parents=True)
        stale = self.root / f"{uploads.TEMP_PREFIX}stale{uploads.TEMP_SUFFIX}"
        recent = self.root / f"{uploads.TEMP_PREFIX}recent{uploads.TEMP_SUFFIX}"
        unrelated = self.root / ".other.tmp"
        final = self.root / "valid.pt"
        for path in (stale, recent, unrelated, final):
            path.write_bytes(b"x")
        now = time.time()
        os.utime(stale, (now - 20, now - 20))

        removed = uploads.cleanup_stale_upload_temps(
            self.root, stale_after_seconds=10, now=now
        )
        self.assertEqual(removed, 1)
        self.assertFalse(stale.exists())
        self.assertTrue(recent.exists())
        self.assertTrue(unrelated.exists())
        self.assertTrue(final.exists())

    def test_cleanup_never_removes_a_currently_active_temp(self) -> None:
        self.root.mkdir(parents=True)
        active = (
            self.root / f"{uploads.TEMP_PREFIX}active{uploads.TEMP_SUFFIX}"
        ).resolve()
        active.write_bytes(b"x")
        old = time.time() - 100
        os.utime(active, (old, old))
        with uploads._storage_lock:
            uploads._active_temp_sizes[active] = 1
        try:
            removed = uploads.cleanup_stale_upload_temps(
                self.root, stale_after_seconds=10, now=time.time()
            )
            self.assertEqual(removed, 0)
            self.assertTrue(active.exists())
        finally:
            with uploads._storage_lock:
                uploads._active_temp_sizes.pop(active, None)

    def test_cleanup_does_not_delete_selected_or_inactive_completed_models(self) -> None:
        self.root.mkdir(parents=True)
        selected = self.root / "selected.pt"
        inactive = self.root / "inactive.pth"
        selected.write_bytes(b"selected")
        inactive.write_bytes(b"inactive")
        session = SessionState(
            ai_config={"weights": "custom", "custom_path": str(selected)}
        )

        self.assertEqual(
            uploads.cleanup_stale_upload_temps(
                self.root, stale_after_seconds=0, now=time.time() + 1
            ),
            0,
        )
        self.assertEqual(session.ai_config["custom_path"], str(selected))
        self.assertTrue(selected.exists())
        self.assertTrue(inactive.exists())

    def test_repeated_failed_uploads_do_not_accumulate_artifacts(self) -> None:
        for _ in range(5):
            with self.assertRaises(OSError):
                run(
                    uploads.store_custom_weights(
                        FakeUpload(b"abcdefgh", fail_after_reads=1),
                        self.root,
                        policy=self.policy,
                    )
                )
        self.assertEqual(self.artifacts(), [])

    def test_environment_policy_is_configurable_and_safely_clamped(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CTL_CUSTOM_UPLOAD_MAX_FILE_BYTES": "123",
                "CTL_CUSTOM_UPLOAD_MAX_MANAGED_BYTES": "100",
            },
        ):
            policy = uploads.upload_policy_from_environment()
        self.assertEqual(policy.max_file_bytes, 123)
        self.assertEqual(policy.max_managed_bytes, 123)

    def test_endpoint_closes_upload_and_maps_policy_errors(self) -> None:
        source = FakeUpload(b"", "empty.pt")
        with self.assertRaises(HTTPException) as caught:
            run(ai.upload_custom_weights(source))
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.detail, "The uploaded weights file is empty.")
        self.assertTrue(source.closed)

    def test_endpoint_success_schema_remains_compatible(self) -> None:
        source = FakeUpload(b"valid")
        result = run(ai.upload_custom_weights(source))
        self.assertTrue(result["ok"])
        self.assertTrue(result["path"].startswith("managed:"))
        self.assertNotIn(str(Path(self.temp_dir.name).resolve()), result["path"])
        self.assertTrue(
            uploads.resolve_managed_upload_reference(
                result["path"],
                uploads.managed_weights_root(),
            ).is_file()
        )
        self.assertTrue(source.closed)

    def test_model_configuration_resolves_managed_reference_server_side(self) -> None:
        managed_root = uploads.managed_weights_root(create=True)
        stored = run(
            uploads.store_custom_weights(
                FakeUpload(b"valid"), managed_root, policy=self.policy
            )
        )
        reference = uploads.managed_upload_reference(stored.path, managed_root)
        descriptor = ai.find_model_descriptor("Object Detection", "YOLO11")
        self.assertIsNotNone(descriptor)
        session = SessionState()
        class InlineThread:
            def __init__(self, *, target, **_kwargs):
                self._target = target

            def start(self) -> None:
                self._target()

        body = AIConfigRequest(
            category="Object Detection",
            model="YOLO11",
            size=descriptor.default_size,
            weights="custom",
            custom_path=reference,
            trust_acknowledged=True,
        )
        with (
            patch.object(ai, "_require_session", return_value=session),
            patch.object(ai, "_HYPES_OK", False),
            # This API contract test stubs model loading, not the model runtime.
            patch.object(ai, "_REGISTRY_OK", True),
            patch.object(ai.threading, "Thread", InlineThread),
            patch.object(ai, "_load_model_thread") as load,
        ):
            response = ai.set_ai_config(body)

        self.assertTrue(response.success)
        load.assert_called_once()
        self.assertEqual(load.call_args.args[3], str(stored.path))
        self.assertEqual(session.ai_config["custom_path"], reference)
        self.assertNotIn(str(self.temp_dir.name), session.ai_config["custom_path"])

    def test_missing_managed_reference_is_rejected_without_starting_load(self) -> None:
        descriptor = ai.find_model_descriptor("Object Detection", "YOLO11")
        session = SessionState()
        body = AIConfigRequest(
            category="Object Detection",
            model="YOLO11",
            size=descriptor.default_size,
            weights="custom",
            custom_path="managed:" + "0" * 32 + ".pt",
        )
        with (
            patch.object(ai, "_require_session", return_value=session),
            patch.object(ai, "_HYPES_OK", False),
            patch.object(ai, "_REGISTRY_OK", True),
            patch.object(ai, "_load_model_thread") as load,
        ):
            with self.assertRaises(HTTPException) as caught:
                ai.set_ai_config(body)
        self.assertEqual(caught.exception.status_code, 404)
        self.assertIsNone(session.ai_attempt_id)
        load.assert_not_called()

    def test_endpoint_internal_error_is_safe_and_has_no_raw_path(self) -> None:
        source = FakeUpload(b"data")
        secret = r"C:\\Users\\private\\model.pt"
        with patch.object(
            ai,
            "store_custom_weights",
            side_effect=OSError(secret),
        ):
            with self.assertRaises(HTTPException) as caught:
                run(ai.upload_custom_weights(source))
        self.assertEqual(caught.exception.status_code, 500)
        self.assertNotIn("Users", str(caught.exception.detail))
        self.assertTrue(source.closed)


if __name__ == "__main__":
    unittest.main()

"""Authenticated launcher/worker identity contract tests."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from core.trainer.worker_identity import (
    WORKER_HANDSHAKE_SCHEMA_VERSION,
    is_descendant,
    verify_handshake,
    verify_heartbeat,
)
from core.trainer.local_execution import (
    ALIVE_AUTHENTICATED,
    IDENTITY_MISMATCH,
    INSPECTION_TEMPORARILY_UNAVAILABLE,
    inspect_process_liveness,
    process_exists,
)


class WorkerIdentityTests(unittest.TestCase):
    def _handshake(self) -> dict[str, object]:
        return {
            "schema_version": WORKER_HANDSHAKE_SCHEMA_VERSION,
            "run_id": "train-run-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "attempt_id": "attempt-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "execution_bundle_digest": "sha256:" + "c" * 64,
            "worker_token": "secret-token",
            "worker_pid": 222,
            "worker_parent_pid": 111,
            "worker_start_identity": "worker-start",
            "worker_executable_identity": "worker-executable",
            "started_at": "2026-01-01T00:00:00+00:00",
        }

    def test_legitimate_descendant_handshake_is_accepted(self):
        handshake = self._handshake()
        with (
            patch("core.trainer.worker_identity.process_parent", side_effect=lambda pid: 111 if pid == 222 else None),
            patch("core.trainer.worker_identity.process_executable", return_value=sys.executable),
            patch("core.trainer.worker_identity.executable_identity", return_value="worker-executable"),
            patch("core.trainer.local_execution.process_exists", return_value=True),
            patch("core.trainer.local_execution.process_start_identity", side_effect=lambda pid: "worker-start" if pid == 222 else "launcher-start"),
        ):
            ok, reason = verify_handshake(
                handshake,
                run_id=str(handshake["run_id"]),
                attempt_id=str(handshake["attempt_id"]),
                execution_bundle_digest=str(handshake["execution_bundle_digest"]),
                worker_token="secret-token",
                launcher_pid=111,
                launcher_start_identity="launcher-start",
            )
        self.assertTrue(ok, reason)

    def test_non_descendant_and_mismatched_token_are_rejected(self):
        handshake = self._handshake()
        with patch("core.trainer.worker_identity.process_parent", return_value=999):
            self.assertFalse(is_descendant(222, 111, launcher_start_identity="launcher-start"))
        with (
            patch("core.trainer.worker_identity.process_parent", side_effect=lambda pid: 111 if pid == 222 else None),
            patch("core.trainer.worker_identity.process_executable", return_value=sys.executable),
            patch("core.trainer.worker_identity.executable_identity", return_value="worker-executable"),
            patch("core.trainer.local_execution.process_exists", return_value=True),
            patch("core.trainer.local_execution.process_start_identity", side_effect=lambda pid: "worker-start" if pid == 222 else "launcher-start"),
        ):
            ok, reason = verify_handshake(
                handshake,
                run_id=str(handshake["run_id"]),
                attempt_id=str(handshake["attempt_id"]),
                execution_bundle_digest=str(handshake["execution_bundle_digest"]),
                worker_token="wrong-token",
                launcher_pid=111,
                launcher_start_identity="launcher-start",
            )
        self.assertFalse(ok)
        self.assertEqual(reason, "WORKER_TOKEN_MISMATCH")

    def test_pid_reuse_and_heartbeat_identity_are_rejected(self):
        handshake = self._handshake()
        heartbeat = {
            "schema_version": 1,
            "run_id": handshake["run_id"],
            "attempt_id": handshake["attempt_id"],
            "worker_token": "secret-token",
            "process_id": 222,
            "parent_pid": 111,
            "process_start_identity": "reused-start",
            "executable_identity": "worker-executable",
        }
        ok, reason = verify_heartbeat(
            heartbeat,
            handshake=handshake,
            run_id=str(handshake["run_id"]),
            attempt_id=str(handshake["attempt_id"]),
            worker_token="secret-token",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "HEARTBEAT_IDENTITY_MISMATCH")

    def test_windows_parameter_inspection_failure_does_not_crash_supervision(self):
        """WinError 87 is treated as a bounded non-live inspection result."""
        with (
            patch("core.trainer.local_execution.os.name", "nt"),
            patch(
                "core.trainer.local_execution.process_start_identity",
                side_effect=OSError(87, "The parameter is incorrect."),
            ),
        ):
            self.assertFalse(process_exists(12345, "known-start"))

    def test_liveness_outcomes_distinguish_transient_inspection_and_identity(self):
        with (
            patch("core.trainer.local_execution.os.name", "nt"),
            patch(
                "core.trainer.local_execution.process_start_identity",
                side_effect=OSError(87, "The parameter is incorrect."),
            ),
        ):
            self.assertEqual(
                inspect_process_liveness(12345, "known-start"),
                INSPECTION_TEMPORARILY_UNAVAILABLE,
            )
        with (
            patch("core.trainer.local_execution.os.name", "nt"),
            patch(
                "core.trainer.local_execution.process_start_identity",
                return_value="actual-start",
            ),
        ):
            self.assertEqual(
                inspect_process_liveness(12345, "known-start"),
                IDENTITY_MISMATCH,
            )
            self.assertEqual(
                inspect_process_liveness(12345, "actual-start"),
                ALIVE_AUTHENTICATED,
            )


if __name__ == "__main__":
    unittest.main()

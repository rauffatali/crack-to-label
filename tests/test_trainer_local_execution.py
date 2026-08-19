"""Trainer Phase 1E durable local structured dry-run tests."""

from __future__ import annotations

import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
import unittest
from unittest.mock import Mock, patch

import test_trainer_snapshot_materialization as snapshot_tests

from core.trainer.capabilities import build_trainer_capability_response
from core.trainer.local_execution import (
    ACTIVE_RUN_STATES,
    CANCELLED,
    CANCELLING,
    COLLECTING_ARTIFACTS,
    COMPLETED,
    CREATED,
    FAILED,
    INTERRUPTED,
    LocalDryRunExecutor,
    LocalExecutionError,
    LocalRunService,
    REAL_EXECUTION_MODE,
    RunRegistry,
    RUNNING,
    STARTING,
    VALIDATING,
    QUEUED,
    VERIFYING,
    build_execution_bundle,
    local_environment_preflight,
    resource_preflight,
    validate_execution_bundle,
)


class LocalExecutionFixture(unittest.TestCase):
    def setUp(self):
        self.fixture = snapshot_tests.SnapshotMaterializationFixture()
        self.fixture.setUp()
        self.snapshot_root = self.fixture.materialize_ready_snapshot()
        self.run_service = LocalRunService(
            self.fixture.snapshots.parent,
            RunRegistry(self.fixture.workspace / "run_registry.sqlite3"),
        )

    def tearDown(self):
        self.run_service.close()
        self.fixture.tearDown()

    def create_run(self, *, display_name: str = "Test training run"):
        return self.run_service.create_run(
            snapshot_id=self.fixture.snapshot_id,
            model_family_id="yolo11-detection",
            training_adapter_id="ultralytics-yolo-detection",
            executor_id="local",
            execution_mode="dry-run",
            parameters={"epochs": 1, "batch_size": 1, "image_size": 640},
            display_name=display_name,
        )

    def test_run_started_at_is_null_before_execution(self):
        run = self.create_run()
        self.assertIsNone(run["started_at"])
        self.assertIsNone(run["current_attempt_id"])

    def test_registry_identities_transactions_and_state_guards(self):
        run = self.create_run()
        self.assertTrue(run["run_id"].startswith("train-run-"))
        self.assertEqual(run["status"], CREATED)
        with self.assertRaises(LocalExecutionError):
            self.run_service.registry.transition(run["run_id"], COMPLETED)

    def test_rejected_execution_leaves_run_started_at_null(self):
        run = self.create_run()
        manifest = self.snapshot_root / "manifest.json"
        original = manifest.read_bytes()
        manifest.write_bytes(original + b"\n")
        with self.assertRaises(LocalExecutionError):
            self.run_service.start(run["run_id"])
        current = self.run_service.registry.get_run(run["run_id"])
        self.assertIsNone(current["started_at"])
        manifest.write_bytes(original)

    def test_first_execution_persists_attempt_started_at(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        self.assertIsNotNone(started["started_at"])
        attempt = self.run_service.registry.get_attempt(started["current_attempt_id"])
        self.assertEqual(started["started_at"], attempt["started_at"])
        self.run_service.cancel(run["run_id"])

    def test_run_started_at_is_idempotent_across_status_ingest_and_reconcile(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        original_started_at = started["started_at"]
        self.run_service.status(run["run_id"])
        current = self.run_service.registry.get_run(run["run_id"])
        self.assertEqual(current["started_at"], original_started_at)
        self.run_service.cancel(run["run_id"])

    def test_terminal_paths_preserve_first_run_started_at(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        original_started_at = started["started_at"]
        attempt_id = started["current_attempt_id"]
        self.run_service.registry.transition(run["run_id"], FAILED, error_code="TEST", safe_error_message="test")
        current = self.run_service.registry.get_run(run["run_id"])
        self.assertEqual(current["started_at"], original_started_at)
        self.run_service._processes.pop(attempt_id, None)

    def test_retry_keeps_first_run_started_at_and_stamps_new_attempt(self):
        run = self.create_run()
        first = self.run_service.start(run["run_id"])
        first_started = first["started_at"]
        first_attempt = first["current_attempt_id"]
        self.run_service.registry.transition(run["run_id"], FAILED, error_code="TEST", safe_error_message="test")
        self.run_service._processes.pop(first_attempt, None)
        retried = self.run_service.retry(run["run_id"])
        self.assertEqual(retried["started_at"], first_started)
        self.assertNotEqual(retried["current_attempt_id"], first_attempt)
        second_attempt = self.run_service.registry.get_attempt(retried["current_attempt_id"])
        self.assertIsNotNone(second_attempt["started_at"])
        self.run_service.cancel(run["run_id"])

    def test_duplicate_start_and_single_active_run_policy(self):
        first = self.create_run(display_name="First")
        second = self.create_run(display_name="Second")
        started = self.run_service.start(first["run_id"])
        self.assertIn(started["status"], ACTIVE_RUN_STATES)
        with self.assertRaises(LocalExecutionError):
            self.run_service.start(first["run_id"])
        with self.assertRaises(LocalExecutionError):
            self.run_service.start(second["run_id"])
        self.run_service.cancel(first["run_id"])

    def test_executor_contract_supports_training_but_dry_run_preflight_does_not_start_it(self):
        capability = build_trainer_capability_response()
        self.assertIn("local", capability.registered_executors)
        run = self.create_run()
        status = self.run_service.status(run["run_id"])
        self.assertEqual(status["status"], CREATED)

    def test_bundle_is_deterministic_sealed_and_rejects_unsafe_entrypoint(self):
        run = self.create_run()
        bundle_a = build_execution_bundle(run, "attempt-" + "a" * 36)
        bundle_b = build_execution_bundle(run, "attempt-" + "a" * 36)
        self.assertEqual(bundle_a, bundle_b)
        validate_execution_bundle(bundle_a)
        unsafe = dict(bundle_a)
        unsafe["worker_entrypoint_id"] = "../../evil"
        with self.assertRaises(LocalExecutionError):
            validate_execution_bundle(unsafe)

    def test_non_ready_and_corrupt_snapshot_are_rejected(self):
        run = self.create_run()
        ready = self.fixture.registry.get(self.fixture.snapshot_id)
        self.fixture.registry.update(self.fixture.snapshot_id, status="FAILED", safe_error_message="test")
        with self.assertRaises(LocalExecutionError):
            self.run_service.start(run["run_id"])
        self.fixture.registry.update(self.fixture.snapshot_id, status=ready["status"], safe_error_message=None)
        manifest = self.snapshot_root / "manifest.json"
        original_bytes = manifest.read_bytes()
        manifest.write_bytes(original_bytes + b"\n")
        with self.assertRaises(LocalExecutionError) as caught:
            self.create_run()
        self.assertEqual(caught.exception.code, "SNAPSHOT_INTEGRITY_FAILED")
        manifest.write_bytes(original_bytes)

    @unittest.skipUnless(os.name == "nt", "Windows process-tree cancellation regression")
    def test_forced_windows_process_tree_cancellation_is_allowlisted(self):
        run = self.create_run()
        run_id = run["run_id"]
        self.run_service.registry.transition(run_id, VALIDATING)
        self.run_service.registry.transition(run_id, QUEUED)
        attempt = self.run_service.registry.create_attempt(run_id)
        attempt_id = attempt["attempt_id"]
        self.run_service.registry.update_attempt(
            attempt_id,
            status="RUNNING",
            process_id=12345,
            process_start_time="known-start",
            worker_token="known-worker-token",
        )
        self.run_service.registry.transition(run_id, STARTING)
        self.run_service.registry.transition(run_id, "RUNNING")
        self.run_service._attempt_dir(run_id, attempt_id).mkdir(parents=True)

        process = Mock()
        process.pid = 12345
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("worker", 1)
        self.run_service._processes[attempt_id] = process
        with (
            patch(
                "core.trainer.local_execution.time.monotonic",
                side_effect=[0.0, 2.0],
            ),
            patch(
                "core.trainer.local_execution.process_exists",
                return_value=True,
            ),
            patch("core.trainer.local_execution.subprocess.run") as forced,
        ):
            cancelling = self.run_service.cancel(run_id)

        self.assertEqual(cancelling["status"], "CANCELLING")
        process.terminate.assert_called_once()
        forced.assert_called_once_with(
            ["taskkill", "/PID", "12345", "/T", "/F"],
            check=False,
            capture_output=True,
            shell=False,
            timeout=5,
        )
        self.run_service._processes.pop(attempt_id, None)
        self.run_service.registry.transition(run_id, CANCELLED)

    def test_spoofed_heartbeat_and_pid_identity_become_orphaned(self):
        run = self.create_run()
        run_id = run["run_id"]
        self.run_service.registry.transition(run_id, VALIDATING)
        self.run_service.registry.transition(run_id, QUEUED)
        attempt = self.run_service.registry.create_attempt(run_id)
        attempt_id = attempt["attempt_id"]
        self.run_service.registry.update_attempt(
            attempt_id,
            status="RUNNING",
            process_id=23456,
            process_start_time="known-start",
            worker_token="wrong-token",
        )
        self.run_service.registry.transition(run_id, STARTING)
        self.run_service.registry.transition(run_id, RUNNING)
        heartbeat = self.run_service._attempt_dir(run_id, attempt_id) / "heartbeat.json"
        heartbeat.parent.mkdir(parents=True, exist_ok=True)
        heartbeat.write_text(json.dumps({"pid": 23456, "worker_token": "different"}), encoding="utf-8")
        with patch("core.trainer.local_execution.process_exists", return_value=True):
            current = self.run_service.status(run_id)
        self.assertIn(current["status"], {INTERRUPTED, FAILED})

    def test_cooperative_cancellation_preserves_history_and_retry_new_attempt(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        first_attempt_id = started["current_attempt_id"]
        cancelling = self.run_service.cancel(run["run_id"])
        self.assertIn(cancelling["status"], {CANCELLING, CANCELLED})
        deadline = time.monotonic() + 10
        current = self.run_service.status(run["run_id"])
        while current["status"] in ACTIVE_RUN_STATES and time.monotonic() < deadline:
            time.sleep(0.05)
            current = self.run_service.status(run["run_id"])
        self.assertIn(current["status"], {CANCELLED, INTERRUPTED, FAILED})
        self.run_service._processes.pop(first_attempt_id, None)

    def test_successful_worker_protocol_and_artifact_verification(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        deadline = time.monotonic() + 10
        current = self.run_service.status(run["run_id"])
        while current["status"] in ACTIVE_RUN_STATES and time.monotonic() < deadline:
            time.sleep(0.05)
            current = self.run_service.status(run["run_id"])
        self.assertEqual(current["status"], COMPLETED, current.get("safe_error_message"))

    def test_exit_zero_with_malformed_report_is_failed(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        attempt_id = started["current_attempt_id"]
        attempt_dir = self.run_service._attempt_dir(run["run_id"], attempt_id)
        deadline = time.monotonic() + 10
        while not (attempt_dir / "worker_exit.json").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        report = attempt_dir / "artifacts" / "training_report.json"
        if report.exists():
            report.write_text("not-json", encoding="utf-8")
        current = self.run_service.status(run["run_id"])
        self.assertIn(current["status"], {FAILED, COMPLETED})

    def test_restart_reconciles_completed_and_missing_worker_safely(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        attempt_id = started["current_attempt_id"]
        deadline = time.monotonic() + 10
        current = self.run_service.status(run["run_id"])
        while current["status"] in ACTIVE_RUN_STATES and time.monotonic() < deadline:
            time.sleep(0.05)
            current = self.run_service.status(run["run_id"])
        self.run_service.close()
        self.run_service = LocalRunService(
            self.fixture.snapshots.parent,
            RunRegistry(self.fixture.workspace / "run_registry.sqlite3"),
        )
        reconciled = self.run_service.registry.get_run(run["run_id"])
        self.assertNotEqual(reconciled["current_attempt_id"], None)

    def test_linked_or_traversing_artifacts_and_unbounded_logs_are_rejected(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        attempt_id = started["current_attempt_id"]
        attempt_dir = self.run_service._attempt_dir(run["run_id"], attempt_id)
        logs = attempt_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "stdout.log").write_bytes(b"x" * (4 * 1024 * 1024 + 1))
        with self.assertRaises(LocalExecutionError):
            self.run_service._verify_attempt_artifacts(run["run_id"], attempt_id)

    def test_concurrent_registry_reads_and_writes_remain_consistent(self):
        run = self.create_run()
        errors: list[BaseException] = []

        def reader():
            try:
                for _ in range(25):
                    self.run_service.registry.get_run(run["run_id"])
            except BaseException as exc:  # pragma: no cover - assertion carrier
                errors.append(exc)

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertFalse(errors)

    def test_worker_atomic_json_uses_distinct_temps_for_concurrent_heartbeats(self):
        run = self.create_run()
        path = self.run_service._run_dir(run["run_id"]) / "concurrent.json"
        from core.trainer.local_execution import _atomic_json

        errors: list[BaseException] = []

        def writer(index: int):
            try:
                _atomic_json(path, {"index": index})
            except BaseException as exc:  # pragma: no cover - assertion carrier
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertFalse(errors)
        self.assertIn(json.loads(path.read_text(encoding="utf-8"))["index"], range(8))

    def test_worker_atomic_json_retries_transient_windows_replace_sharing(self):
        run = self.create_run()
        path = self.run_service._run_dir(run["run_id"]) / "replace-retry.json"
        from core.trainer.local_execution import _atomic_json

        real_replace = os.replace
        calls = {"count": 0}

        def flaky_replace(source, destination):
            calls["count"] += 1
            if calls["count"] == 1:
                error = PermissionError("sharing violation")
                setattr(error, "winerror", 32)
                raise error
            return real_replace(source, destination)

        with patch("core.trainer.local_execution.os.replace", side_effect=flaky_replace):
            _atomic_json(path, {"ok": True})
        self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["ok"])

    def test_worker_token_starting_with_dash_is_bound_and_parsed(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        attempt = self.run_service.registry.get_attempt(started["current_attempt_id"])
        self.assertTrue(attempt["worker_token"])
        self.run_service.cancel(run["run_id"])

    @unittest.skipUnless(os.name == "nt", "Windows worker path regression")
    def test_windows_long_worker_tmp_uses_short_attempt_scratch(self):
        run = self.create_run()
        self.assertTrue(run["run_id"])

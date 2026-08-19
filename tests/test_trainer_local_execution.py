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
        self.fixture = snapshot_tests.SnapshotMaterializationFixture(
            methodName="test_snapshot_id_determinism_and_distinct_digest"
        )
        self.fixture.setUp()
        self.workspace = self.fixture.workspace
        self.snapshots = self.fixture.snapshots
        snapshot_service = self.fixture.service()
        submitted = self.fixture.submit(snapshot_service)
        ready = self.fixture.wait_terminal(snapshot_service, submitted["snapshot_id"])
        self.assertEqual(ready["state"], "READY", ready.get("failure_message"))
        self.snapshot_service = snapshot_service
        self.snapshot_id = submitted["snapshot_id"]
        self.run_service = LocalRunService(
            self.snapshots.parent, self.snapshot_service.registry
        )

    def tearDown(self):
        self.run_service.close()
        self.fixture.tearDown()

    def create_run(self):
        return self.run_service.create_run(
            snapshot_id=self.snapshot_id,
            model_family_id="yolo11-detection",
            training_adapter_id="ultralytics-yolo-detection",
            executor_id="local",
            execution_mode="structured_dry_run",
            display_name="Disposable execution dry run",
        )

    def prepare_started_attempt(self, started_at: str):
        run = self.create_run()
        self.run_service.registry.transition(run["run_id"], VALIDATING)
        self.run_service.registry.transition(run["run_id"], QUEUED)
        attempt = self.run_service.registry.create_attempt(run["run_id"])
        self.run_service.registry.update_attempt(
            attempt["attempt_id"], status=STARTING, started_at=started_at
        )
        self.run_service.registry.transition(run["run_id"], STARTING)
        return run, attempt

    def test_run_started_at_is_null_before_execution(self):
        run = self.create_run()
        self.assertIsNone(run["started_at"])

    @unittest.skipUnless(os.name == "nt", "Windows worker path regression")
    def test_windows_long_worker_tmp_uses_short_attempt_scratch(self):
        short_parent = self.workspace / "short-worker-tmp-parent"
        short_parent.mkdir(parents=True, exist_ok=True)
        long_worker_temp = self.workspace.joinpath(*(["nested"] * 80), "temp")
        with patch(
            "core.trainer.local_execution.tempfile.gettempdir",
            return_value=str(short_parent),
        ):
            worker_tmp, is_short_scratch = self.run_service._prepare_worker_tmp(
                "attempt-1234567890abcdef",
                long_worker_temp,
            )
            self.assertTrue(is_short_scratch)
            self.assertTrue(worker_tmp.is_dir())
            self.assertTrue(worker_tmp.name.startswith("ctt-worker-"))
            self.assertLess(len(str(worker_tmp)), 220)
            self.run_service._worker_tmp_paths["attempt-1234567890abcdef"] = worker_tmp
            self.run_service._cleanup_worker_tmp(
                "train-run-test",
                "attempt-1234567890abcdef",
            )
            self.assertFalse(worker_tmp.exists())

    def test_first_execution_persists_attempt_started_at(self):
        run = self.create_run()
        started_at = "2026-01-01T00:00:01+00:00"
        with patch("core.trainer.local_execution.utc_now", return_value=started_at):
            self.run_service.start(run["run_id"])
            final = self.wait_run(run["run_id"])

        attempt = final["attempts"][-1]
        self.assertEqual(final["started_at"], started_at)
        self.assertEqual(attempt["started_at"], started_at)
        self.assertLessEqual(final["started_at"], final["completed_at"])

    def test_run_started_at_is_idempotent_across_status_ingest_and_reconcile(self):
        first_started_at = "2026-01-01T00:00:02+00:00"
        later_started_at = "2026-01-02T00:00:02+00:00"
        run, attempt = self.prepare_started_attempt(first_started_at)
        self.run_service.registry.transition(run["run_id"], RUNNING)

        for _ in range(3):
            self.run_service.registry.transition(run["run_id"], RUNNING)
            self.run_service._ingest(run["run_id"], attempt["attempt_id"])
            self.run_service.registry.set_run_started_at_if_null(
                run["run_id"], later_started_at
            )
            self.assertEqual(
                self.run_service.registry.get_run(run["run_id"])["started_at"],
                first_started_at,
            )

        reconciled = self.run_service.reconcile(run["run_id"])
        self.assertEqual(reconciled["started_at"], first_started_at)

    def test_terminal_paths_preserve_first_run_started_at(self):
        started_at = "2026-01-01T00:00:03+00:00"
        for terminal in (FAILED, CANCELLED, COMPLETED):
            with self.subTest(terminal=terminal):
                run, _attempt = self.prepare_started_attempt(started_at)
                if terminal == COMPLETED:
                    self.run_service.registry.transition(run["run_id"], RUNNING)
                    self.run_service.registry.transition(run["run_id"], COLLECTING_ARTIFACTS)
                    self.run_service.registry.transition(run["run_id"], VERIFYING)
                elif terminal == CANCELLED:
                    self.run_service.registry.transition(run["run_id"], CANCELLING)
                result = self.run_service.registry.transition(run["run_id"], terminal)
                self.assertEqual(result["started_at"], started_at)
                if result["completed_at"]:
                    self.assertLessEqual(result["started_at"], result["completed_at"])

    def test_retry_keeps_first_run_started_at_and_stamps_new_attempt(self):
        first_started_at = "2026-01-01T00:00:04+00:00"
        retry_started_at = "2026-01-01T00:00:05+00:00"
        run, first_attempt = self.prepare_started_attempt(first_started_at)
        self.run_service.registry.transition(run["run_id"], FAILED)

        with patch("core.trainer.local_execution.utc_now", return_value=retry_started_at):
            self.run_service.retry(run["run_id"])
            final = self.wait_run(run["run_id"])

        self.assertEqual(final["started_at"], first_started_at)
        first = next(
            attempt
            for attempt in final["attempts"]
            if attempt["attempt_id"] == first_attempt["attempt_id"]
        )
        retry = next(
            attempt
            for attempt in final["attempts"]
            if attempt["attempt_id"] != first_attempt["attempt_id"]
        )
        self.assertEqual(first["started_at"], first_started_at)
        self.assertEqual(retry["started_at"], retry_started_at)

    def test_rejected_execution_leaves_run_started_at_null(self):
        run = self.create_run()
        with patch(
            "core.trainer.local_execution.local_environment_preflight",
            return_value={"state": "UNSUPPORTED"},
        ):
            rejected = self.run_service.start(run["run_id"])

        self.assertEqual(rejected["status"], FAILED)
        self.assertIsNone(rejected["started_at"])
        self.assertIsNone(rejected["current_attempt_id"])

    def wait_run(self, run_id: str, timeout: float = 10) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            run = self.run_service.registry.get_run(run_id)
            if run["status"] not in ACTIVE_RUN_STATES:
                return run
            time.sleep(0.03)
        self.fail("local dry run did not reach a terminal state")

    def test_registry_identities_transactions_and_state_guards(self):
        first = self.create_run()
        self.assertTrue(first["run_id"].startswith("train-run-"))
        with self.assertRaises(LocalExecutionError) as caught:
            self.run_service.registry.transition(first["run_id"], COMPLETED)
        self.assertEqual(caught.exception.code, "INVALID_RUN_TRANSITION")

        # Terminalize the record without launching so a second distinct run may
        # be created; one-active-run is enforced transactionally.
        self.run_service.registry.transition(first["run_id"], VALIDATING)
        self.run_service.registry.transition(first["run_id"], FAILED)
        second = self.create_run()
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.run_service.registry.transition(second["run_id"], VALIDATING)
        self.run_service.registry.transition(second["run_id"], QUEUED)
        a = self.run_service.registry.create_attempt(second["run_id"])
        self.assertNotEqual(second["run_id"], a["attempt_id"])
        self.assertNotEqual(self.snapshot_id, a["attempt_id"])

        reopened = RunRegistry(self.run_service.registry.database_path)
        self.assertEqual(reopened.get_run(second["run_id"])["current_attempt_id"], a["attempt_id"])
        with closing(sqlite3.connect(reopened.database_path)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_concurrent_registry_reads_and_writes_remain_consistent(self):
        run = self.create_run()
        self.run_service.registry.transition(run["run_id"], VALIDATING)
        failures: list[Exception] = []

        def reader():
            try:
                for _ in range(40):
                    self.run_service.registry.get_run(run["run_id"])
                    self.run_service.registry.list_runs()
            except Exception as exc:  # pragma: no cover - assertion captures it
                failures.append(exc)

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for thread in threads:
            thread.start()
        self.run_service.registry.transition(run["run_id"], QUEUED)
        attempt = self.run_service.registry.create_attempt(run["run_id"])
        for index in range(1, 25):
            self.run_service.registry.append_event(
                {
                    "attempt_id": attempt["attempt_id"],
                    "sequence_number": index,
                    "event_type": "DRY_RUN_PROGRESS",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "stage": "test",
                    "safe_message": "bounded",
                    "payload": {},
                }
            )
        for thread in threads:
            thread.join()
        self.assertEqual(failures, [])
        self.assertEqual(len(self.run_service.registry.events(run["run_id"])), 24)

    def test_bundle_is_deterministic_sealed_and_rejects_unsafe_entrypoint(self):
        run = self.create_run()
        values = dict(
            run=run,
            attempt_id="attempt-" + "a" * 36,
            parameters={"epochs": 100, "image_size": 640},
            checkpoint_reference={"registry_id": None, "status": "not_required"},
            environment_preflight={"state": "SUPPORTED"},
            resource_preflight={"state": "SUPPORTED"},
        )
        first = build_execution_bundle(**values)
        second = build_execution_bundle(**values)
        self.assertEqual(first["bundle_digest"], second["bundle_digest"])
        self.assertNotIn("command", json.dumps(first).lower())
        self.assertNotIn(str(self.workspace), json.dumps(first))
        validate_execution_bundle(first)
        changed = build_execution_bundle(**{**values, "parameters": {"epochs": 101}})
        self.assertNotEqual(first["bundle_digest"], changed["bundle_digest"])
        tampered = {**first, "worker_entrypoint_id": "user-module"}
        with self.assertRaises(LocalExecutionError):
            validate_execution_bundle(tampered)
        with self.assertRaises(LocalExecutionError):
            build_execution_bundle(**{**values, "parameters": {"command": "rm -rf"}})

    def test_executor_contract_supports_training_but_dry_run_preflight_does_not_start_it(self):
        capability = LocalDryRunExecutor().capabilities()
        self.assertTrue(capability.dry_run_supported)
        self.assertTrue(capability.training_supported)
        payload = build_trainer_capability_response().to_dict()
        self.assertEqual(payload["registered_executors"], ("local",))
        self.assertTrue(payload["dry_run_available"])
        self.assertTrue(payload["can_start_training"])
        self.assertEqual(
            [
                family["family_id"]
                for family in payload["model_families"]
                if family["local_training_supported"]
            ],
            ["yolo11-detection", "yolo11-segmentation"],
        )
        preflight = local_environment_preflight(
            run_root=self.snapshots.parent / "runs",
            snapshot_root=self.snapshots,
            active_inference={"active_model": "SAM 3", "active_requests": 1},
        )
        resources = resource_preflight({"active_model": "SAM 3"})
        self.assertIn(preflight["state"], {"SUPPORTED", "SUPPORTED_WITH_WARNINGS"})
        self.assertFalse(preflight["training_supported"])
        self.assertFalse(preflight["cuda"]["initialized"])
        self.assertTrue(resources["inference_unload_required_for_real_training"])
        self.assertFalse(resources["gpu_lease_acquired"])

    def test_successful_worker_protocol_and_artifact_verification(self):
        snapshot_before = {
            path.relative_to(self.snapshots / self.snapshot_id).as_posix(): path.read_bytes()
            for path in (self.snapshots / self.snapshot_id).rglob("*")
            if path.is_file()
        }
        run = self.create_run()
        with patch("core.trainer.local_execution.subprocess.Popen", wraps=__import__("subprocess").Popen) as launch:
            started = self.run_service.start(run["run_id"])
            self.assertIn(started["status"], {STARTING, "RUNNING"})
            final = self.wait_run(run["run_id"])
            self.assertEqual(final["status"], COMPLETED, final.get("safe_error_message"))
            self.assertFalse(launch.call_args.kwargs["shell"])
            self.assertIsInstance(launch.call_args.args[0], list)
        attempt = final["attempts"][-1]
        self.assertNotEqual(attempt["attempt_id"], run["run_id"])
        self.assertIsNotNone(attempt["artifact_manifest_digest"])
        events = self.run_service.events(run["run_id"])
        sequences = [event["sequence_number"] for event in events]
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertIn("WORKER_COMPLETED", {event["event_type"] for event in events})
        report_path = (
            self.snapshots.parent / "runs" / run["run_id"] / "attempts"
            / attempt["attempt_id"] / "artifacts" / "dry_run_report.json"
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["result"], "SUCCESS")
        self.assertFalse(report["model_training_performed"])
        self.assertFalse(report["model_loaded"])
        self.assertFalse(report["checkpoint_deserialized"])
        self.assertFalse(report["gpu_training_performed"])
        snapshot_after = {
            path.relative_to(self.snapshots / self.snapshot_id).as_posix(): path.read_bytes()
            for path in (self.snapshots / self.snapshot_id).rglob("*")
            if path.is_file()
        }
        self.assertEqual(snapshot_before, snapshot_after)

    def test_worker_atomic_json_uses_distinct_temps_for_concurrent_heartbeats(self):
        """Shutdown and heartbeat writers cannot move the same Windows temp file."""
        from core.trainer import local_dry_run_worker

        target = self.workspace / "heartbeat.json"
        start_barrier = threading.Barrier(2)
        source_names = []
        errors = []
        real_replace = local_dry_run_worker.os.replace

        def coordinated_replace(source, destination):
            source_names.append(Path(source).name)
            return real_replace(source, destination)

        def write(value):
            try:
                start_barrier.wait(timeout=5)
                local_dry_run_worker._atomic_json(target, value)
            except BaseException as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        with patch.object(local_dry_run_worker.os, "replace", side_effect=coordinated_replace):
            threads = [
                threading.Thread(target=write, args=({"sequence": index},))
                for index in (1, 2)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(source_names), 2)
        self.assertEqual(len(set(source_names)), 2)
        self.assertIn(json.loads(target.read_text(encoding="utf-8"))["sequence"], {1, 2})
        self.assertEqual(list(self.workspace.glob(".heartbeat.json.*.tmp")), [])

    def test_worker_atomic_json_retries_transient_windows_replace_sharing(self):
        from core.trainer import local_dry_run_worker

        target = self.workspace / "heartbeat.json"
        real_replace = local_dry_run_worker.os.replace
        calls = {"count": 0}

        def flaky_replace(source, destination):
            calls["count"] += 1
            if calls["count"] < 3:
                raise PermissionError(5, "sharing violation")
            return real_replace(source, destination)

        with patch.object(local_dry_run_worker.os, "replace", side_effect=flaky_replace):
            local_dry_run_worker._atomic_json(target, {"status": "ok"})

        self.assertEqual(calls["count"], 3)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["status"], "ok")
        self.assertEqual(list(self.workspace.glob(".heartbeat.json.*.tmp")), [])

    def test_worker_token_starting_with_dash_is_bound_and_parsed(self):
        """A leading-dash token survives launch construction and worker parsing."""
        run = self.create_run()
        fake_process = Mock()
        fake_process.pid = 424242
        fake_process.poll.return_value = None
        fake_process.wait.return_value = 0
        monitor_entered = threading.Event()
        monitor_release = threading.Event()

        def hold_monitor(*_args):
            monitor_entered.set()
            monitor_release.wait(timeout=5)

        with (
            patch(
                "core.trainer.local_execution.secrets.token_urlsafe",
                return_value="-example",
            ),
            patch(
                "core.trainer.local_execution.subprocess.Popen",
                return_value=fake_process,
            ) as launch,
            patch(
                "core.trainer.local_execution.process_start_identity",
                return_value="fake-start-identity",
            ),
            patch(
                "core.trainer.local_execution.platform.platform",
                return_value="Windows-test",
            ),
            patch.object(
                self.run_service,
                "_authenticated_worker_exit",
                return_value={"exit_code": 0},
            ),
            patch.object(self.run_service, "_monitor_loop", side_effect=hold_monitor),
        ):
            started = self.run_service.start(run["run_id"])
            self.assertTrue(monitor_entered.wait(timeout=2))
            attempt_id = started["current_attempt_id"]
            monitor = self.run_service._monitors[attempt_id]
            argv = launch.call_args.args[0]

            self.assertEqual(argv.count("--worker-token=-example"), 1)
            self.assertNotIn("--worker-token", argv)

            # Invoke the real worker entrypoint with the captured launch argv.
            # Its execution function is intentionally left real so this test
            # reaches the normal dry-run lifecycle after argparse succeeds.
            from core.trainer.local_dry_run_worker import main as worker_main

            try:
                # ``-m module`` is consumed by the Python launcher before the
                # module's argparse entrypoint sees sys.argv.
                worker_argv = [argv[0], *argv[3:]]
                with patch("sys.argv", worker_argv):
                    self.assertEqual(worker_main(), 0)

                attempt_dir = (
                    self.snapshots.parent / "runs" / run["run_id"] / "attempts" / attempt_id
                )
                events = [
                    json.loads(line)
                    for line in (attempt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertIn("WORKER_COMPLETED", {event["event_type"] for event in events})
                self.assertEqual(
                    json.loads((attempt_dir / "heartbeat.json").read_text(encoding="utf-8"))["worker_token"],
                    "-example",
                )
            finally:
                monitor_release.set()
                monitor.join(timeout=2)

        self.assertFalse(monitor.is_alive())
        self.assertTrue(launch.call_args.kwargs["stdout"].closed)
        self.assertTrue(launch.call_args.kwargs["stderr"].closed)
        fake_process.terminate.assert_called_once_with()
        fake_process.wait.assert_called_once_with(timeout=1)
        self.assertNotIn(attempt_id, self.run_service._monitors)
        self.assertNotIn(attempt_id, self.run_service._processes)
        self.assertEqual(
            self.run_service.registry.get_attempt(attempt_id)["worker_token"],
            "-example",
        )

        # The fake launcher never runs the supervisor's finalization path; make
        # the disposable fixture terminal so teardown does not cancel it.
        self.run_service.registry.update_attempt(attempt_id, status=FAILED)
        self.run_service.registry.transition(run["run_id"], FAILED)

    def test_authenticated_worker_exit_preempts_live_launcher_and_releases_lease(self):
        """A terminal child must not wait for a still-live Windows launcher."""
        run = self.run_service.create_run(
            snapshot_id=self.snapshot_id,
            model_family_id="yolo11-detection",
            training_adapter_id="ultralytics-yolo-detection",
            executor_id="local",
            execution_mode=REAL_EXECUTION_MODE,
            parameters={
                "base_model_family": "YOLO11",
                "model_size": "nano",
                "image_size": 320,
                "epochs": 1,
                "validation_percent": 20,
                "seed": 42,
                "pretrained": True,
                "batch_size": 1,
                "workers": 0,
                "device": "cpu",
                "amp": False,
                "patience": 0,
            },
            checkpoint_reference_id="ultralytics-yolo11-nano",
            display_name="Disposable live-launcher terminal evidence",
        )
        run_id = run["run_id"]
        self.run_service.registry.transition(run_id, VALIDATING)
        self.run_service.registry.transition(run_id, QUEUED)
        attempt = self.run_service.registry.create_attempt(run_id)
        attempt_id = attempt["attempt_id"]
        attempt_dir = self.run_service._attempt_dir(run_id, attempt_id)
        (attempt_dir / "logs").mkdir(parents=True)
        (attempt_dir / "diagnostics").mkdir()
        (attempt_dir / "artifacts").mkdir()

        token = "worker-token-for-live-launcher-test"
        bundle_digest = "sha256:" + "b" * 64
        launcher_pid = 23080
        worker_pid = 22568
        worker_failure = {
            "code": "CHECKPOINT_DESERIALIZATION_FAILED",
            "stage": "base_model_loading",
            "message": "The controlled checkpoint could not be deserialized.",
            "diagnostic_id": "diagnostic-live-launcher-terminal",
        }
        (attempt_dir / "worker_failure.json").write_text(
            json.dumps(worker_failure), encoding="utf-8"
        )
        (attempt_dir / "worker_exit.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "execution_bundle_digest": bundle_digest,
                    "worker_token": token,
                    "worker_pid": worker_pid,
                    "worker_parent_pid": launcher_pid,
                    "worker_start_identity": "worker-start-identity",
                    "worker_executable_identity": "worker-executable-identity",
                    "exit_category": worker_failure["code"],
                    "exit_code": 2,
                    "terminal_event_sequence": 1,
                    "diagnostic_id": worker_failure["diagnostic_id"],
                    "timestamp": "2026-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        self.run_service.registry.update_attempt(
            attempt_id,
            status=STARTING,
            process_id=launcher_pid,
            process_start_time="launcher-start-identity",
            launcher_pid=launcher_pid,
            launcher_start_identity="launcher-start-identity",
            launcher_executable_identity="launcher-executable-identity",
            worker_token=token,
            execution_bundle_digest=bundle_digest,
            worker_pid=worker_pid,
            worker_parent_pid=launcher_pid,
            worker_start_identity="worker-start-identity",
            worker_executable_identity="worker-executable-identity",
            worker_authenticated=1,
            started_at="2026-01-01T00:00:00+00:00",
        )
        self.run_service.registry.transition(run_id, STARTING)
        self.run_service.registry.transition(run_id, "RUNNING")
        self.run_service.registry.append_event(
            {
                "attempt_id": attempt_id,
                "sequence_number": 1,
                "event_type": "ERROR",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "stage": worker_failure["stage"],
                "safe_message": worker_failure["message"],
                "payload": {
                    "failure_code": worker_failure["code"],
                    "failure_stage": worker_failure["stage"],
                    "diagnostic_id": worker_failure["diagnostic_id"],
                },
            }
        )
        self.run_service.registry.acquire_training_lease(
            run_id=run_id, attempt_id=attempt_id, device="cpu"
        )

        class FakeLauncher:
            pid = launcher_pid

            def __init__(self):
                self.returncode = None
                self.terminated = False
                self.reaped = False

            def poll(self):
                return self.returncode if self.reaped else None

            def terminate(self):
                self.terminated = True
                self.returncode = 2

            def kill(self):
                self.returncode = 2

            def wait(self, timeout=None):
                self.reaped = True
                return self.returncode

        class TrackingHandle:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        process = FakeLauncher()
        stdout_handle = TrackingHandle()
        stderr_handle = TrackingHandle()
        self.run_service._processes[attempt_id] = process
        self.run_service._monitors[attempt_id] = Mock()

        self.run_service._monitor(
            run_id, attempt_id, process, stdout_handle, stderr_handle
        )

        final = self.run_service.registry.get_run(run_id)
        self.assertEqual(final["status"], FAILED)
        self.assertEqual(final["error_code"], worker_failure["code"])
        self.assertEqual(
            self.run_service.registry.get_attempt(attempt_id)["diagnostic_id"],
            worker_failure["diagnostic_id"],
        )
        self.assertTrue(process.terminated)
        self.assertTrue(process.reaped)
        self.assertTrue(stdout_handle.closed)
        self.assertTrue(stderr_handle.closed)
        self.assertNotIn(attempt_id, self.run_service._processes)
        self.assertNotIn(attempt_id, self.run_service._monitors)
        lease = self.run_service.registry.training_lease()
        self.assertIsNotNone(lease)
        self.assertNotEqual(lease["release_state"], "acquired")

    def test_exit_zero_with_malformed_report_is_failed(self):
        run = self.create_run()
        started = self.run_service.start(run["run_id"])
        final = self.wait_run(run["run_id"])
        self.assertEqual(final["status"], COMPLETED)
        attempt_id = final["current_attempt_id"]
        report = (
            self.snapshots.parent / "runs" / run["run_id"] / "attempts"
            / attempt_id / "artifacts" / "dry_run_report.json"
        )
        report.chmod(0o600)
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload["model_training_performed"] = True
        report.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(LocalExecutionError) as caught:
            self.run_service.verify_artifacts(run["run_id"], attempt_id)
        self.assertEqual(caught.exception.code, "DRY_RUN_REPORT_INVALID")

    def test_cooperative_cancellation_preserves_history_and_retry_new_attempt(self):
        run = self.create_run()
        self.run_service.start(run["run_id"])
        time.sleep(0.12)
        self.run_service.cancel(run["run_id"])
        cancelled = self.wait_run(run["run_id"])
        self.assertEqual(cancelled["status"], CANCELLED)
        first_attempt = cancelled["current_attempt_id"]
        logs = self.run_service.log_tail(run["run_id"], "stderr")
        self.assertIsInstance(logs, str)
        retried = self.run_service.retry(run["run_id"])
        self.assertNotEqual(retried["current_attempt_id"], first_attempt)
        completed = self.wait_run(run["run_id"])
        self.assertEqual(completed["status"], COMPLETED, completed.get("safe_error_message"))
        self.assertEqual(len(completed["attempts"]), 2)

    def test_duplicate_start_and_single_active_run_policy(self):
        run = self.create_run()
        first = self.run_service.start(run["run_id"])
        second = self.run_service.start(run["run_id"])
        self.assertEqual(first["current_attempt_id"], second["current_attempt_id"])
        with self.assertRaises(LocalExecutionError) as caught:
            self.create_run()
        self.assertEqual(caught.exception.code, "LOCAL_EXECUTION_BUSY")
        self.wait_run(run["run_id"])

    def test_restart_reconciles_completed_and_missing_worker_safely(self):
        run = self.create_run()
        self.run_service.start(run["run_id"])
        final = self.wait_run(run["run_id"])
        self.assertEqual(final["status"], COMPLETED, final.get("safe_error_message"))
        restarted = LocalRunService(self.snapshots.parent, self.snapshot_service.registry)
        self.assertEqual(restarted.registry.get_run(run["run_id"])["status"], COMPLETED)

        missing = self.create_run()
        self.run_service.registry.transition(missing["run_id"], VALIDATING)
        self.run_service.registry.transition(missing["run_id"], QUEUED)
        attempt = self.run_service.registry.create_attempt(missing["run_id"])
        self.run_service.registry.update_attempt(
            attempt["attempt_id"],
            status="RUNNING",
            process_id=999999,
            process_start_time="not-this-process",
            worker_token="spoof-resistant-token",
        )
        self.run_service.registry.transition(missing["run_id"], STARTING)
        self.run_service.registry.transition(missing["run_id"], "RUNNING")
        reconciled = self.run_service.reconcile(missing["run_id"])
        self.assertEqual(reconciled["status"], INTERRUPTED)

    def test_non_ready_and_corrupt_snapshot_are_rejected(self):
        record = self.snapshot_service.registry.get_internal(self.snapshot_id)
        assert record is not None
        original_registry = self.run_service.snapshot_registry

        class NonReadyRegistry:
            def get_internal(_self, snapshot_id):
                value = dict(record)
                value["state"] = "CORRUPT"
                return value

        self.run_service.snapshot_registry = NonReadyRegistry()
        with self.assertRaises(LocalExecutionError) as caught:
            self.create_run()
        self.assertEqual(caught.exception.code, "SNAPSHOT_NOT_READY")
        self.run_service.snapshot_registry = original_registry
        manifest = self.snapshots / self.snapshot_id / "manifest.json"
        manifest.chmod(0o600)
        original_bytes = manifest.read_bytes()
        manifest.write_bytes(original_bytes + b" ")
        with self.assertRaises(LocalExecutionError) as caught:
            self.create_run()
        self.assertEqual(caught.exception.code, "SNAPSHOT_INTEGRITY_FAILED")
        manifest.write_bytes(original_bytes)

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
            patch("core.trainer.local_execution.os.name", "nt"),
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
            worker_token="authentic-token",
        )
        self.run_service.registry.transition(run_id, STARTING)
        self.run_service.registry.transition(run_id, "RUNNING")
        attempt_dir = self.run_service._attempt_dir(run_id, attempt_id)
        attempt_dir.mkdir(parents=True)
        (attempt_dir / "events.jsonl").write_text(
            "not-json\n"
            + json.dumps(
                {
                    "schema_version": 1,
                    "sequence_number": 1,
                    "event_type": "FUTURE_EVENT",
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "stage": "future",
                    "safe_message": "Unknown event retained safely.",
                    "payload": {},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (attempt_dir / "heartbeat.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "worker_token": "spoofed-token",
                    "process_id": 23456,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "current_stage": "future",
                    "last_event_sequence": 1,
                }
            ),
            encoding="utf-8",
        )

        with patch(
            "core.trainer.local_execution.process_exists",
            return_value=True,
        ):
            reconciled = self.run_service.reconcile(run_id)

        self.assertEqual(reconciled["status"], "ORPHANED")
        self.assertEqual(reconciled["error_code"], "WORKER_IDENTITY_MISMATCH")
        events = self.run_service.registry.events(run_id)
        self.assertEqual([event["event_type"] for event in events], ["FUTURE_EVENT"])

    def test_linked_or_traversing_artifacts_and_unbounded_logs_are_rejected(self):
        run = self.create_run()
        self.run_service.start(run["run_id"])
        final = self.wait_run(run["run_id"])
        self.assertEqual(final["status"], COMPLETED)
        attempt_id = final["current_attempt_id"]
        attempt_dir = self.run_service._attempt_dir(run["run_id"], attempt_id)

        with patch.object(
            Path,
            "is_symlink",
            autospec=True,
            side_effect=lambda path: path.name == "dry_run_report.json",
        ):
            with self.assertRaises(LocalExecutionError) as caught:
                self.run_service.verify_artifacts(run["run_id"], attempt_id)
        self.assertEqual(caught.exception.code, "LINKED_ARTIFACT_REJECTED")

        artifact_manifest = attempt_dir / "artifacts" / "artifact_manifest.json"
        artifact_manifest.chmod(0o600)
        original_manifest = artifact_manifest.read_bytes()
        payload = json.loads(original_manifest)
        payload["artifacts"][0]["relative_path"] = "../escape.json"
        artifact_manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(LocalExecutionError) as caught:
            self.run_service.verify_artifacts(run["run_id"], attempt_id)
        self.assertEqual(caught.exception.code, "ARTIFACT_PATH_REJECTED")
        artifact_manifest.write_bytes(original_manifest)

        stdout = attempt_dir / "logs" / "stdout.log"
        stdout.write_bytes(b"x" * 4096)
        tail = self.run_service.log_tail(run["run_id"], "stdout", 1024)
        self.assertLessEqual(len(tail.encode("utf-8")), 1024)
        self.assertEqual(tail, "x" * 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)

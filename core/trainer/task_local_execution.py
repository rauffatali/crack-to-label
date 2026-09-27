"""Task-aware durable local Trainer supervision.

YOLO11 Detection continues through the proven LocalRunService implementation.
YOLO11 Segmentation reuses the same authenticated monitor, exclusive lease,
cancellation, reconciliation and resource-release machinery while substituting
only its task-specific preflight, dataset exporter, bundle and worker module.

This layer also owns the task-aware completion reconciliation contract.  A
verified COMPLETED parent run is terminal: delayed monitor callbacks and startup
reconciliation converge on the same successful current attempt instead of
turning bookkeeping races into false training failures.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import secrets
import subprocess
import threading
from typing import Any, Mapping

from .local_execution import (
    ACTIVE_RUN_STATES,
    CANCELLED,
    CANCELLING,
    COLLECTING_ARTIFACTS,
    COMPLETED,
    FAILED,
    INTERRUPTED,
    ORPHANED,
    QUEUED,
    REAL_EXECUTION_MODE,
    RUNNING,
    STARTING,
    VALIDATING,
    VERIFYING,
    LocalExecutionError,
    LocalRunService,
    _write_json_atomic,
    process_start_identity,
    utc_now,
)
from .segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    validate_segmentation_checkpoint_reference,
)
from .snapshot_materialization import contained_path
from .worker_identity import launcher_identity
from models.train.ultralytics.cpu_thread_budget import (
    apply_windows_cpu_affinity,
    cpu_budget_diagnostics,
    cpu_worker_environment,
)
from models.train.ultralytics.ultralytics_segmentation_training import (
    build_segmentation_execution_bundle,
    prepare_ultralytics_segmentation_dataset,
    segmentation_training_preflight,
    validate_segmentation_execution_bundle,
)


logger = logging.getLogger(__name__)


class TaskAwareLocalRunService(LocalRunService):
    """Dispatch real local execution by frozen model family."""

    def _finalization_diagnostic(
        self,
        run_id: str,
        attempt_id: str,
        *,
        source: str,
        requested_transition: str,
        outcome: str,
        current_state: str | None = None,
    ) -> None:
        """Persist a bounded append-only finalization decision for diagnosis."""
        try:
            attempt_dir = self._attempt_dir(run_id, attempt_id)
            path = contained_path(attempt_dir, "finalization_diagnostics.jsonl")
            record = {
                "timestamp": utc_now(),
                "run_id": run_id,
                "attempt_id": attempt_id,
                "current_run_state": current_state
                or str(self.registry.get_run(run_id).get("status") or "unknown"),
                "requested_transition": requested_transition,
                "finalization_source": source,
                "outcome": outcome,
            }
            payload = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            logger.info(
                "Trainer finalization run_id=%s attempt_id=%s state=%s requested=%s source=%s outcome=%s",
                run_id,
                attempt_id,
                record["current_run_state"],
                requested_transition,
                source,
                outcome,
            )
        except Exception:
            logger.debug("Trainer finalization diagnostic could not be persisted", exc_info=True)

    def _repair_completed_attempt(
        self,
        run_id: str,
        attempt_id: str,
        *,
        source: str,
    ) -> dict[str, Any]:
        """Repair only a contradictory *current* successful attempt.

        Genuine historical/non-zero-exit failures are never rewritten.  The
        repair is allowed only when the parent is already COMPLETED, this is its
        current attempt, the recorded exit is zero (or absent), and the existing
        completion artifacts still verify against the immutable snapshot.
        """
        run = self.registry.get_run(run_id)
        if run.get("status") != COMPLETED or str(run.get("current_attempt_id") or "") != attempt_id:
            return run
        attempt = self.registry.get_attempt(attempt_id)
        if attempt.get("status") == COMPLETED:
            self._finalization_diagnostic(
                run_id,
                attempt_id,
                source=source,
                requested_transition=COMPLETED,
                outcome="ignored_duplicate",
                current_state=COMPLETED,
            )
            return run
        exit_code = attempt.get("exit_code")
        if exit_code not in (None, 0):
            self._finalization_diagnostic(
                run_id,
                attempt_id,
                source=source,
                requested_transition=COMPLETED,
                outcome="preserved_genuine_failure",
                current_state=COMPLETED,
            )
            return run
        try:
            verification = self.verify_artifacts(run_id, attempt_id)
        except Exception:
            self._finalization_diagnostic(
                run_id,
                attempt_id,
                source=source,
                requested_transition=COMPLETED,
                outcome="repair_skipped_unverified",
                current_state=COMPLETED,
            )
            return run
        self.registry.update_attempt(
            attempt_id,
            status=COMPLETED,
            exit_code=0,
            completed_at=attempt.get("completed_at") or utc_now(),
            failure_code=None,
            safe_failure_message=None,
            failure_stage=None,
            diagnostic_id=None,
            artifact_manifest_digest=verification.get("artifact_manifest_digest"),
        )
        self._finalization_diagnostic(
            run_id,
            attempt_id,
            source=source,
            requested_transition=COMPLETED,
            outcome="reconciled_success",
            current_state=COMPLETED,
        )
        return self.registry.get_run(run_id)

    def _completion_transition(
        self,
        run_id: str,
        attempt_id: str,
        new_status: str,
        *,
        source: str,
        current_stage: str,
        message: str,
    ) -> tuple[dict[str, Any], bool]:
        """Advance one success stage, accepting another finalizer being ahead."""
        run = self.registry.get_run(run_id)
        current = str(run.get("status") or "")
        if current == COMPLETED:
            return self._repair_completed_attempt(run_id, attempt_id, source=source), True
        order = {RUNNING: 0, COLLECTING_ARTIFACTS: 1, VERIFYING: 2, COMPLETED: 3}
        if current in order and new_status in order and order[current] >= order[new_status]:
            return run, False
        try:
            result = self.registry.transition(
                run_id,
                new_status,
                current_stage=current_stage,
                message=message,
            )
            self._finalization_diagnostic(
                run_id,
                attempt_id,
                source=source,
                requested_transition=new_status,
                outcome="applied",
                current_state=current,
            )
            return result, result.get("status") == COMPLETED
        except LocalExecutionError as exc:
            if exc.code != "INVALID_RUN_TRANSITION":
                raise
            latest = self.registry.get_run(run_id)
            latest_state = str(latest.get("status") or "")
            if latest_state == COMPLETED:
                self._finalization_diagnostic(
                    run_id,
                    attempt_id,
                    source=source,
                    requested_transition=new_status,
                    outcome="reconciled_duplicate",
                    current_state=latest_state,
                )
                return self._repair_completed_attempt(run_id, attempt_id, source=source), True
            if latest_state in order and new_status in order and order[latest_state] >= order[new_status]:
                self._finalization_diagnostic(
                    run_id,
                    attempt_id,
                    source=source,
                    requested_transition=new_status,
                    outcome="ignored_already_advanced",
                    current_state=latest_state,
                )
                return latest, False
            raise

    def _finalize_exit(self, run_id: str, attempt_id: str, exit_code: int) -> dict[str, Any]:
        """Finalize a worker exit without allowing stale success callbacks to fail it."""
        with self._lock:
            run = self.registry.get_run(run_id)
            attempt_before = self.registry.get_attempt(attempt_id)
            if run.get("execution_mode") != REAL_EXECUTION_MODE:
                return super()._finalize_exit(run_id, attempt_id, exit_code)
            if run.get("status") == COMPLETED:
                # Parent completion is authoritative.  Repair only the exact
                # successful current attempt; preserve genuine failed history.
                return self._repair_completed_attempt(
                    run_id, attempt_id, source="worker_completion_callback"
                )
            if run.get("status") == CANCELLING or exit_code != 0:
                try:
                    return super()._finalize_exit(run_id, attempt_id, exit_code)
                except LocalExecutionError:
                    latest = self.registry.get_run(run_id)
                    if latest.get("status") == COMPLETED:
                        # A concurrent successful reconciler won. If this
                        # callback rewrote a previously successful current
                        # attempt, restore that prior success evidence.
                        if attempt_before.get("status") == COMPLETED or attempt_before.get("exit_code") in (None, 0):
                            try:
                                verification = self.verify_artifacts(run_id, attempt_id)
                                self.registry.update_attempt(
                                    attempt_id,
                                    status=COMPLETED,
                                    exit_code=0,
                                    completed_at=attempt_before.get("completed_at") or utc_now(),
                                    failure_code=None,
                                    safe_failure_message=None,
                                    failure_stage=None,
                                    diagnostic_id=None,
                                    artifact_manifest_digest=verification.get("artifact_manifest_digest"),
                                )
                            except Exception:
                                pass
                        return self.registry.get_run(run_id)
                    raise

            source = "worker_completion_callback"
            try:
                _run, completed_elsewhere = self._completion_transition(
                    run_id,
                    attempt_id,
                    COLLECTING_ARTIFACTS,
                    source=source,
                    current_stage="collecting_artifacts",
                    message="Collecting allowlisted checkpoints and metrics.",
                )
                if completed_elsewhere:
                    return self.registry.get_run(run_id)
                _run, completed_elsewhere = self._completion_transition(
                    run_id,
                    attempt_id,
                    VERIFYING,
                    source=source,
                    current_stage="verifying_artifacts",
                    message="Verifying training report, metrics, checkpoints, and snapshot immutability.",
                )
                if completed_elsewhere:
                    return self.registry.get_run(run_id)
                verification = self.verify_artifacts(run_id, attempt_id)
                self.registry.update_attempt(
                    attempt_id,
                    status=COMPLETED,
                    exit_code=0,
                    completed_at=utc_now(),
                    failure_code=None,
                    safe_failure_message=None,
                    failure_stage=None,
                    diagnostic_id=None,
                    artifact_manifest_digest=verification.get("artifact_manifest_digest"),
                )
                if not self._is_diagnostic_attempt(run_id, attempt_id):
                    self._release_real_resources(run_id, attempt_id, "completed")
                completed, _duplicate = self._completion_transition(
                    run_id,
                    attempt_id,
                    COMPLETED,
                    source=source,
                    current_stage="completed",
                    message=(
                        "Real worker import and model construction diagnostic completed. No training was performed."
                        if self._is_diagnostic_attempt(run_id, attempt_id)
                        else "Training completed with verified checkpoints and metrics. No model was registered or activated."
                    ),
                )
                return completed
            except LocalExecutionError as exc:
                latest = self.registry.get_run(run_id)
                if latest.get("status") == COMPLETED:
                    return self._repair_completed_attempt(run_id, attempt_id, source=source)
                self.registry.update_attempt(
                    attempt_id,
                    status=FAILED,
                    exit_code=exit_code,
                    completed_at=utc_now(),
                    failure_code=exc.code,
                    safe_failure_message=exc.safe_message,
                )
                failed = self.registry.transition(
                    run_id,
                    FAILED,
                    current_stage="artifact_verification_failed",
                    error_code=exc.code,
                    error_message=exc.safe_message,
                )
                if not self._is_diagnostic_attempt(run_id, attempt_id):
                    self._release_real_resources(run_id, attempt_id, "verification_failed")
                return failed

    def reconcile(self, run_id: str) -> dict[str, Any]:
        """Reconcile active runs and repair old completed/failed bookkeeping races."""
        with self._lock:
            run = self.registry.get_run(run_id)
            attempt_id = str(run.get("current_attempt_id") or "")
            if run.get("status") == COMPLETED:
                if attempt_id:
                    return self._repair_completed_attempt(
                        run_id, attempt_id, source="startup_reconciliation"
                    )
                return run
            try:
                result = super().reconcile(run_id)
            except LocalExecutionError:
                latest = self.registry.get_run(run_id)
                if latest.get("status") == COMPLETED and attempt_id:
                    return self._repair_completed_attempt(
                        run_id, attempt_id, source="startup_reconciliation_race"
                    )
                raise
            if result.get("status") == COMPLETED and attempt_id:
                result = self._repair_completed_attempt(
                    run_id, attempt_id, source="startup_reconciliation"
                )
            return result

    def reconcile_all(self) -> list[dict[str, Any]]:
        """Reconcile active runs plus contradictory completed current attempts."""
        results: list[dict[str, Any]] = []
        candidates = self.registry.list_runs(set(ACTIVE_RUN_STATES) | {COMPLETED})
        for run in candidates:
            if run.get("status") == COMPLETED:
                attempt_id = str(run.get("current_attempt_id") or "")
                if not attempt_id:
                    continue
                try:
                    attempt = self.registry.get_attempt(attempt_id)
                except LocalExecutionError:
                    continue
                if attempt.get("status") == COMPLETED:
                    continue
                if attempt.get("exit_code") not in (None, 0):
                    continue
            try:
                results.append(self.reconcile(str(run["run_id"])))
            except Exception:
                logger.exception("Trainer startup reconciliation failed for %s", run.get("run_id"))
        return results

    def _start_real_attempt(
        self,
        run: Mapping[str, Any],
        *,
        confirm_inference_unload: bool,
        client_safety: Mapping[str, Any],
        diagnostic_only: bool = False,
        fault_injection: str | None = None,
    ) -> dict[str, Any]:
        if str(run.get("model_family_id") or "") != SEGMENTATION_FAMILY_ID:
            return super()._start_real_attempt(
                run,
                confirm_inference_unload=confirm_inference_unload,
                client_safety=client_safety,
                diagnostic_only=diagnostic_only,
                fault_injection=fault_injection,
            )
        if diagnostic_only or fault_injection is not None:
            raise LocalExecutionError(
                "DIAGNOSTIC_MODE_REJECTED",
                "The segmentation worker diagnostic is not exposed until its separate diagnostic contract is finalized.",
            )
        return self._start_segmentation_attempt(
            run,
            confirm_inference_unload=confirm_inference_unload,
            client_safety=client_safety,
        )

    def _start_segmentation_attempt(
        self,
        run: Mapping[str, Any],
        *,
        confirm_inference_unload: bool,
        client_safety: Mapping[str, Any],
    ) -> dict[str, Any]:
        if any(
            bool(client_safety.get(key))
            for key in (
                "unsaved_annotation_work",
                "annotation_save_in_progress",
                "unresolved_preview",
            )
        ):
            raise LocalExecutionError(
                "UNSAVED_ANNOTATION_WORK",
                "Save or cancel current annotation edits and previews before training.",
            )

        record, snapshot_dir, _verification = self._snapshot(str(run["snapshot_id"]))
        run_manifest = json.loads(
            contained_path(
                self._run_dir(str(run["run_id"])),
                "run_manifest.json",
                must_exist=True,
            ).read_text(encoding="utf-8")
        )
        parameters = dict(run_manifest.get("validated_parameters") or {})
        checkpoint = validate_segmentation_checkpoint_reference(
            weights_root=self.weights_root,
            registry_id=str(run.get("checkpoint_reference_id") or ""),
            family_id=SEGMENTATION_FAMILY_ID,
            model_size=str(parameters.get("model_size") or ""),
            pretrained=True,
        ).to_dict()
        inference_state = {
            **dict(self.inference_state_provider() or {}),
            **{
                key: bool(client_safety.get(key))
                for key in (
                    "unsaved_annotation_work",
                    "annotation_save_in_progress",
                    "unresolved_preview",
                )
            },
        }
        preflight = segmentation_training_preflight(
            run_root=self.runs_root,
            snapshot_root=self.snapshots_root,
            weights_root=self.weights_root,
            parameters=parameters,
            checkpoint_registry_id=str(run.get("checkpoint_reference_id") or ""),
            active_inference=inference_state,
            snapshot_record=record,
        )
        if preflight["reason_codes"]:
            raise LocalExecutionError(
                str(preflight["reason_codes"][0]),
                "Real local segmentation training preflight did not pass. Review environment, checkpoint, and resource requirements.",
            )
        if preflight["inference_unload_required"] and not confirm_inference_unload:
            raise LocalExecutionError(
                "INFERENCE_UNLOAD_CONFIRMATION_REQUIRED",
                "Explicitly confirm unloading the active inference model before accelerated segmentation training.",
            )

        self.registry.transition(
            str(run["run_id"]),
            VALIDATING,
            current_stage="preparing_execution_data",
            message="Preparing a physically isolated Ultralytics segmentation dataset.",
        )
        attempt = self.registry.create_attempt(str(run["run_id"]))
        attempt_id = str(attempt["attempt_id"])
        attempt_dir = self._attempt_dir(str(run["run_id"]), attempt_id)
        artifacts = contained_path(attempt_dir, "artifacts")
        logs = contained_path(attempt_dir, "logs")
        workspace = contained_path(attempt_dir, "workspace")
        output = contained_path(attempt_dir, "training_output")
        artifacts.mkdir(parents=True, exist_ok=False)
        logs.mkdir(parents=True, exist_ok=False)
        workspace.mkdir(parents=True, exist_ok=False)
        output.mkdir(parents=True, exist_ok=False)

        try:
            dataset_report = prepare_ultralytics_segmentation_dataset(
                snapshot_dir=snapshot_dir,
                workspace_dir=workspace,
                expected_snapshot_digest=str(run["snapshot_content_digest"]),
            )
            _write_json_atomic(
                contained_path(attempt_dir, "derived_dataset_report.json"),
                dataset_report,
            )
            self.registry.transition(
                str(run["run_id"]),
                QUEUED,
                current_stage="acquiring_resources",
                message="Acquiring the exclusive local training lease for segmentation.",
            )
            self.registry.acquire_training_lease(
                run_id=str(run["run_id"]),
                attempt_id=attempt_id,
                device=str(parameters["device"]),
            )
            transition_state = dict(
                self.inference_transition(
                    str(parameters["device"]),
                    bool(confirm_inference_unload),
                )
            )
            if preflight["inference_unload_required"] and not transition_state.get(
                "inference_unloaded"
            ):
                raise LocalExecutionError(
                    "INFERENCE_UNLOAD_FAILED",
                    "The active inference runner could not be safely unloaded.",
                )
            resource_state = {
                "exclusive_lease_acquired": True,
                "device": parameters["device"],
                "inference_unloaded": bool(transition_state.get("inference_unloaded")),
                "previous_inference": transition_state.get("previous_inference"),
            }
            _write_json_atomic(
                contained_path(attempt_dir, "resource_transition.json"),
                resource_state,
            )
            bundle = build_segmentation_execution_bundle(
                run=run,
                attempt_id=attempt_id,
                parameters=parameters,
                checkpoint=checkpoint,
                environment=preflight,
                resources=resource_state,
                dataset_report=dataset_report,
            )
            validate_segmentation_execution_bundle(bundle)
            bundle_path = contained_path(attempt_dir, "execution_bundle.json")
            _write_json_atomic(bundle_path, bundle)
            try:
                bundle_path.chmod(0o444)
            except OSError:
                pass
            _write_json_atomic(
                contained_path(attempt_dir, "preflight.json"),
                {"environment": preflight, "resources": resource_state},
            )

            token = secrets.token_urlsafe(32)
            self.registry.update_attempt(
                attempt_id,
                status=STARTING,
                worker_token=token,
                execution_bundle_digest=bundle["bundle_digest"],
                started_at=utc_now(),
            )
            self.registry.transition(
                str(run["run_id"]),
                STARTING,
                current_stage="launching_training_worker",
                message="Launching the isolated Ultralytics segmentation worker.",
            )
            stdout_path = contained_path(logs, "stdout.log")
            stderr_path = contained_path(logs, "stderr.log")
            argv = [
                self.python_executable,
                "-m",
                "models.train.ultralytics.ultralytics_segmentation_training_worker",
                "--training-root",
                str(self.training_root),
                "--weights-root",
                str(self.weights_root),
                "--bundle",
                str(bundle_path),
                f"--worker-token={token}",
            ]

            worker_environment_root = contained_path(
                attempt_dir, "worker_environment"
            )
            worker_home = contained_path(worker_environment_root, "home")
            worker_temp = contained_path(worker_environment_root, "temp")
            worker_appdata = contained_path(worker_environment_root, "appdata")
            worker_local_appdata = contained_path(
                worker_environment_root, "localappdata"
            )
            matplotlib_config = contained_path(
                worker_environment_root, "matplotlib"
            )
            framework_config = contained_path(attempt_dir, "framework_config")
            for directory in (
                worker_home,
                worker_temp,
                worker_appdata,
                worker_local_appdata,
                matplotlib_config,
                framework_config,
            ):
                directory.mkdir(parents=True, exist_ok=True)

            environment = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
                "SystemRoot": os.environ.get(
                    "SystemRoot", os.environ.get("WINDIR", "")
                ),
                "WINDIR": os.environ.get(
                    "WINDIR", os.environ.get("SystemRoot", "")
                ),
                "HOME": str(worker_home),
                "USERPROFILE": str(worker_home),
                "TEMP": str(worker_temp),
                "TMP": str(worker_temp),
                "APPDATA": str(worker_appdata),
                "LOCALAPPDATA": str(worker_local_appdata),
                "MPLCONFIGDIR": str(matplotlib_config),
                "YOLO_OFFLINE": "true",
                "WANDB_DISABLED": "true",
                "WANDB_MODE": "disabled",
                "COMET_MODE": "DISABLED",
                "HUB_SDK_OFFLINE": "true",
                "YOLO_CONFIG_DIR": str(framework_config),
                "CUDA_VISIBLE_DEVICES": "",
            }
            # Native numerical libraries read these variables during import.
            # Resolve them in the backend and pass them in Popen's child env so
            # the CPU worker can never initialize an unrestricted thread pool.
            thread_environment = cpu_worker_environment(
                device=str(parameters["device"])
            )
            environment.update(thread_environment)
            cpu_diagnostics = cpu_budget_diagnostics(
                device=str(parameters["device"]),
                environment=thread_environment,
            )
            worker_tmp, tmp_is_short_scratch = self._prepare_worker_tmp(
                attempt_id, worker_temp
            )
            if tmp_is_short_scratch:
                self._worker_tmp_paths[attempt_id] = worker_tmp
                environment["TMP"] = str(worker_tmp)
            worker_environment_path = contained_path(
                attempt_dir, "worker_environment.json"
            )
            worker_environment_record = {
                "schema_version": 2,
                "attempt_id": attempt_id,
                "temp": str(worker_temp),
                "tmp": str(worker_tmp),
                "tmp_is_short_scratch": tmp_is_short_scratch,
                "cpu_budget": cpu_diagnostics,
                "thread_environment": thread_environment,
            }
            _write_json_atomic(worker_environment_path, worker_environment_record)
            if os.name == "nt":
                home_drive = worker_home.drive
                home_path = (
                    str(worker_home)[len(home_drive) :]
                    if home_drive
                    else str(worker_home)
                )
                environment["HOMEDRIVE"] = home_drive
                environment["HOMEPATH"] = home_path

            flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            stdout_handle = stdout_path.open("wb")
            stderr_handle = stderr_path.open("wb")
            process = subprocess.Popen(
                argv,
                cwd=Path(__file__).resolve().parents[2],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                shell=False,
                creationflags=flags,
            )
            affinity = apply_windows_cpu_affinity(
                process.pid,
                device=str(parameters["device"]),
            )
            if affinity is not None:
                worker_environment_record["cpu_budget"] = {
                    **cpu_diagnostics,
                    "process_affinity": affinity,
                }
                try:
                    _write_json_atomic(worker_environment_path, worker_environment_record)
                except Exception:
                    pass
        except Exception as exc:
            try:
                stdout_handle.close()  # type: ignore[possibly-undefined]
                stderr_handle.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            self.registry.release_training_lease(
                run_id=str(run["run_id"]),
                attempt_id=attempt_id,
                release_state="launch_failed",
            )
            try:
                state_path = contained_path(
                    attempt_dir, "resource_transition.json"
                )
                state = (
                    json.loads(state_path.read_text(encoding="utf-8"))
                    if state_path.is_file()
                    else {}
                )
                self.resource_release(state)
            except Exception:
                pass
            self._cleanup_worker_tmp(str(run["run_id"]), attempt_id)
            code = (
                exc.code
                if isinstance(exc, LocalExecutionError)
                else "PROCESS_LAUNCH_FAILED"
            )
            message = (
                exc.safe_message
                if isinstance(exc, LocalExecutionError)
                else "The isolated segmentation worker could not be launched."
            )
            self.registry.update_attempt(
                attempt_id,
                status=FAILED,
                completed_at=utc_now(),
                failure_code=code,
                safe_failure_message=message,
            )
            return self.registry.transition(
                str(run["run_id"]),
                FAILED,
                current_stage="launching_training_worker",
                error_code=code,
                error_message=message,
            )

        start_identity = process_start_identity(process.pid)
        launch_identity = launcher_identity(process.pid, self.python_executable)
        self.registry.update_attempt(
            attempt_id,
            status=STARTING,
            process_id=process.pid,
            process_start_time=start_identity,
            heartbeat_at=utc_now(),
            launcher_pid=process.pid,
            launcher_start_identity=launch_identity.get("start_identity"),
            launcher_executable_identity=launch_identity.get("executable_identity"),
        )
        self.registry.bind_training_lease_process(
            run_id=str(run["run_id"]),
            attempt_id=attempt_id,
            process_id=process.pid,
            process_start_time=start_identity,
        )
        self._processes[attempt_id] = process
        monitor = threading.Thread(
            target=self._monitor,
            args=(
                str(run["run_id"]),
                attempt_id,
                process,
                stdout_handle,
                stderr_handle,
            ),
            daemon=True,
            name=f"trainer-segmentation-monitor-{attempt_id[-8:]}",
        )
        self._monitors[attempt_id] = monitor
        monitor.start()
        return self.registry.get_run(str(run["run_id"]))

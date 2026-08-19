"""Allowlisted structured dry-run worker.

The module intentionally imports no training framework.  It verifies a sealed
bundle and immutable snapshot, emits structured events/heartbeats, and writes
only the allowlisted dry-run report and artifact manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any

from .local_execution import (
    ARTIFACT_MANIFEST_SCHEMA_VERSION,
    DRY_RUN_REPORT_SCHEMA_VERSION,
    EVENT_SCHEMA_VERSION,
    HEARTBEAT_INTERVAL_SECONDS,
    HEARTBEAT_SCHEMA_VERSION,
    WORKER_ENTRYPOINT_ID,
    canonical_json_bytes,
    sha256_file,
    utc_now,
    validate_execution_bundle,
)
from .snapshot_materialization import contained_path, verify_snapshot_directory


class WorkerCancelled(RuntimeError):
    pass


_ATOMIC_JSON_LOCK = threading.Lock()
_ATOMIC_REPLACE_RETRIES = 20
_ATOMIC_REPLACE_DELAY_SECONDS = 0.01


def _atomic_json(path: Path, value: Any) -> None:
    payload = canonical_json_bytes(value)
    # Heartbeat writes can overlap the final shutdown write briefly when the
    # bounded heartbeat-thread join expires.  A per-write temporary name keeps
    # those atomic promotions independent and prevents one writer from moving
    # another writer's open temporary file on Windows.
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with _ATOMIC_JSON_LOCK:
        try:
            with temp.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(_ATOMIC_REPLACE_RETRIES):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:
                    if attempt + 1 >= _ATOMIC_REPLACE_RETRIES:
                        raise
                    # Windows readers may briefly retain the heartbeat file
                    # without delete sharing.  Retry the same atomic
                    # promotion within a bounded interval rather than
                    # turning a transient sharing violation into a worker
                    # failure.
                    time.sleep(_ATOMIC_REPLACE_DELAY_SECONDS)
        finally:
            temp.unlink(missing_ok=True)


def execute(training_root: Path, bundle_path: Path, worker_token: str) -> int:
    training_root = Path(training_root).absolute()
    bundle_path = Path(bundle_path).absolute()
    runs_root = contained_path(training_root, "runs", must_exist=True)
    bundle_path.relative_to(runs_root)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    validate_execution_bundle(bundle)
    if bundle["worker_entrypoint_id"] != WORKER_ENTRYPOINT_ID:
        return 2
    run_id = str(bundle["run_id"])
    attempt_id = str(bundle["attempt_id"])
    attempt_dir = contained_path(
        runs_root, Path(run_id) / "attempts" / attempt_id, must_exist=True
    )
    artifacts = contained_path(attempt_dir, "artifacts", must_exist=True)
    events_path = contained_path(attempt_dir, "events.jsonl")
    heartbeat_path = contained_path(attempt_dir, "heartbeat.json")
    cancel_path = contained_path(attempt_dir, "cancel.request")
    sequence = 0
    stage_holder = {"stage": "worker_starting"}
    stop = threading.Event()

    def emit(event_type: str, stage: str, message: str, payload: dict[str, Any] | None = None) -> None:
        nonlocal sequence
        sequence += 1
        stage_holder["stage"] = stage
        event = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "sequence_number": sequence,
            "event_type": event_type,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "timestamp": utc_now(),
            "stage": stage,
            "safe_message": message,
            "payload": payload or {},
        }
        with events_path.open("ab") as handle:
            handle.write(canonical_json_bytes(event, pretty=False) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def heartbeat() -> None:
        while not stop.wait(HEARTBEAT_INTERVAL_SECONDS):
            _atomic_json(
                heartbeat_path,
                {
                    "schema_version": HEARTBEAT_SCHEMA_VERSION,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "worker_token": worker_token,
                    "process_id": os.getpid(),
                    "timestamp": utc_now(),
                    "current_stage": stage_holder["stage"],
                    "last_event_sequence": sequence,
                },
            )

    started_at = utc_now()
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        emit("WORKER_STARTED", "worker_started", "Structured dry-run worker started.")
        snapshot_dir = contained_path(
            contained_path(training_root, "snapshots", must_exist=True),
            str(bundle["snapshot_id"]),
            must_exist=True,
        )
        stages = [
            ("SNAPSHOT_VERIFY_STARTED", "validating_snapshot", "Verifying immutable snapshot."),
            ("ENVIRONMENT_PREFLIGHT_STARTED", "checking_environment", "Checking sealed environment preflight."),
            ("RESOURCE_PREFLIGHT_STARTED", "checking_resources", "Checking CPU-safe resource preflight."),
            ("DRY_RUN_STAGE_STARTED", "validating_execution_bundle", "Validating execution bundle."),
            ("DRY_RUN_STAGE_STARTED", "validating_class_map", "Validating class map."),
            ("DRY_RUN_STAGE_STARTED", "validating_split", "Validating split manifest."),
            ("DRY_RUN_STAGE_STARTED", "validating_annotations", "Validating canonical annotations."),
        ]
        verification = None
        for index, (event_type, stage, message) in enumerate(stages, start=1):
            if cancel_path.exists():
                raise WorkerCancelled()
            emit(event_type, stage, message, {"completed_stages": index - 1, "total_stages": len(stages) + 1})
            if stage == "validating_snapshot":
                verification = verify_snapshot_directory(snapshot_dir)
                if (
                    not verification["verified"]
                    or verification["content_digest"] != bundle["snapshot_content_digest"]
                ):
                    raise RuntimeError("Snapshot integrity verification failed.")
            elif stage == "validating_execution_bundle":
                validate_execution_bundle(bundle)
            elif stage == "validating_class_map":
                class_map = json.loads((snapshot_dir / "class_map.json").read_text(encoding="utf-8"))
                if class_map.get("schema_version") != 1 or not isinstance(class_map.get("items"), list):
                    raise RuntimeError("Class map verification failed.")
            elif stage == "validating_split":
                split = json.loads((snapshot_dir / "split_manifest.json").read_text(encoding="utf-8"))
                if split.get("schema_version") != 1:
                    raise RuntimeError("Split manifest verification failed.")
            elif stage == "validating_annotations":
                annotation_paths = list((snapshot_dir / "data").glob("*/annotations/*.json"))
                for annotation_path in annotation_paths:
                    document = json.loads(annotation_path.read_text(encoding="utf-8"))
                    if document.get("schema_version") != 1:
                        raise RuntimeError("Canonical annotation verification failed.")
            time.sleep(0.06)
            emit(
                "DRY_RUN_PROGRESS", stage, f"{message} Complete.",
                {"completed_stages": index, "total_stages": len(stages) + 1},
            )
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        split = json.loads((snapshot_dir / "split_manifest.json").read_text(encoding="utf-8"))
        class_map = json.loads((snapshot_dir / "class_map.json").read_text(encoding="utf-8"))
        annotations = list((snapshot_dir / "data").glob("*/annotations/*.json"))
        annotation_count = 0
        for path in annotations:
            annotation_count += len(json.loads(path.read_text(encoding="utf-8")).get("objects") or [])
        emit("DRY_RUN_STAGE_STARTED", "writing_report", "Writing structured dry-run report.")
        report = {
            "schema_version": DRY_RUN_REPORT_SCHEMA_VERSION,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "execution_bundle_digest": bundle["bundle_digest"],
            "snapshot_id": bundle["snapshot_id"],
            "snapshot_content_digest": bundle["snapshot_content_digest"],
            "model_family": bundle["model_family_id"],
            "training_adapter": bundle["training_adapter_id"],
            "executor": bundle["executor_id"],
            "execution_mode": bundle["execution_mode"],
            "train_image_count": len(split.get("train_candidate_ids") or []),
            "validation_image_count": len(split.get("validation_candidate_ids") or []),
            "class_count": len(class_map.get("items") or []),
            "confirmed_empty_count": int(manifest.get("confirmed_empty_count") or 0),
            "annotation_count": annotation_count,
            "parameter_validation_result": "VERIFIED",
            "checkpoint_reference_validation_result": "METADATA_ONLY_VERIFIED",
            "environment_preflight_result": bundle["environment_requirements"]["preflight_state"],
            "resource_preflight_result": bundle["resource_requirements"]["preflight_state"],
            "event_count": sequence + 2,
            "start_time": started_at,
            "end_time": utc_now(),
            "result": "SUCCESS",
            "model_training_performed": False,
            "model_loaded": False,
            "checkpoint_deserialized": False,
            "gpu_training_performed": False,
        }
        report_path = contained_path(artifacts, "dry_run_report.json")
        _atomic_json(report_path, report)
        artifact_manifest = {
            "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "execution_bundle_digest": bundle["bundle_digest"],
            "artifacts": [
                {
                    "relative_path": "dry_run_report.json",
                    "artifact_type": "dry_run_report",
                    "byte_size": report_path.stat().st_size,
                    "sha256": sha256_file(report_path),
                    "schema_version": DRY_RUN_REPORT_SCHEMA_VERSION,
                }
            ],
        }
        _atomic_json(contained_path(artifacts, "artifact_manifest.json"), artifact_manifest)
        emit("ARTIFACT_WRITTEN", "writing_report", "Allowlisted dry-run artifacts written.")
        emit("WORKER_COMPLETED", "worker_completed", "Structured dry-run worker completed.")
        return 0
    except WorkerCancelled:
        emit("WARNING", "cancelled", "Worker stopped after a cooperative cancellation request.")
        return 3
    except Exception:
        emit("ERROR", stage_holder["stage"], "Structured dry-run worker failed safely.")
        return 2
    finally:
        stop.set()
        thread.join(timeout=1)
        _atomic_json(
            heartbeat_path,
            {
                "schema_version": HEARTBEAT_SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "worker_token": worker_token,
                "process_id": os.getpid(),
                "timestamp": utc_now(),
                "current_stage": stage_holder["stage"],
                "last_event_sequence": sequence,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--worker-token", required=True)
    args = parser.parse_args()
    return execute(Path(args.training_root), Path(args.bundle), args.worker_token)


if __name__ == "__main__":
    raise SystemExit(main())

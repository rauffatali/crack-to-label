"""Allowlisted isolated Ultralytics YOLO11 detection training worker.

This is the only Trainer module that imports Ultralytics or torch.  It accepts
only application-authored identities and paths supplied by the supervisor.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import errno
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
from typing import Any, Iterator, Mapping, MutableMapping
import uuid

from core.trainer.checkpoints import APPLICATION_GENERATED, resolve_trusted_checkpoint_path
from core.trainer.local_execution import (
    EVENT_SCHEMA_VERSION,
    HEARTBEAT_INTERVAL_SECONDS,
    HEARTBEAT_SCHEMA_VERSION,
    canonical_json_bytes,
    sha256_file,
    utc_now,
)
from core.trainer.snapshot_materialization import contained_path, verify_snapshot_directory
from core.trainer.path_identity import (
    PathContainmentError,
    assert_canonical_containment,
)
from core.trainer.worker_identity import build_handshake, current_worker_identity
from core.models.train.ultralytics.model_loading import (
    ModelLoadFailure,
    checkpoint_metadata,
    load_validated_ultralytics_checkpoint,
    private_failure_record,
    public_failure,
)
from .ultralytics_training import (
    REAL_WORKER_ENTRYPOINT_ID,
    DIAGNOSTIC_FAULTS,
    OPTIONAL_TRAINING_ARTIFACTS,
    TRAINING_ARTIFACT_MANIFEST_SCHEMA_VERSION,
    TRAINING_REPORT_SCHEMA_VERSION,
    package_version,
    ultralytics_version_supported,
    validate_real_execution_bundle,
)


DIAGNOSTIC_REPORT_SCHEMA_VERSION = 1


class TrainingCancelled(RuntimeError):
    pass


_ATOMIC_JSON_LOCK = threading.Lock()
_ATOMIC_REPLACE_RETRIES = 20
_ATOMIC_REPLACE_DELAY_SECONDS = 0.01


def _atomic_json(path: Path, value: Any) -> None:
    payload = canonical_json_bytes(value)
    # Keep the staging basename deliberately short. The former name embedded
    # the full target filename + PID + a 32-char UUID, which could push an
    # otherwise valid artifact path beyond the legacy Windows MAX_PATH boundary
    # only at finalization time (for example artifact_manifest.json after the
    # last epoch). The target remains in the same directory so os.replace is
    # still same-filesystem atomic.
    temporary = path.with_name(f".ctt-{os.getpid():x}-{uuid.uuid4().hex[:12]}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _ATOMIC_JSON_LOCK:
        try:
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(_ATOMIC_REPLACE_RETRIES):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if attempt + 1 >= _ATOMIC_REPLACE_RETRIES:
                        raise
                    time.sleep(_ATOMIC_REPLACE_DELAY_SECONDS)
        finally:
            temporary.unlink(missing_ok=True)


def _path_identity(value: Any) -> dict[str, Any]:
    text = str(value or "")
    return {
        "basename": Path(text).name if text else None,
        "sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
        if text
        else None,
    }


def _environment_fingerprint() -> dict[str, Any]:
    safe_keys = (
        "CUDA_VISIBLE_DEVICES", "PYTHONIOENCODING", "PYTHONUNBUFFERED",
        "YOLO_OFFLINE", "WANDB_DISABLED", "WANDB_MODE", "COMET_MODE",
        "HUB_SDK_OFFLINE", "MLFLOW_TRACKING_URI", "YOLO_CONFIG_DIR",
    )
    return {
        "sys_executable": _path_identity(sys.executable),
        "python_version": sys.version.split()[0],
        "cwd": _path_identity(Path.cwd()),
        "argv": [Path(item).name if item and ("\\" in item or "/" in item) else str(item)[:160] for item in sys.argv],
        "sys_path": [_path_identity(item) for item in sys.path[:32]],
        "environment": {key: str(os.environ.get(key, ""))[:200] for key in safe_keys},
        "path_segments": [_path_identity(item) for item in os.environ.get("PATH", "").split(os.pathsep)[:64]],
        "pythonpath": [_path_identity(item) for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)[:32] if item],
    }


def _diagnostic_report(
    *,
    run_id: str,
    attempt_id: str,
    bundle: Mapping[str, Any],
    worker_identity: Mapping[str, Any],
    checkpoint: Path,
    checkpoint_info: Mapping[str, Any],
    loaded: Any,
    started_at: str,
    started_clock: float,
) -> dict[str, Any]:
    metadata = loaded.to_dict() if hasattr(loaded, "to_dict") else dict(loaded or {})
    return {
        "schema_version": DIAGNOSTIC_REPORT_SCHEMA_VERSION,
        "diagnostic_id": f"diagnostic-real-{uuid.uuid4().hex}",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "execution_bundle_digest": bundle["bundle_digest"],
        "snapshot_id": bundle.get("snapshot_id"),
        "snapshot_content_digest": bundle.get("snapshot_content_digest"),
        "started_at": started_at,
        "ended_at": utc_now(),
        "duration_seconds": round(time.monotonic() - started_clock, 3),
        "last_successful_operation": "MODEL_METADATA_VALIDATION",
        "stages": {
            "worker_startup": "passed",
            "execution_bundle_validation": "passed",
            "snapshot_reference_validation": "passed",
            "torch_import": "passed",
            "ultralytics_import": "passed",
            "offline_configuration": "passed",
            "checkpoint_validation": "passed",
            "model_construction": "passed",
            "model_metadata_validation": "passed",
        },
        "checkpoint": {
            "path_identity": _path_identity(checkpoint),
            **dict(checkpoint_info),
        },
        "model": metadata,
        # Keep the bounded model-load summary addressable without requiring
        # consumers to understand the nested metadata payload.
        "model_class": metadata.get("model_class"),
        "task": metadata.get("task"),
        "class_count": metadata.get("class_count"),
        "load_duration_seconds": metadata.get("load_duration_seconds"),
        "training_invoked": False,
        "prediction_invoked": False,
        "validation_invoked": False,
        "export_invoked": False,
        "cuda_initialized": bool(metadata.get("cuda_initialized", False)),
        "package_versions": {
            "python": sys.version.split()[0],
            "ultralytics": package_version("ultralytics"),
            "torch": package_version("torch"),
        },
        "process_identity": dict(worker_identity),
        "environment_fingerprint": _environment_fingerprint(),
    }


def _float(value: Any) -> float | None:
    try:
        if hasattr(value, "item"):
            value = value.item()
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _metrics(trainer: Any) -> dict[str, float]:
    raw: dict[str, Any] = {}
    metrics = getattr(trainer, "metrics", None)
    if isinstance(metrics, Mapping):
        raw.update(metrics)
    validator = getattr(trainer, "validator", None)
    results = getattr(validator, "metrics", None)
    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, Mapping):
        raw.update(results_dict)
    loss_names = list(getattr(trainer, "loss_names", ()) or ())
    loss_items = getattr(trainer, "loss_items", None)
    if loss_items is not None:
        for index, name in enumerate(loss_names):
            try:
                raw[f"train/{name}"] = loss_items[index]
            except Exception:
                continue
    aliases = {
        "precision": ("metrics/precision(B)", "metrics/precision", "precision"),
        "recall": ("metrics/recall(B)", "metrics/recall", "recall"),
        "map50": ("metrics/mAP50(B)", "metrics/mAP50", "map50"),
        "map50_95": ("metrics/mAP50-95(B)", "metrics/mAP50-95", "map"),
        "box_loss": ("train/box_loss", "box_loss"),
        "cls_loss": ("train/cls_loss", "cls_loss"),
        "dfl_loss": ("train/dfl_loss", "dfl_loss"),
    }
    normalized: dict[str, float] = {}
    for target, candidates in aliases.items():
        for candidate in candidates:
            value = _float(raw.get(candidate))
            if value is not None:
                normalized[target] = value
                break
    return normalized


def _safe_epoch_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        epoch = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return epoch + 1 if epoch >= 0 else None


def _safe_batch_total(loader: Any) -> int | None:
    if loader is None:
        return None
    try:
        total = len(loader)
    except Exception:
        return None
    if isinstance(total, bool) or total < 1:
        return None
    return int(total)


class _BatchProgressTracker:
    """Track one-based batch progress for Ultralytics train callbacks.

    Ultralytics 8.4.2 keeps the train-loop index as the local ``i`` variable
    and does not publish it as ``trainer.batch_i``.  The
    ``on_train_batch_end`` callback is invoked once after every yielded batch,
    so the callback count is the authoritative current index for this
    framework version.  The dataloader length remains the authoritative epoch
    total.
    """

    def __init__(self, throttle_seconds: float = 1.0) -> None:
        self.throttle_seconds = max(0.0, float(throttle_seconds))
        self._epoch: int | None = None
        self._batch = 0
        self._last_emitted_at: float | None = None

    def start_epoch(self, trainer: Any) -> None:
        self._epoch = _safe_epoch_number(getattr(trainer, "epoch", None))
        self._batch = 0
        self._last_emitted_at = None

    def observe(self, trainer: Any, *, now: float | None = None) -> dict[str, int] | None:
        epoch = _safe_epoch_number(getattr(trainer, "epoch", None))
        if epoch is None:
            return None
        if self._epoch != epoch:
            self._epoch = epoch
            self._batch = 0
            self._last_emitted_at = None

        self._batch += 1
        batch_total = _safe_batch_total(getattr(trainer, "train_loader", None))
        if batch_total is None or self._batch > batch_total:
            return None

        current_time = time.monotonic() if now is None else float(now)
        if (
            self._last_emitted_at is not None
            and current_time - self._last_emitted_at < self.throttle_seconds
            and self._batch < batch_total
        ):
            return None
        self._last_emitted_at = current_time
        return {
            "epoch": epoch,
            "batch": self._batch,
            "total_batches": batch_total,
        }


def _apply_offline_settings(
    settings: MutableMapping[str, Any],
    *,
    runtime_root: Path | None = None,
) -> None:
    """Disable online integrations and constrain framework-owned paths."""
    for key in (
        "sync",
        "clearml",
        "comet",
        "dvc",
        "hub",
        "mlflow",
        "neptune",
        "raytune",
        "tensorboard",
        "wandb",
        "platform",
    ):
        if key in settings:
            settings[key] = False

    for key in ("api_key", "openai_api_key"):
        if key in settings:
            settings[key] = ""

    if runtime_root is None:
        return

    runtime_root.mkdir(parents=True, exist_ok=True)

    runtime_paths = {
        "datasets_dir": contained_path(runtime_root, "datasets"),
        "weights_dir": contained_path(runtime_root, "weights"),
        "runs_dir": contained_path(runtime_root, "runs"),
    }

    for key, directory in runtime_paths.items():
        directory.mkdir(parents=True, exist_ok=True)
        settings[key] = str(directory)


def _provision_offline_fonts(
    user_config_dir: Path,
    *,
    source_font: Path | None = None,
) -> dict[str, str]:
    """Provision local fallback fonts so Ultralytics never downloads them."""
    user_config_dir.mkdir(parents=True, exist_ok=True)

    if source_font is None:
        from matplotlib import font_manager

        source_font = Path(
            font_manager.findfont(
                "DejaVu Sans",
                fallback_to_default=True,
            )
        )

    source_font = Path(source_font).resolve()

    if not source_font.is_file():
        raise RuntimeError(
            "A local fallback font could not be resolved."
        )

    provisioned: dict[str, str] = {}

    for filename in ("Arial.ttf", "Arial.Unicode.ttf"):
        destination = contained_path(user_config_dir, filename)
        shutil.copyfile(source_font, destination)
        provisioned[filename] = sha256_file(destination)

    return provisioned


@contextmanager
def _ultralytics_download_guard() -> Iterator[None]:
    """Reject Ultralytics download helpers during local training."""
    from ultralytics.utils import downloads as downloads_module

    patched: list[tuple[Any, str, Any]] = []

    def replace_attribute(
        module: Any,
        name: str,
        replacement: Any,
    ) -> None:
        if not hasattr(module, name):
            return

        original = getattr(module, name)
        patched.append((module, name, original))
        setattr(module, name, replacement)

    def blocked_download(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(
            "Offline training policy blocked a framework "
            "network-download attempt."
        )

    original_is_url = downloads_module.is_url

    def guarded_is_url(
        url: Any,
        check: bool = False,
    ) -> bool:
        value = str(url).strip().casefold()

        if check and value.startswith(("http://", "https://")):
            blocked_download()

        return bool(original_is_url(url, check=False))

    for name in (
        "safe_download",
        "download",
    ):
        replace_attribute(
            downloads_module,
            name,
            blocked_download,
        )

    replace_attribute(
        downloads_module,
        "is_url",
        guarded_is_url,
    )

    try:
        from ultralytics.data import utils as data_utils_module
    except Exception:
        data_utils_module = None

    if data_utils_module is not None:
        for name in (
            "safe_download",
            "download",
        ):
            replace_attribute(
                data_utils_module,
                name,
                blocked_download,
            )

        if hasattr(data_utils_module, "is_url"):
            replace_attribute(
                data_utils_module,
                "is_url",
                guarded_is_url,
            )

    try:
        yield
    finally:
        for module, name, original in reversed(patched):
            setattr(module, name, original)


def _is_cuda_oom(exc: BaseException) -> bool:
    """Classify framework CUDA OOM failures without importing torch in the parent."""
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).casefold()


def _is_mps_oom(exc: BaseException) -> bool:
    """Classify Apple MPS memory exhaustion without masking unrelated failures."""
    message = str(exc).casefold()
    return "mps backend out of memory" in message or ("mps" in message and "out of memory" in message)


def _is_path_too_long(exc: BaseException) -> bool:
    """Recognize Windows/POSIX path-length errors without swallowing other I/O failures."""
    if not isinstance(exc, OSError):
        return False
    message = str(exc).casefold()
    return (
        getattr(exc, "winerror", None) == 206
        or getattr(exc, "errno", None) == errno.ENAMETOOLONG
        or "filename or extension is too long" in message
        or "file name too long" in message
        or "path too long" in message
    )


def _write_private_diagnostic(attempt_dir: Path, record: Mapping[str, Any]) -> None:
    diagnostic_dir = contained_path(attempt_dir, "diagnostics")
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(contained_path(diagnostic_dir, f"{record['diagnostic_id']}.json"), dict(record))


def _write_public_failure(attempt_dir: Path, failure: Mapping[str, Any]) -> None:
    _atomic_json(contained_path(attempt_dir, "worker_failure.json"), dict(failure))


def _copy_artifact(source: Path, destination: Path) -> dict[str, Any]:
    if source.is_symlink() or not source.is_file() or source.stat().st_size <= 0:
        raise RuntimeError("Training artifact is not a regular non-empty file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return {
        "relative_path": destination.as_posix(),
        "byte_size": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }


def execute(
    training_root: Path,
    weights_root: Path,
    bundle_path: Path,
    worker_token: str,
) -> int:
    training_root = Path(training_root).absolute()
    weights_root = Path(weights_root).absolute()
    runs_root = contained_path(training_root, "runs", must_exist=True)
    bundle_path = Path(bundle_path).absolute()
    bundle_path.relative_to(runs_root)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    validate_real_execution_bundle(bundle)
    if bundle["worker_entrypoint_id"] != REAL_WORKER_ENTRYPOINT_ID:
        return 2
    diagnostic_only = bool(bundle.get("diagnostic_only", False))
    diagnostic_fault = os.environ.get("TRAINER_DIAGNOSTIC_FAULT", "")
    if diagnostic_fault and (not diagnostic_only or diagnostic_fault not in DIAGNOSTIC_FAULTS):
        return 2
    run_id, attempt_id = str(bundle["run_id"]), str(bundle["attempt_id"])
    attempt_dir = contained_path(runs_root, Path(run_id) / "attempts" / attempt_id, must_exist=True)
    workspace = contained_path(attempt_dir, "workspace", must_exist=True)
    dataset_root = contained_path(workspace, "ultralytics_dataset", must_exist=True)
    data_yaml = contained_path(dataset_root, "data.yaml", must_exist=True)
    output_root = contained_path(attempt_dir, "training_output", must_exist=True)
    artifact_root = contained_path(attempt_dir, "artifacts", must_exist=True)
    events_path = contained_path(attempt_dir, "events.jsonl")
    heartbeat_path = contained_path(attempt_dir, "heartbeat.json")
    handshake_path = contained_path(attempt_dir, "worker_handshake.json")
    cancel_path = contained_path(attempt_dir, "cancel.request")
    snapshot_dir = contained_path(
        contained_path(training_root, "snapshots", must_exist=True),
        bundle["snapshot_id"],
        must_exist=True,
    )
    sequence = 0
    stage = {"value": "worker_starting"}
    stop = threading.Event()
    batch_progress = _BatchProgressTracker()
    start_time = utc_now()
    started_clock = time.monotonic()
    epoch_history: list[dict[str, Any]] = []
    best_epoch: int | None = None
    best_map: float | None = None
    save_dir: Path | None = None
    output_identity: dict[str, Any] = {}
    worker_identity = current_worker_identity()
    handshake = build_handshake(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_bundle_digest=str(bundle["bundle_digest"]),
        worker_token=worker_token,
        started_at=start_time,
    )
    _atomic_json(handshake_path, handshake)

    def emit(
        event_type: str,
        current_stage: str,
        message: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal sequence
        sequence += 1
        stage["value"] = current_stage
        event = {
            "schema_version": EVENT_SCHEMA_VERSION,
            "sequence_number": sequence,
            "event_type": event_type,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "timestamp": utc_now(),
            "stage": current_stage,
            "safe_message": message,
            "payload": dict(payload or {}),
            "worker_token": worker_token,
            "worker_pid": worker_identity.get("pid"),
            "worker_start_identity": worker_identity.get("start_identity"),
            "worker_executable_identity": worker_identity.get("executable_identity"),
            "execution_bundle_digest": str(bundle["bundle_digest"]),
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
                    "parent_pid": worker_identity.get("parent_pid"),
                    "process_start_identity": worker_identity.get("start_identity"),
                    "executable_identity": worker_identity.get("executable_identity"),
                    "execution_bundle_digest": str(bundle["bundle_digest"]),
                    "timestamp": utc_now(),
                    "current_stage": stage["value"],
                    "last_event_sequence": sequence,
                },
            )

    def check_cancel(trainer: Any | None = None) -> None:
        if cancel_path.exists():
            if trainer is not None:
                setattr(trainer, "stop", True)
            raise TrainingCancelled()

    def validate_framework_output(value: Any) -> Path:
        """Validate Ultralytics' framework-selected output identity once."""
        nonlocal save_dir, output_identity
        textual = Path(str(value)).absolute()
        result = assert_canonical_containment(
            output_root,
            textual,
            candidate_must_exist=True,
        )
        output_identity = {
            **result.to_dict(),
            "configured_output_root": str(output_root),
            "framework_save_dir": str(textual),
        }
        save_dir = result.candidate
        return save_dir

    def mark_exit(
        code: int,
        *,
        exit_category: str | None = None,
        diagnostic_id: str | None = None,
    ) -> None:
        _atomic_json(
            contained_path(attempt_dir, "worker_exit.json"),
            {
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "execution_bundle_digest": str(bundle["bundle_digest"]),
                "worker_token": worker_token,
                "worker_pid": worker_identity.get("pid"),
                "worker_parent_pid": worker_identity.get("parent_pid"),
                "worker_start_identity": worker_identity.get("start_identity"),
                "worker_executable_identity": worker_identity.get("executable_identity"),
                "exit_category": exit_category or ("completed" if code == 0 else "failed"),
                "exit_code": int(code),
                "terminal_event_sequence": sequence,
                "diagnostic_id": diagnostic_id,
                "timestamp": utc_now(),
            },
        )

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        emit("WORKER_STARTED", "validating_bundle", "Real-training worker started.")
        verification_before = verify_snapshot_directory(snapshot_dir)
        if (
            not verification_before["verified"]
            or verification_before["content_digest"] != bundle["snapshot_content_digest"]
        ):
            raise RuntimeError("Immutable snapshot verification failed.")
        dataset_report = json.loads(
            contained_path(attempt_dir, "derived_dataset_report.json", must_exist=True).read_text(encoding="utf-8")
        )
        if dataset_report.get("dataset_digest") != bundle.get("derived_dataset_digest"):
            raise RuntimeError("Derived dataset digest is invalid.")
        if sha256_file(data_yaml) != dataset_report.get("data_yaml_sha256"):
            raise RuntimeError("Derived data configuration changed.")
        if len(list((dataset_root / "images").glob("*/*"))) != int(dataset_report["image_count"]):
            raise RuntimeError("Derived dataset image count changed.")
        if len(list((dataset_root / "labels").glob("*/*.txt"))) != int(dataset_report["image_count"]):
            raise RuntimeError("Derived dataset label count changed.")
        try:
            checkpoint = resolve_trusted_checkpoint_path(
                weights_root=weights_root,
                registry_id=str(bundle["base_checkpoint"]["registry_id"]),
                expected_sha256=str(bundle["base_checkpoint"]["sha256"]),
            )
        except Exception as exc:
            raise ModelLoadFailure(
                "CHECKPOINT_READ_FAILED",
                "CHECKPOINT_RESOLUTION",
                "The policy-approved local YOLO11 checkpoint could not be resolved.",
                exception=exc,
            ) from exc
        if not ultralytics_version_supported(package_version("ultralytics")):
            raise RuntimeError("The installed Ultralytics version is incompatible.")
        check_cancel()

        # All online integrations are disabled before importing the framework.
        os.environ.update(
            {
                "YOLO_OFFLINE": "true",
                "WANDB_DISABLED": "true",
                "WANDB_MODE": "disabled",
                "COMET_MODE": "DISABLED",
                "MLFLOW_TRACKING_URI": "",
                "HUB_SDK_OFFLINE": "true",
                "ULTRALYTICS_API_KEY": "",
            }
        )
        emit("BASE_MODEL_LOADING", "loading_base_model", "Loading the locally integrity-checked base model.")
        try:
            # The shared boundary performs the isolated equivalent of
            # ``YOLO(str(checkpoint), task="detect", verbose=False)``.
            if diagnostic_only and diagnostic_fault == "ultralytics_import_oserror":
                class _DiagnosticImportOSError(OSError):
                    def __init__(self) -> None:
                        super().__init__(87, "The parameter is incorrect. (diagnostic import fault)")
                        # ``OSError(87, ...)`` does not populate winerror on
                        # every host; keep the fault metadata deterministic.
                        self.winerror = 87
                        self.errno = 87

                injected = _DiagnosticImportOSError()
                raise ModelLoadFailure(
                    "ULTRALYTICS_IMPORT_FAILED",
                    "ULTRALYTICS_IMPORT",
                    "The training environment could not import Ultralytics.",
                    exception=injected,
                ) from injected
            model, load_metadata = load_validated_ultralytics_checkpoint(
                checkpoint,
                expected_sha256=str(bundle["base_checkpoint"]["sha256"]),
                config_dir=contained_path(attempt_dir, "framework_config"),
                task="detect",
            )
        except ModelLoadFailure:
            raise
        emit(
            "BASE_MODEL_LOADED",
            "loading_base_model",
            "Policy-approved local base model loaded.",
            load_metadata.to_dict(),
        )
        if diagnostic_only:
            diagnostic = _diagnostic_report(
                run_id=run_id,
                attempt_id=attempt_id,
                bundle=bundle,
                worker_identity=worker_identity,
                checkpoint=Path(checkpoint),
                checkpoint_info=checkpoint_metadata(Path(checkpoint)),
                loaded=load_metadata,
                started_at=start_time,
                started_clock=started_clock,
            )
            diagnostic_id = str(diagnostic["diagnostic_id"])
            _atomic_json(contained_path(artifact_root, "diagnostic_report.json"), diagnostic)
            _atomic_json(
                contained_path(artifact_root, "artifact_manifest.json"),
                {
                    "schema_version": TRAINING_ARTIFACT_MANIFEST_SCHEMA_VERSION,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "execution_bundle_digest": bundle["bundle_digest"],
                    "diagnostic_only": True,
                    "artifacts": [
                        {
                            "relative_path": "diagnostic_report.json",
                            "artifact_type": "worker_diagnostic",
                            "byte_size": contained_path(artifact_root, "diagnostic_report.json").stat().st_size,
                            "sha256": sha256_file(contained_path(artifact_root, "diagnostic_report.json")),
                        }
                    ],
                    "unexpected_artifacts": [],
                },
            )
            emit(
                "DIAGNOSTIC_COMPLETED",
                "diagnostic_completed",
                "Real worker import and model construction diagnostic completed without training.",
                {
                    "diagnostic_id": diagnostic_id,
                    "task": load_metadata.task,
                    "model_class": load_metadata.model_class,
                    "class_count": load_metadata.class_count,
                    "training_invoked": False,
                    "cuda_initialized": load_metadata.cuda_initialized,
                },
            )
            mark_exit(0, exit_category="diagnostic_completed", diagnostic_id=diagnostic_id)
            return 0
        params = dict(bundle["validated_parameters"])
        total_epochs = int(params["epochs"])

        def on_train_start(trainer: Any) -> None:
            validate_framework_output(trainer.save_dir)
            emit(
                "TRAINING_STARTED",
                "training",
                "Ultralytics detection training started.",
                {"epoch": 0, "total_epochs": total_epochs, "device": params["device"]},
            )

        def on_train_epoch_start(trainer: Any) -> None:
            check_cancel(trainer)
            batch_progress.start_epoch(trainer)
            emit(
                "EPOCH_STARTED",
                "training",
                f"Epoch {int(trainer.epoch) + 1} started.",
                {"epoch": int(trainer.epoch) + 1, "total_epochs": total_epochs},
            )

        def on_train_batch_end(trainer: Any) -> None:
            if cancel_path.exists():
                setattr(trainer, "stop", True)
                return
            progress = batch_progress.observe(trainer)
            if progress is None:
                return
            emit(
                "BATCH_PROGRESS",
                "training",
                "Training batch progress.",
                {
                    "epoch": progress["epoch"],
                    "total_epochs": total_epochs,
                    "batch": progress["batch"],
                    "total_batches": progress["total_batches"],
                },
            )

        def on_val_start(trainer: Any) -> None:
            emit("VALIDATION_STARTED", "validating", "Framework validation started.")

        def on_val_end(trainer: Any) -> None:
            emit(
                "VALIDATION_COMPLETED",
                "validating",
                "Framework validation completed.",
                _metrics(trainer),
            )

        def on_train_epoch_end(trainer: Any) -> None:
            nonlocal best_epoch, best_map
            values = _metrics(trainer)
            epoch = int(trainer.epoch) + 1
            entry = {"epoch": epoch, "total_epochs": total_epochs, **values}
            epoch_history.append(entry)
            map_value = values.get("map50_95")
            if map_value is not None and (best_map is None or map_value > best_map):
                best_map, best_epoch = map_value, epoch
            emit("EPOCH_COMPLETED", "training", f"Epoch {epoch} completed.", entry)

        def on_model_save(trainer: Any) -> None:
            emit(
                "CHECKPOINT_SAVED",
                "training",
                "Ultralytics saved an attempt-owned checkpoint.",
                {"epoch": int(getattr(trainer, "epoch", 0)) + 1, "checkpoint": "last"},
            )

        callbacks = {
            "on_train_start": on_train_start,
            "on_train_epoch_start": on_train_epoch_start,
            "on_train_batch_end": on_train_batch_end,
            "on_val_start": on_val_start,
            "on_val_end": on_val_end,
            "on_train_epoch_end": on_train_epoch_end,
            "on_model_save": on_model_save,
        }
        for event_name, callback in callbacks.items():
            model.add_callback(event_name, callback)
        from ultralytics.utils import SETTINGS, USER_CONFIG_DIR

        framework_runtime = contained_path(
            attempt_dir,
            "framework_runtime",
        )
        _apply_offline_settings(
            SETTINGS,
            runtime_root=framework_runtime,
        )
        _provision_offline_fonts(Path(USER_CONFIG_DIR))

        emit(
            "TRAINING_LAUNCHING",
            "training",
            "Launching framework-native training.",
        )

        with _ultralytics_download_guard():
            model.train(
                data=str(data_yaml),
                epochs=total_epochs,
                imgsz=int(params["image_size"]),
                batch=int(params["batch_size"]),
                workers=int(params["workers"]),
                device=(
                    "0"
                    if params["device"] == "cuda:0"
                    else "mps"
                    if params["device"] == "mps"
                    else "cpu"
                ),
                seed=int(params["seed"]),
                pretrained=True,
                amp=bool(params["amp"]),
                patience=int(params["patience"]),
                project=str(output_root),
                name="training",
                exist_ok=False,
                save=True,
                plots=True,
                cache=False,
                verbose=False,
            )
        if cancel_path.exists():
            raise TrainingCancelled()
        trainer = getattr(model, "trainer", None)
        if trainer is None:
            raise RuntimeError("Ultralytics trainer state is unavailable.")
        save_dir = validate_framework_output(trainer.save_dir)
        final_metrics = _metrics(trainer)
        for required in ("precision", "recall", "map50", "map50_95"):
            if required not in final_metrics:
                raise RuntimeError("Required framework validation metrics are unavailable.")
        completed_epochs = max(
            [int(item["epoch"]) for item in epoch_history],
            default=int(getattr(trainer, "epoch", -1)) + 1,
        )
        artifacts: list[dict[str, Any]] = []
        checkpoint_artifacts: dict[str, Any] = {}
        for kind in ("best", "last"):
            source = contained_path(save_dir, Path("weights") / f"{kind}.pt")
            if not source.is_file():
                if kind == "last":
                    raise RuntimeError("The required completed checkpoint is missing.")
                continue
            destination = contained_path(artifact_root, Path("checkpoints") / f"{kind}.pt")
            copied = _copy_artifact(source, destination)
            relative = destination.relative_to(artifact_root).as_posix()
            metadata = {
                **copied,
                "relative_path": relative,
                "artifact_type": f"{kind}_checkpoint",
                "checkpoint_state": "verified_completed",
                "framework": "ultralytics",
                "task": "object_detection",
                "family_id": bundle["model_family_id"],
                "model_size": params["model_size"],
                "class_count": int(dataset_report["class_count"]),
                "snapshot_id": bundle["snapshot_id"],
                "run_id": run_id,
                "attempt_id": attempt_id,
                "trust_category": APPLICATION_GENERATED,
                "verification_method": "application_generated_sha256",
                "registration_status": "not_registered",
                "activation_status": "not_activated",
            }
            artifacts.append(metadata)
            checkpoint_artifacts[kind] = metadata
        for name in sorted(
            item for item in OPTIONAL_TRAINING_ARTIFACTS
            if not item.startswith("checkpoints/")
        ):
            source = contained_path(save_dir, name)
            if source.is_file():
                destination = contained_path(artifact_root, name)
                copied = _copy_artifact(source, destination)
                artifacts.append(
                    {
                        **copied,
                        "relative_path": destination.relative_to(artifact_root).as_posix(),
                        "artifact_type": "framework_output",
                    }
                )
        metrics_path = contained_path(artifact_root, "final_metrics.json")
        _atomic_json(
            metrics_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "final": final_metrics,
                "epochs": epoch_history,
                "best_epoch": best_epoch,
                "completed_epochs": completed_epochs,
            },
        )
        artifacts.append(
            {
                "relative_path": "final_metrics.json",
                "artifact_type": "normalized_metrics",
                "byte_size": metrics_path.stat().st_size,
                "sha256": sha256_file(metrics_path),
            }
        )
        verification_after = verify_snapshot_directory(snapshot_dir)
        report = {
            "schema_version": TRAINING_REPORT_SCHEMA_VERSION,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "execution_bundle_digest": bundle["bundle_digest"],
            "snapshot_id": bundle["snapshot_id"],
            "snapshot_content_digest": bundle["snapshot_content_digest"],
            "snapshot_digest_before": verification_before["content_digest"],
            "snapshot_digest_after": verification_after.get("content_digest"),
            "snapshot_unchanged": (
                verification_after["verified"]
                and verification_after["content_digest"] == verification_before["content_digest"]
            ),
            "snapshot_specification_digest": bundle["snapshot_specification_digest"],
            "parameter_digest": bundle["parameter_digest"],
            "class_map_digest": bundle["class_map_digest"],
            "model_family": bundle["model_family_id"],
            "model_size": params["model_size"],
            "base_checkpoint": bundle["base_checkpoint"],
            "environment_identity": bundle["environment_identity"],
            "ultralytics_version": package_version("ultralytics"),
            "pytorch_version": package_version("torch"),
            "device": params["device"],
            "training_parameters": params,
            "train_count": dataset_report["train_count"],
            "validation_count": dataset_report["validation_count"],
            "completed_epochs": completed_epochs,
            "final_metrics": final_metrics,
            "best_epoch": best_epoch,
            "best_checkpoint": checkpoint_artifacts.get("best"),
            "last_checkpoint": checkpoint_artifacts.get("last"),
            "early_stopping": completed_epochs < total_epochs,
            "status": "SUCCESS",
            "started_at": start_time,
            "ended_at": utc_now(),
            "duration_seconds": round(time.monotonic() - started_clock, 3),
            "model_training_performed": True,
            "checkpoint_collected": bool(checkpoint_artifacts),
            "metrics_collected": True,
            "model_registered": False,
            "model_activated": False,
            "network_required": False,
        }
        if not report["snapshot_unchanged"]:
            raise RuntimeError("Immutable snapshot changed during training.")
        report_path = contained_path(artifact_root, "training_report.json")
        _atomic_json(report_path, report)
        artifacts.append(
            {
                "relative_path": "training_report.json",
                "artifact_type": "training_report",
                "byte_size": report_path.stat().st_size,
                "sha256": sha256_file(report_path),
            }
        )
        manifest_path = contained_path(artifact_root, "artifact_manifest.json")
        _atomic_json(
            manifest_path,
            {
                "schema_version": TRAINING_ARTIFACT_MANIFEST_SCHEMA_VERSION,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "execution_bundle_digest": bundle["bundle_digest"],
                "artifacts": sorted(artifacts, key=lambda item: item["relative_path"]),
                "unexpected_artifacts": [],
            },
        )
        emit("TRAINING_COMPLETED", "completed", "Real local training completed with verified artifacts.")
        mark_exit(0, exit_category="training_completed")
        return 0
    except TrainingCancelled:
        emit("TRAINING_CANCELLED", "cancelled", "Training stopped after a cancellation request.")
        mark_exit(3, exit_category="cancelled")
        return 3
    except ModelLoadFailure as exc:
        diagnostic_id = f"diagnostic-{uuid.uuid4().hex}"
        checkpoint_info: dict[str, Any] = {}
        try:
            if "checkpoint" in locals():
                checkpoint_info = checkpoint_metadata(Path(checkpoint))
        except Exception:
            checkpoint_info = {}
        private = private_failure_record(
            exc,
            diagnostic_id=diagnostic_id,
            checkpoint=checkpoint_info,
            process_identity=worker_identity,
            environment=os.environ,
            run_id=run_id,
            attempt_id=attempt_id,
            execution_bundle_digest=str(bundle["bundle_digest"]),
            working_directory=Path.cwd(),
            import_target="ultralytics.YOLO",
            last_successful_operation=str(stage.get("value") or "worker_starting"),
        )
        _write_private_diagnostic(attempt_dir, private)
        safe = public_failure(exc, diagnostic_id=diagnostic_id)
        _write_public_failure(attempt_dir, safe)
        emit(
            "ERROR",
            exc.stage,
            "The local YOLO11 checkpoint could not be loaded by the installed training environment.",
            {
                "failure_code": exc.code,
                "failure_stage": exc.stage,
                "exception_type": exc.exception_type,
                "diagnostic_id": diagnostic_id,
                "retryable": exc.retryable,
            },
        )
        mark_exit(2, exit_category=exc.code, diagnostic_id=diagnostic_id)
        return 2
    except Exception as exc:
        selected_device = str((bundle.get("validated_parameters") or {}).get("device") or "")
        is_cuda_oom = selected_device == "cuda:0" and _is_cuda_oom(exc)
        is_mps_oom = selected_device == "mps" and _is_mps_oom(exc)
        accelerator_oom = is_cuda_oom or is_mps_oom
        diagnostic_id = f"diagnostic-{uuid.uuid4().hex}"
        if is_cuda_oom:
            failure_code = "TRAINING_CUDA_OOM"
            failure_stage = "TRAINING"
            safe_message = "CUDA memory was exhausted. Reduce batch or image size, use YOLO11 Nano, or select CPU."
        elif is_mps_oom:
            failure_code = "TRAINING_MPS_OOM"
            failure_stage = "TRAINING"
            safe_message = "Apple GPU memory was exhausted. Reduce batch or image size, use YOLO11 Nano, or select CPU."
        elif _is_path_too_long(exc):
            failure_code = "TRAINING_STORAGE_PATH_TOO_LONG"
            failure_stage = "TRAINING_STORAGE"
            safe_message = (
                "The local training storage path is too long for a filesystem operation. "
                "Move the project or Trainer storage closer to the drive root and retry."
            )
        elif isinstance(exc, PathContainmentError):
            failure_code = "TRAINING_OUTPUT_CONTAINMENT_FAILED"
            failure_stage = "TRAINING_OUTPUT_CONTAINMENT"
            safe_message = "The framework-selected training output directory was outside the approved attempt workspace."
        else:
            failure_code = "TRAINING_WORKER_FAILED"
            failure_stage = "TRAINING"
            safe_message = "The real local training worker failed safely."
        categorized = ModelLoadFailure(
            failure_code,
            failure_stage,
            safe_message,
            exception=exc,
        )
        diagnostic_context = (
            dict(getattr(exc, "context", {}) or {})
            if isinstance(exc, PathContainmentError)
            else dict(output_identity)
        )
        try:
            _write_private_diagnostic(
                attempt_dir,
                private_failure_record(
                    categorized,
                    diagnostic_id=diagnostic_id,
                    checkpoint=checkpoint_metadata(Path(checkpoint)) if "checkpoint" in locals() else {},
                    process_identity=worker_identity,
                    environment=os.environ,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    execution_bundle_digest=str(bundle["bundle_digest"]),
                    working_directory=Path.cwd(),
                    import_target="ultralytics.YOLO",
                    last_successful_operation=str(stage.get("value") or "worker_starting"),
                    diagnostic_context=diagnostic_context,
                ),
            )
        except Exception as diagnostic_write_error:
            # Diagnostic retention must not disappear because the diagnostic
            # serializer itself encountered an unexpected value.
            try:
                _atomic_json(
                    contained_path(
                        attempt_dir,
                        Path("diagnostics") / f"{diagnostic_id}-write-failure.json",
                    ),
                    {
                        "schema_version": 1,
                        "diagnostic_id": diagnostic_id,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "execution_bundle_digest": str(bundle["bundle_digest"]),
                        "code": "DIAGNOSTIC_WRITE_FAILED",
                        "exception_type": type(exc).__name__,
                        "message": str(exc)[:1000],
                        "diagnostic_write_error": repr(diagnostic_write_error)[:2000],
                        "traceback": traceback.format_exc()[-24 * 1024 :],
                    },
                )
            except Exception:
                pass
        _write_public_failure(attempt_dir, public_failure(categorized, diagnostic_id=diagnostic_id))
        emit(
            failure_code if accelerator_oom else "ERROR",
            "cuda_oom" if is_cuda_oom else "mps_oom" if is_mps_oom else failure_stage,
            safe_message,
            {
                "failure_code": categorized.code,
                "failure_stage": categorized.stage,
                "exception_type": categorized.exception_type,
                "diagnostic_id": diagnostic_id,
            },
        )
        exit_code = 10 if is_cuda_oom else 11 if is_mps_oom else 2
        mark_exit(
            exit_code,
            exit_category=categorized.code,
            diagnostic_id=diagnostic_id,
        )
        return exit_code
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
                "parent_pid": worker_identity.get("parent_pid"),
                "process_start_identity": worker_identity.get("start_identity"),
                "executable_identity": worker_identity.get("executable_identity"),
                "execution_bundle_digest": str(bundle["bundle_digest"]),
                "timestamp": utc_now(),
                "current_stage": stage["value"],
                "last_event_sequence": sequence,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--weights-root", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--worker-token", required=True)
    args = parser.parse_args()
    return execute(
        Path(args.training_root),
        Path(args.weights_root),
        Path(args.bundle),
        args.worker_token,
    )


if __name__ == "__main__":
    raise SystemExit(main())

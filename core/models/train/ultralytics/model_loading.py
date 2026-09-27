"""Worker-only, offline Ultralytics checkpoint loading.

This module is deliberately framework-lazy: importing it never imports torch or
Ultralytics.  The training worker and the diagnostic load smoke share the same
boundary so that diagnostics cannot drift from production behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Mapping


MODEL_LOAD_SCHEMA_VERSION = 1
MODEL_LOAD_STAGES = frozenset(
    {
        "PYTORCH_IMPORT",
        "ULTRALYTICS_IMPORT",
        "OFFLINE_ENVIRONMENT_SETUP",
        "CHECKPOINT_RESOLUTION",
        "CHECKPOINT_FILE_OPEN",
        "CHECKPOINT_DESERIALIZATION",
        "MODEL_CONSTRUCTION",
        "MODEL_METADATA_VALIDATION",
        "UNEXPECTED_MODEL_LOAD_FAILURE",
        "TRAINING_OUTPUT_CONTAINMENT",
        "TRAINING",
        "ARTIFACT_COLLECTION",
    }
)

MODEL_LOAD_CODES = frozenset(
    {
        "PYTORCH_IMPORT_FAILED",
        "ULTRALYTICS_IMPORT_FAILED",
        "OFFLINE_CONFIGURATION_FAILED",
        "CHECKPOINT_NOT_FOUND",
        "CHECKPOINT_HASH_MISMATCH",
        "CHECKPOINT_READ_FAILED",
        "CHECKPOINT_DESERIALIZATION_FAILED",
        "CHECKPOINT_FORMAT_INCOMPATIBLE",
        "MODEL_CONSTRUCTION_FAILED",
        "MODEL_METADATA_INVALID",
        "UNEXPECTED_MODEL_LOAD_FAILURE",
        "TRAINING_OUTPUT_CONTAINMENT_FAILED",
        "TRAINING_WORKER_FAILED",
        "TRAINING_CUDA_OOM",
        "TRAINING_MPS_OOM",
    }
)

_ABSOLUTE_PATH = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"']+|/[^\s\"']+)", re.IGNORECASE
)
_TRACEBACK_LIMIT = 24 * 1024
_REQUIRED_FINAL_METRICS = ("precision", "recall", "map50", "map50_95")


class ModelLoadFailure(RuntimeError):
    """A categorized, safe-to-surface model-load failure."""

    def __init__(
        self,
        code: str,
        stage: str,
        message: str,
        *,
        exception: BaseException | None = None,
        retryable: bool = False,
    ) -> None:
        self.code = code if code in MODEL_LOAD_CODES else "UNEXPECTED_MODEL_LOAD_FAILURE"
        self.stage = stage if stage in MODEL_LOAD_STAGES else "UNEXPECTED_MODEL_LOAD_FAILURE"
        self.exception_type = type(exception).__name__ if exception else "ModelLoadFailure"
        self.exception_module = type(exception).__module__ if exception else __name__
        self.retryable = bool(retryable)
        self.safe_message = redact_message(message)
        self.original_exception = exception
        super().__init__(self.safe_message)


@dataclass(frozen=True)
class LoadedModelMetadata:
    framework: str
    ultralytics_version: str | None
    pytorch_version: str | None
    model_class: str
    task: str | None
    class_count: int | None
    load_duration_seconds: float
    cuda_initialized: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "ultralytics_version": self.ultralytics_version,
            "pytorch_version": self.pytorch_version,
            "model_class": self.model_class,
            "task": self.task,
            "class_count": self.class_count,
            "load_duration_seconds": self.load_duration_seconds,
            "cuda_initialized": self.cuda_initialized,
        }


def redact_message(value: Any) -> str:
    """Redact absolute paths from a public diagnostic message."""
    text = str(value or "").replace("\r", " ").replace("\n", " ")
    text = _ABSOLUTE_PATH.sub("<redacted-path>", text)
    return " ".join(text.split())[:1000]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def checkpoint_metadata(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    candidate = Path(path).absolute()
    if candidate.is_symlink() or not candidate.is_file():
        raise ModelLoadFailure(
            "CHECKPOINT_NOT_FOUND",
            "CHECKPOINT_FILE_OPEN",
            "The validated local YOLO11 checkpoint is not available.",
        )
    try:
        size = candidate.stat().st_size
        if size <= 0:
            raise OSError("empty checkpoint")
        actual = _sha256(candidate)
    except (OSError, ValueError) as exc:
        raise ModelLoadFailure(
            "CHECKPOINT_READ_FAILED",
            "CHECKPOINT_FILE_OPEN",
            "The validated local YOLO11 checkpoint could not be read.",
            exception=exc,
        ) from exc
    if expected_sha256:
        expected = str(expected_sha256).removeprefix("sha256:")
        if expected != actual.removeprefix("sha256:"):
            raise ModelLoadFailure(
                "CHECKPOINT_HASH_MISMATCH",
                "CHECKPOINT_FILE_OPEN",
                "The local YOLO11 checkpoint checksum no longer matches its trusted reference.",
            )
    return {"file_size_bytes": size, "sha256": actual}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _finite_float(value: Any) -> float | None:
    try:
        if hasattr(value, "item"):
            value = value.item()
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if result > 0 else None


def _regular_nonempty_file(value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            return None
    except OSError:
        return None
    return path


def _detection_final_metrics(trainer: Any) -> dict[str, float]:
    raw: dict[str, Any] = {}
    metrics = getattr(trainer, "metrics", None)
    if isinstance(metrics, Mapping):
        raw.update(metrics)
    validator = getattr(trainer, "validator", None)
    results = getattr(validator, "metrics", None)
    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, Mapping):
        raw.update(results_dict)
    aliases = {
        "precision": ("metrics/precision(B)", "metrics/precision", "precision"),
        "recall": ("metrics/recall(B)", "metrics/recall", "recall"),
        "map50": ("metrics/mAP50(B)", "metrics/mAP50", "map50"),
        "map50_95": ("metrics/mAP50-95(B)", "metrics/mAP50-95", "map"),
    }
    normalized: dict[str, float] = {}
    for target, candidates in aliases.items():
        for candidate in candidates:
            value = _finite_float(raw.get(candidate))
            if value is not None:
                normalized[target] = value
                break
    return normalized


def recoverable_detection_framework_finalization_failure(
    model: Any,
    exc: BaseException,
) -> dict[str, Any] | None:
    """Recognize only a completed detection run's late checkpoint-reload failure.

    Ultralytics may reload ``best.pt``/``last.pt`` after every requested epoch,
    checkpoint save and validation has already completed.  A FileNotFoundError in
    that framework-only reload must not convert a verified completed training into
    ``TRAINING_WORKER_FAILED``.  Recovery stays fail-closed unless the complete
    epoch count, mandatory ``last.pt`` and all final detection metrics are present.
    """

    if not isinstance(exc, FileNotFoundError):
        return None
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        return None
    args = getattr(trainer, "args", None)
    expected_epochs = _positive_int(getattr(args, "epochs", None))
    if expected_epochs is None:
        expected_epochs = _positive_int(getattr(trainer, "epochs", None))
    try:
        raw_epoch = int(getattr(trainer, "epoch", -1))
        completed_epochs = raw_epoch + 1 if raw_epoch >= 0 else None
    except (TypeError, ValueError, OverflowError):
        completed_epochs = None
    if expected_epochs is None or completed_epochs is None or completed_epochs < expected_epochs:
        return None

    last_checkpoint = _regular_nonempty_file(getattr(trainer, "last", None))
    if last_checkpoint is None:
        return None
    best_checkpoint = _regular_nonempty_file(getattr(trainer, "best", None))
    metrics = _detection_final_metrics(trainer)
    if any(key not in metrics for key in _REQUIRED_FINAL_METRICS):
        return None

    return {
        "recovered": True,
        "reason": "post_training_checkpoint_reload_file_not_found",
        "task": "detect",
        "exception_type": type(exc).__name__,
        "completed_epochs": completed_epochs,
        "expected_epochs": expected_epochs,
        "last_checkpoint_bytes": last_checkpoint.stat().st_size,
        "best_checkpoint_present": best_checkpoint is not None,
    }


def install_detection_framework_finalization_recovery(model: Any) -> Any:
    """Wrap one detection model's train call with the narrow recovery policy."""

    original_train = model.train

    def resilient_train(*args: Any, **kwargs: Any):
        try:
            return original_train(*args, **kwargs)
        except FileNotFoundError as exc:
            recovery = recoverable_detection_framework_finalization_failure(model, exc)
            if recovery is None:
                raise
            setattr(model, "_ctl_framework_finalization_recovery", recovery)
            # The worker does not trust this return value.  It independently
            # re-reads trainer metrics, validates the immutable snapshot and
            # copies/hashes completed checkpoints into application-owned output.
            return getattr(getattr(model, "trainer", None), "metrics", None)

    model.train = resilient_train
    return model


def classify_model_load_exception(exc: BaseException, *, stage: str) -> ModelLoadFailure:
    """Map observed import/deserialization/construction errors to stable codes."""
    name = type(exc).__name__.casefold()
    module = type(exc).__module__.casefold()
    text = str(exc).casefold()
    if stage == "PYTORCH_IMPORT":
        return ModelLoadFailure("PYTORCH_IMPORT_FAILED", stage, "The training environment could not import PyTorch.", exception=exc)
    if stage == "ULTRALYTICS_IMPORT":
        return ModelLoadFailure("ULTRALYTICS_IMPORT_FAILED", stage, "The training environment could not import Ultralytics.", exception=exc)
    if stage == "OFFLINE_ENVIRONMENT_SETUP":
        return ModelLoadFailure("OFFLINE_CONFIGURATION_FAILED", stage, "The training environment could not apply its offline settings.", exception=exc)
    if any(
        marker in text
        for marker in (
            "pickle",
            "unpickl",
            "unpicklingerror",
            "invalid load key",
            "weights_only",
            "pytorchstreamreader",
            "zip archive",
        )
    ):
        return ModelLoadFailure("CHECKPOINT_DESERIALIZATION_FAILED", "CHECKPOINT_DESERIALIZATION", "The local YOLO11 checkpoint could not be deserialized by the installed training environment.", exception=exc)
    if any(marker in text for marker in ("yaml", "state_dict", "keyerror", "missing key", "unexpected key")) or "module" in name or "module" in module:
        return ModelLoadFailure("CHECKPOINT_FORMAT_INCOMPATIBLE", "CHECKPOINT_DESERIALIZATION", "The local YOLO11 checkpoint format is not compatible with the installed training environment.", exception=exc)
    if stage in {"CHECKPOINT_FILE_OPEN", "CHECKPOINT_RESOLUTION"}:
        return ModelLoadFailure("CHECKPOINT_READ_FAILED", stage, "The local YOLO11 checkpoint could not be opened by the training environment.", exception=exc)
    if stage == "MODEL_METADATA_VALIDATION":
        return ModelLoadFailure("MODEL_METADATA_INVALID", stage, "The loaded YOLO11 checkpoint has invalid model metadata.", exception=exc)
    if stage == "MODEL_CONSTRUCTION" and isinstance(exc, (TypeError, ValueError, AttributeError)):
        return ModelLoadFailure("MODEL_CONSTRUCTION_FAILED", stage, "The local YOLO11 checkpoint could not be constructed as a detection model.", exception=exc)
    return ModelLoadFailure("UNEXPECTED_MODEL_LOAD_FAILURE", "UNEXPECTED_MODEL_LOAD_FAILURE", "The local YOLO11 checkpoint could not be loaded by the installed training environment.", exception=exc)


def private_failure_record(
    failure: ModelLoadFailure,
    *,
    diagnostic_id: str,
    checkpoint: Mapping[str, Any] | None,
    process_identity: Mapping[str, Any] | None,
    environment: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    attempt_id: str | None = None,
    execution_bundle_digest: str | None = None,
    working_directory: str | Path | None = None,
    import_target: str | None = None,
    last_successful_operation: str | None = None,
    diagnostic_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    exc = failure.original_exception
    cause = exc.__cause__ if exc is not None else None
    context = exc.__context__ if exc is not None else None
    versions = {
        "python": sys.version.split()[0],
        "ultralytics": _package_version("ultralytics"),
        "torch": _package_version("torch"),
    }
    return {
        "schema_version": MODEL_LOAD_SCHEMA_VERSION,
        "diagnostic_id": diagnostic_id,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "execution_bundle_digest": execution_bundle_digest,
        "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "stage": failure.stage,
        "code": failure.code,
        "exception_type": failure.exception_type,
        "exception_module": failure.exception_module,
        "winerror": getattr(exc, "winerror", None) if exc else None,
        "errno": getattr(exc, "errno", None) if exc else None,
        "message": str(exc or failure),
        "cause": repr(cause)[:4000] if cause else None,
        "context": repr(context)[:4000] if context else None,
        "traceback": "".join(traceback.format_exception(exc))[-_TRACEBACK_LIMIT:] if exc else str(failure),
        "package_versions": versions,
        "process_identity": dict(process_identity or {}),
        "working_directory": str(working_directory) if working_directory else None,
        "import_target": import_target,
        "last_successful_operation": last_successful_operation,
        "diagnostic_context": dict(diagnostic_context or {}),
        "checkpoint": dict(checkpoint or {}),
        "offline_environment": {
            key: str((environment or {}).get(key, ""))[:200]
            for key in (
                "YOLO_OFFLINE", "WANDB_DISABLED", "WANDB_MODE", "COMET_MODE",
                "HUB_SDK_OFFLINE", "MLFLOW_TRACKING_URI", "YOLO_CONFIG_DIR",
            )
        },
        "retryable": failure.retryable,
    }


def public_failure(failure: ModelLoadFailure, *, diagnostic_id: str) -> dict[str, Any]:
    return {
        "code": failure.code,
        "stage": failure.stage,
        "exception_type": failure.exception_type,
        "message": failure.safe_message,
        "diagnostic_id": diagnostic_id,
        "retryable": failure.retryable,
    }


def load_validated_ultralytics_checkpoint(
    checkpoint: Path,
    *,
    expected_sha256: str | None = None,
    config_dir: Path | None = None,
    task: str = "detect",
) -> tuple[Any, LoadedModelMetadata]:
    """Load a verified local checkpoint without training or network access."""
    import time

    metadata = checkpoint_metadata(Path(checkpoint), expected_sha256)
    if config_dir is not None:
        try:
            Path(config_dir).absolute().mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(Path(config_dir).absolute())
        except OSError as exc:
            raise ModelLoadFailure(
                "OFFLINE_CONFIGURATION_FAILED",
                "OFFLINE_ENVIRONMENT_SETUP",
                "The training environment could not create its private framework configuration directory.",
                exception=exc,
            ) from exc
    try:
        os.environ.update(
            {
                "YOLO_OFFLINE": "true",
                "WANDB_DISABLED": "true",
                "WANDB_MODE": "disabled",
                "COMET_MODE": "DISABLED",
                "HUB_SDK_OFFLINE": "true",
                "MLFLOW_TRACKING_URI": "",
                "ULTRALYTICS_API_KEY": "",
            }
        )
    except Exception as exc:
        raise ModelLoadFailure(
            "OFFLINE_CONFIGURATION_FAILED",
            "OFFLINE_ENVIRONMENT_SETUP",
            "The training environment could not apply its offline settings.",
            exception=exc,
        ) from exc
    try:
        from ultralytics import SETTINGS, YOLO  # type: ignore[import-not-found]
    except Exception as exc:
        raise classify_model_load_exception(exc, stage="ULTRALYTICS_IMPORT") from exc
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        raise classify_model_load_exception(exc, stage="PYTORCH_IMPORT") from exc
    try:
        for key in ("sync", "hub", "wandb", "mlflow", "comet", "dvc", "clearml", "raytune", "tensorboard"):
            if key in SETTINGS:
                SETTINGS[key] = False
    except Exception as exc:
        raise classify_model_load_exception(exc, stage="OFFLINE_ENVIRONMENT_SETUP") from exc
    started = time.monotonic()
    try:
        model = YOLO(str(Path(checkpoint).absolute()), task=task, verbose=False)
    except Exception as exc:
        raise classify_model_load_exception(exc, stage="MODEL_CONSTRUCTION") from exc
    try:
        model_task = getattr(model, "task", None)
        if model_task and model_task != task:
            raise ValueError(f"unexpected task {model_task!r}")
        class_count = getattr(getattr(model, "model", None), "nc", None)
        class_count = int(class_count) if class_count is not None else None
    except Exception as exc:
        raise classify_model_load_exception(exc, stage="MODEL_METADATA_VALIDATION") from exc
    if task == "detect":
        install_detection_framework_finalization_recovery(model)
    return model, LoadedModelMetadata(
        framework="ultralytics",
        ultralytics_version=getattr(__import__("ultralytics"), "__version__", _package_version("ultralytics")),
        pytorch_version=getattr(torch, "__version__", _package_version("torch")),
        model_class=type(model).__name__,
        task=getattr(model, "task", None),
        class_count=class_count,
        load_duration_seconds=round(time.monotonic() - started, 3),
        cuda_initialized=bool(getattr(torch.cuda, "is_initialized", lambda: False)()),
    )

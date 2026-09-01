"""Authenticated YOLO11 segmentation worker adapter.

The mature detection worker owns process identity, offline isolation,
cancellation, OOM handling, artifact copying and terminal evidence.  This
module changes only task-specific sealed boundaries and delegates execution to
that worker, avoiding a second security/process implementation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from core.trainer.segmentation_checkpoints import resolve_trusted_segmentation_checkpoint_path
from core.trainer.snapshot_materialization import contained_path
from core.models.train.ultralytics.model_loading import (
    load_validated_ultralytics_checkpoint as _shared_model_loader,
)
from . import ultralytics_training_worker as _worker
from .cpu_thread_budget import apply_training_thread_budget
from .ultralytics_segmentation_training import (
    SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID,
    validate_segmentation_execution_bundle,
)


_FRAMEWORK_FINALIZATION_RECOVERY: dict[str, Any] | None = None


def _float(value: Any) -> float | None:
    try:
        if hasattr(value, "item"):
            value = value.item()
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def segmentation_metrics(trainer: Any) -> dict[str, float]:
    """Normalize mask metrics while retaining useful box/loss telemetry."""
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
        # Generic Trainer quality keys intentionally represent MASK metrics for
        # a segmentation task, so existing run graphs remain task-neutral.
        "precision": ("metrics/precision(M)", "metrics/precision(Mask)", "metrics/precision"),
        "recall": ("metrics/recall(M)", "metrics/recall(Mask)", "metrics/recall"),
        "map50": ("metrics/mAP50(M)", "metrics/mAP50(Mask)", "metrics/mAP50"),
        "map50_95": ("metrics/mAP50-95(M)", "metrics/mAP50-95(Mask)", "metrics/mAP50-95"),
        "box_precision": ("metrics/precision(B)",),
        "box_recall": ("metrics/recall(B)",),
        "box_map50": ("metrics/mAP50(B)",),
        "box_map50_95": ("metrics/mAP50-95(B)",),
        "box_loss": ("train/box_loss", "box_loss"),
        "seg_loss": ("train/seg_loss", "seg_loss"),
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


def _recoverable_framework_finalization_failure(
    model: Any,
    exc: BaseException,
) -> dict[str, Any] | None:
    """Recognize a narrow Ultralytics post-training reload failure.

    Recent Ultralytics versions reload the selected checkpoint *after* the
    trainer has already completed every epoch, saved checkpoints, and run
    validation.  A transient/misresolved FileNotFoundError in that final model
    reload must not discard a fully completed local training run.  Recovery is
    deliberately conservative: all requested epochs must have completed, the
    required ``last.pt`` must be a regular non-empty file, and the final mask
    quality metrics must already be available.  Any earlier FileNotFoundError
    continues through the normal failure path unchanged.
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
    completed_epochs = _positive_int(
        (_positive_int(getattr(trainer, "epoch", None)) or -1) + 1
    )
    # Ultralytics stores ``epoch`` zero-based.  Handle epoch 0 explicitly.
    try:
        raw_epoch = int(getattr(trainer, "epoch", -1))
        completed_epochs = raw_epoch + 1 if raw_epoch >= 0 else None
    except (TypeError, ValueError, OverflowError):
        completed_epochs = None

    if (
        expected_epochs is None
        or completed_epochs is None
        or completed_epochs < expected_epochs
    ):
        return None

    last_checkpoint = _regular_nonempty_file(getattr(trainer, "last", None))
    if last_checkpoint is None:
        return None
    best_checkpoint = _regular_nonempty_file(getattr(trainer, "best", None))

    metrics = segmentation_metrics(trainer)
    if any(key not in metrics for key in ("precision", "recall", "map50", "map50_95")):
        return None

    return {
        "recovered": True,
        "reason": "post_training_checkpoint_reload_file_not_found",
        "exception_type": type(exc).__name__,
        "completed_epochs": completed_epochs,
        "expected_epochs": expected_epochs,
        "last_checkpoint_bytes": last_checkpoint.stat().st_size,
        "best_checkpoint_present": best_checkpoint is not None,
    }


def _segmentation_model_loader(
    checkpoint: Path,
    *,
    expected_sha256: str,
    config_dir: Path,
    task: str,
):
    del task
    model, metadata = _shared_model_loader(
        checkpoint,
        expected_sha256=expected_sha256,
        config_dir=config_dir,
        task="segment",
    )
    original_train = model.train

    def resilient_train(*args: Any, **kwargs: Any):
        global _FRAMEWORK_FINALIZATION_RECOVERY
        try:
            return original_train(*args, **kwargs)
        except FileNotFoundError as exc:
            recovery = _recoverable_framework_finalization_failure(model, exc)
            if recovery is None:
                raise
            _FRAMEWORK_FINALIZATION_RECOVERY = recovery
            # The shared worker deliberately does not trust this return value.
            # It re-reads trainer metrics, verifies the immutable snapshot, and
            # copies/hashes the completed checkpoints into app-owned artifacts.
            return getattr(getattr(model, "trainer", None), "metrics", None)

    model.train = resilient_train
    return model, metadata


def _segmentation_checkpoint_resolver(
    *, weights_root: Path, registry_id: str, expected_sha256: str
) -> Path:
    return resolve_trusted_segmentation_checkpoint_path(
        weights_root=weights_root,
        registry_id=registry_id,
        expected_sha256=expected_sha256,
    )


def _repair_task_metadata(
    training_root: Path,
    bundle_path: Path,
    recovery: Mapping[str, Any] | None = None,
) -> None:
    """Replace the inherited worker's detection label in task metadata only."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    run_id, attempt_id = str(bundle["run_id"]), str(bundle["attempt_id"])
    artifact_root = contained_path(
        contained_path(
            contained_path(
                contained_path(Path(training_root).absolute(), "runs", must_exist=True),
                run_id,
                must_exist=True,
            ),
            Path("attempts") / attempt_id,
            must_exist=True,
        ),
        "artifacts",
        must_exist=True,
    )
    report_path = contained_path(artifact_root, "training_report.json", must_exist=True)
    manifest_path = contained_path(artifact_root, "artifact_manifest.json", must_exist=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["task"] = "instance_segmentation"
    report["metric_semantics"] = {
        "precision": "mask_precision",
        "recall": "mask_recall",
        "map50": "mask_map50",
        "map50_95": "mask_map50_95",
    }
    if recovery:
        report["framework_finalization_recovered"] = True
        report["framework_finalization_recovery"] = dict(recovery)
    _worker._atomic_json(report_path, report)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for artifact in manifest.get("artifacts", []):
        relative = str(artifact.get("relative_path") or "")
        if relative.startswith("checkpoints/"):
            artifact["task"] = "instance_segmentation"
        if relative == "training_report.json":
            artifact["byte_size"] = report_path.stat().st_size
            artifact["sha256"] = _worker.sha256_file(report_path)
    _worker._atomic_json(manifest_path, manifest)


def execute(
    training_root: Path,
    weights_root: Path,
    bundle_path: Path,
    worker_token: str,
) -> int:
    global _FRAMEWORK_FINALIZATION_RECOVERY
    _FRAMEWORK_FINALIZATION_RECOVERY = None

    # Native BLAS/OpenMP caps were already passed in the Popen environment for
    # CPU runs, before this module imported the shared worker.  Apply the
    # matching PyTorch intra/inter-op limits only for CPU; CUDA/MPS retain their
    # established runtime behavior.
    bundle_preview = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    selected_device = str(
        (bundle_preview.get("validated_parameters") or {}).get("device") or ""
    ).strip().casefold()
    cpu_budget = (
        apply_training_thread_budget()
        if selected_device == "cpu"
        else {
            "device": selected_device,
            "training_threads": None,
            "reserved_logical_cpus": None,
            "torch_budget_applied": False,
            "native_thread_caps": {},
        }
    )

    # Patch module globals only inside this isolated child process.  The parent
    # service never imports Ultralytics through this boundary.
    previous = {
        "validator": _worker.validate_real_execution_bundle,
        "entrypoint": _worker.REAL_WORKER_ENTRYPOINT_ID,
        "resolver": _worker.resolve_trusted_checkpoint_path,
        "loader": _worker.load_validated_ultralytics_checkpoint,
        "metrics": _worker._metrics,
        "atomic_json": _worker._atomic_json,
        "environment_fingerprint": _worker._environment_fingerprint,
    }
    deferred_exit: dict[str, Any] = {}

    def atomic_with_deferred_exit(path: Path, value: Any) -> None:
        candidate = Path(path)
        if candidate.name == "worker_exit.json":
            deferred_exit["path"] = candidate
            deferred_exit["value"] = dict(value)
            return
        previous["atomic_json"](candidate, value)

    def environment_with_cpu_budget() -> dict[str, Any]:
        value = dict(previous["environment_fingerprint"]())
        value["cpu_thread_budget"] = dict(cpu_budget)
        return value

    _worker.validate_real_execution_bundle = validate_segmentation_execution_bundle
    _worker.REAL_WORKER_ENTRYPOINT_ID = SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID
    _worker.resolve_trusted_checkpoint_path = _segmentation_checkpoint_resolver
    _worker.load_validated_ultralytics_checkpoint = _segmentation_model_loader
    _worker._metrics = segmentation_metrics
    _worker._atomic_json = atomic_with_deferred_exit
    _worker._environment_fingerprint = environment_with_cpu_budget
    code = 2
    try:
        code = int(
            _worker.execute(
                Path(training_root),
                Path(weights_root),
                Path(bundle_path),
                worker_token,
            )
        )
        if code == 0:
            try:
                _repair_task_metadata(
                    Path(training_root),
                    Path(bundle_path),
                    _FRAMEWORK_FINALIZATION_RECOVERY,
                )
            except Exception:
                # Do not publish a successful terminal record if the task
                # metadata/manifest cannot be made self-consistent.
                code = 2
                bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
                attempt_dir = Path(bundle_path).parent
                previous["atomic_json"](
                    contained_path(attempt_dir, "worker_failure.json"),
                    {
                        "code": "SEGMENTATION_ARTIFACT_METADATA_FAILED",
                        "stage": "collecting_artifacts",
                        "message": "Segmentation artifacts could not be finalized safely.",
                        "retryable": True,
                    },
                )
        return code
    finally:
        _worker.validate_real_execution_bundle = previous["validator"]
        _worker.REAL_WORKER_ENTRYPOINT_ID = previous["entrypoint"]
        _worker.resolve_trusted_checkpoint_path = previous["resolver"]
        _worker.load_validated_ultralytics_checkpoint = previous["loader"]
        _worker._metrics = previous["metrics"]
        _worker._atomic_json = previous["atomic_json"]
        _worker._environment_fingerprint = previous["environment_fingerprint"]
        if deferred_exit:
            exit_record = dict(deferred_exit["value"])
            exit_record["exit_code"] = int(code)
            if code == 0 and _FRAMEWORK_FINALIZATION_RECOVERY:
                # The shared worker has already verified and packaged the
                # checkpoints/report after the narrowly recovered framework
                # reload failure, so publish a normal successful terminal
                # category to the durable supervisor.
                exit_record["exit_category"] = "training_completed"
            elif code != 0 and str(exit_record.get("exit_category") or "") == "completed":
                exit_record["exit_category"] = "SEGMENTATION_ARTIFACT_METADATA_FAILED"
            previous["atomic_json"](deferred_exit["path"], exit_record)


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

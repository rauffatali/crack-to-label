"""Read-only completed Trainer results workspace over existing verified artifacts.

This module never evaluates a model, mutates a snapshot, registers a checkpoint,
or activates a model.  It parses the immutable artifacts already produced by a
COMPLETED real-training attempt and serves only a fixed allowlist of plots.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
import yaml

from core.trainer.local_execution import COMPLETED, LocalExecutionError
from core.trainer.snapshot_materialization import contained_path
from . import trainer_task_dispatch


router = APIRouter(prefix="/api/trainer", tags=["trainer-results"])

_MAX_JSON_BYTES = 2 * 1024 * 1024
_MAX_CSV_BYTES = 8 * 1024 * 1024
_MAX_YAML_BYTES = 512 * 1024

# Exact filenames emitted by supported Ultralytics plot modes.  A request never
# becomes a filesystem path until it has matched this set exactly.
_PLOT_ALLOWLIST: dict[str, tuple[str, str]] = {
    "results.png": ("Training trends", "training"),
    "confusion_matrix.png": ("Confusion matrix", "evaluation"),
    "confusion_matrix_normalized.png": ("Normalized confusion matrix", "evaluation"),
    "PR_curve.png": ("Precision-recall curve", "evaluation"),
    "F1_curve.png": ("F1 curve", "evaluation"),
    "P_curve.png": ("Precision curve", "evaluation"),
    "R_curve.png": ("Recall curve", "evaluation"),
    "BoxPR_curve.png": ("Box precision-recall curve", "evaluation"),
    "BoxF1_curve.png": ("Box F1 curve", "evaluation"),
    "BoxP_curve.png": ("Box precision curve", "evaluation"),
    "BoxR_curve.png": ("Box recall curve", "evaluation"),
    "MaskPR_curve.png": ("Mask precision-recall curve", "evaluation"),
    "MaskF1_curve.png": ("Mask F1 curve", "evaluation"),
    "MaskP_curve.png": ("Mask precision curve", "evaluation"),
    "MaskR_curve.png": ("Mask recall curve", "evaluation"),
}


def _float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _bounded_json(path: Path, *, limit: int = _MAX_JSON_BYTES) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > limit:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def _bounded_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > _MAX_YAML_BYTES:
        return {}
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, yaml.YAMLError, TypeError, ValueError):
        return {}


def _safe_scalar_map(value: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, raw in value.items():
        name = str(key)[:120]
        if raw is None or isinstance(raw, (bool, int, float, str)):
            result[name] = raw if not isinstance(raw, str) else raw[:500]
    return result


def _column(row: Mapping[str, Any], *names: str) -> float | None:
    normalized = {str(key).strip(): value for key, value in row.items()}
    for name in names:
        value = _float(normalized.get(name))
        if value is not None:
            return value
    return None


def _parse_results_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > _MAX_CSV_BYTES:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            previous_time: float | None = None
            for index, raw in enumerate(reader):
                if index >= 10000:
                    break
                epoch_raw = _column(raw, "epoch")
                epoch = int(epoch_raw) + 1 if epoch_raw is not None else index + 1
                cumulative_time = _column(raw, "time")
                epoch_seconds = None
                if cumulative_time is not None:
                    epoch_seconds = (
                        cumulative_time - previous_time
                        if previous_time is not None
                        else cumulative_time
                    )
                    previous_time = cumulative_time
                rows.append(
                    {
                        "epoch": epoch,
                        "time_seconds": cumulative_time,
                        "epoch_duration_seconds": epoch_seconds,
                        "train_box_loss": _column(raw, "train/box_loss"),
                        "train_seg_loss": _column(raw, "train/seg_loss"),
                        "train_cls_loss": _column(raw, "train/cls_loss"),
                        "train_dfl_loss": _column(raw, "train/dfl_loss"),
                        "val_box_loss": _column(raw, "val/box_loss"),
                        "val_seg_loss": _column(raw, "val/seg_loss"),
                        "val_cls_loss": _column(raw, "val/cls_loss"),
                        "val_dfl_loss": _column(raw, "val/dfl_loss"),
                        "box_precision": _column(raw, "metrics/precision(B)"),
                        "box_recall": _column(raw, "metrics/recall(B)"),
                        "box_map50": _column(raw, "metrics/mAP50(B)"),
                        "box_map50_95": _column(raw, "metrics/mAP50-95(B)"),
                        "mask_precision": _column(raw, "metrics/precision(M)", "metrics/precision(Mask)"),
                        "mask_recall": _column(raw, "metrics/recall(M)", "metrics/recall(Mask)"),
                        "mask_map50": _column(raw, "metrics/mAP50(M)", "metrics/mAP50(Mask)"),
                        "mask_map50_95": _column(raw, "metrics/mAP50-95(M)", "metrics/mAP50-95(Mask)"),
                        "precision": _column(raw, "metrics/precision", "precision"),
                        "recall": _column(raw, "metrics/recall", "recall"),
                        "map50": _column(raw, "metrics/mAP50", "map50"),
                        "map50_95": _column(raw, "metrics/mAP50-95", "map50_95"),
                        "lr_pg0": _column(raw, "lr/pg0"),
                        "lr_pg1": _column(raw, "lr/pg1"),
                        "lr_pg2": _column(raw, "lr/pg2"),
                    }
                )
    except (OSError, UnicodeError, csv.Error, TypeError, ValueError):
        return []
    return rows


def _metric_group(final: Mapping[str, Any], *, segmentation: bool) -> dict[str, Any]:
    if segmentation:
        return {
            "precision": _float(final.get("precision")),
            "recall": _float(final.get("recall")),
            "map50": _float(final.get("map50")),
            "map50_95": _float(final.get("map50_95")),
        }
    return {
        "precision": _float(final.get("precision")),
        "recall": _float(final.get("recall")),
        "map50": _float(final.get("map50")),
        "map50_95": _float(final.get("map50_95")),
    }


def _resolve_plot(attempt_dir: Path, plot_name: str) -> Path | None:
    if plot_name not in _PLOT_ALLOWLIST or Path(plot_name).name != plot_name:
        return None
    artifact_root = contained_path(attempt_dir, "artifacts", must_exist=True)
    direct = contained_path(artifact_root, plot_name)
    if direct.is_file() and not direct.is_symlink():
        return direct
    output_root = contained_path(attempt_dir, "training_output")
    if not output_root.is_dir():
        return None
    # Ultralytics writes into one framework-selected run directory beneath the
    # attempt-owned output root. Only an exact allowlisted basename one level
    # below that root is considered.
    for child in output_root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        candidate = contained_path(child, plot_name)
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    return None


def _context(run_id: str) -> tuple[Any, dict[str, Any], str, Path]:
    service = trainer_task_dispatch._task_run_service()
    try:
        run = service.reconcile(run_id)
    except LocalExecutionError as exc:
        raise HTTPException(status_code=404 if exc.code == "RUN_NOT_FOUND" else 409, detail={"code": exc.code, "message": exc.safe_message}) from exc
    if run.get("status") != COMPLETED or run.get("execution_mode") != "ultralytics-detection-training-v1":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "TRAINING_RESULTS_NOT_AVAILABLE",
                "message": "Training results are available only for completed real-training runs.",
            },
        )
    attempt_id = str(run.get("current_attempt_id") or "")
    if not attempt_id:
        raise HTTPException(status_code=409, detail={"code": "TRAINING_ATTEMPT_MISSING", "message": "The completed run has no current training attempt."})
    try:
        service.verify_artifacts(run_id, attempt_id)
    except LocalExecutionError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": exc.safe_message}) from exc
    return service, run, attempt_id, service._attempt_dir(run_id, attempt_id)


def _build_results(run_id: str) -> dict[str, Any]:
    service, run, attempt_id, attempt_dir = _context(run_id)
    artifact_root = contained_path(attempt_dir, "artifacts", must_exist=True)
    report = _bounded_json(contained_path(artifact_root, "training_report.json"))
    metrics_doc = _bounded_json(contained_path(artifact_root, "final_metrics.json"))
    run_manifest = _bounded_json(contained_path(service._run_dir(run_id), "run_manifest.json"))
    derived = _bounded_json(contained_path(attempt_dir, "derived_dataset_report.json"))
    args = _bounded_yaml(contained_path(artifact_root, "args.yaml"))
    trends = _parse_results_csv(contained_path(artifact_root, "results.csv"))
    if not trends:
        # The framework copy is optional; normalized epoch history remains an
        # existing lightweight artifact and is not recomputed.
        epochs = metrics_doc.get("epochs")
        if isinstance(epochs, list):
            for value in epochs[:10000]:
                if isinstance(value, Mapping):
                    trends.append({str(k): v for k, v in value.items() if isinstance(v, (int, float))})

    final = metrics_doc.get("final") if isinstance(metrics_doc.get("final"), Mapping) else {}
    segmentation = "segmentation" in str(run.get("model_family_id") or "")
    box_metrics = {
        "precision": _float(final.get("box_precision" if segmentation else "precision")),
        "recall": _float(final.get("box_recall" if segmentation else "recall")),
        "map50": _float(final.get("box_map50" if segmentation else "map50")),
        "map50_95": _float(final.get("box_map50_95" if segmentation else "map50_95")),
    }
    mask_metrics = _metric_group(final, segmentation=True) if segmentation else None

    checkpoints: list[dict[str, Any]] = []
    for kind in ("best", "last"):
        path = contained_path(artifact_root, Path("checkpoints") / f"{kind}.pt")
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        checkpoints.append(
            {
                "kind": kind,
                "filename": f"{kind}.pt",
                "byte_size": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "verification_status": "verified",
                "recommended": kind == "best" or (kind == "last" and not (artifact_root / "checkpoints" / "best.pt").is_file()),
                "recommendation_reason": (
                    "Best validation checkpoint produced by training."
                    if kind == "best"
                    else "Final checkpoint; use when no best checkpoint was produced."
                ),
                "registration_status": "not_registered",
                "activation_status": "not_activated",
            }
        )

    plots: list[dict[str, str]] = []
    for name, (label, category) in _PLOT_ALLOWLIST.items():
        if _resolve_plot(attempt_dir, name) is not None:
            plots.append(
                {
                    "name": name,
                    "label": label,
                    "category": category,
                    "url": f"/api/trainer/runs/{run_id}/results/plots/{name}",
                }
            )

    public = service.public_run(run)
    config = dict(run_manifest.get("validated_parameters") or public.get("parameters") or {})
    return {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "display_name": run.get("display_name"),
        "status": COMPLETED,
        "model_family_id": run.get("model_family_id"),
        "model_size": config.get("model_size") or report.get("model_size"),
        "task": report.get("task") or ("instance_segmentation" if segmentation else "object_detection"),
        "started_at": run.get("started_at") or report.get("started_at"),
        "completed_at": run.get("completed_at") or report.get("ended_at"),
        "duration_seconds": _float(report.get("duration_seconds")),
        "completed_epochs": report.get("completed_epochs") or metrics_doc.get("completed_epochs") or public.get("current_epoch"),
        "total_epochs": config.get("epochs") or public.get("total_epochs"),
        "best_epoch": metrics_doc.get("best_epoch") or report.get("best_epoch"),
        "best_metric": public.get("best_metric"),
        "train_count": report.get("train_count") or derived.get("train_count"),
        "validation_count": report.get("validation_count") or derived.get("validation_count"),
        "model_registered": bool(report.get("model_registered", False)),
        "model_activated": bool(report.get("model_activated", False)),
        "evaluation": {
            "box": box_metrics,
            "mask": mask_metrics,
            "class_metrics": [],
            "source": "existing_training_artifacts",
        },
        "trends": trends,
        "checkpoints": checkpoints,
        "configuration": _safe_scalar_map(config),
        "framework_args": _safe_scalar_map(args),
        "plots": plots,
        "optional_artifacts": {
            "results_csv": (artifact_root / "results.csv").is_file(),
            "args_yaml": (artifact_root / "args.yaml").is_file(),
            "plot_count": len(plots),
        },
    }


@router.get("/runs/{run_id}/results")
async def trainer_completed_results(run_id: str) -> dict[str, Any]:
    """Parse a completed run's existing artifacts off the event loop."""
    return await run_in_threadpool(_build_results, run_id)


@router.get("/runs/{run_id}/results/plots/{plot_name}")
async def trainer_completed_result_plot(run_id: str, plot_name: str) -> FileResponse:
    """Serve one fixed-name existing plot; arbitrary filesystem paths are rejected."""
    if plot_name not in _PLOT_ALLOWLIST or Path(plot_name).name != plot_name:
        raise HTTPException(status_code=404, detail="Training result plot was not found.")
    _service, _run, _attempt_id, attempt_dir = await run_in_threadpool(_context, run_id)
    path = await run_in_threadpool(_resolve_plot, attempt_dir, plot_name)
    if path is None:
        raise HTTPException(status_code=404, detail="Training result plot was not found.")
    return FileResponse(path=str(path), media_type="image/png", filename=plot_name)

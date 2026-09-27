"""Evaluation evidence for baselines adopted from standalone Trainer.

Trainer owns V0 training. Human Loop still needs a canonical validation baseline
against the frozen scientific split before it can compare and promote V1. This
module bridges those responsibilities without retraining the adopted checkpoint.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from core.io.data_loader import load_images

from .baseline_training import BASELINE_REPORT_SCHEMA_VERSION
from .dataset_audit import audit_dataset, write_audit_report
from .lifecycle import ModelVersionEntry
from .mask_metrics import BaselineMaskEvaluationSpec, evaluate_baseline_masks
from .mask_semantics import inspect_mask_semantics, write_mask_semantics_report
from .project_training import baseline_split_path
from .splits import load_split_manifest, split_manifest_digest


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is unreadable.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return payload


def ensure_trainer_baseline_evidence(
    dataset_root: str | Path,
    entry: ModelVersionEntry,
    *,
    config: Mapping[str, Any],
    evaluate_masks: bool,
    model_factory: Callable[[str], Any] | None = None,
    progress_callback: Callable[[float, str, int | None, int | None], None] | None = None,
) -> dict[str, Any]:
    """Create/reuse Human Loop evaluation evidence for a Trainer-adopted V0.

    evaluate_masks=False is cheap and is used during adoption: it freezes the
    exact baseline split identity and writes the canonical baseline descriptor.
    evaluate_masks=True additionally evaluates the already-trained checkpoint
    on the frozen validation role exactly once so V1 evaluation has a comparable
    baseline. The protected test role is never used for candidate promotion.
    """

    if progress_callback is not None:
        progress_callback(0.0, "Resolving Trainer baseline evidence", None, None)

    if not bool(entry.metadata.get("baseline")):
        raise ValueError("Only a registered baseline can provide baseline evidence.")
    if str(entry.metadata.get("training_owner") or "") != "standalone-trainer":
        raise ValueError("This evidence bridge is only for Trainer-adopted baselines.")

    dataset = Path(dataset_root).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {dataset}")

    frozen_split_raw = str(entry.metadata.get("source_split_manifest") or "").strip()
    if frozen_split_raw:
        # Trainer adoption freezes the scientific split identity on the model
        # entry. Reuse that exact manifest even if the current/frozen project
        # config no longer carries the original dataset-profile pin.
        split_path = Path(frozen_split_raw).expanduser().resolve(strict=False)
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Trainer-adopted baseline split does not exist: {split_path}"
            )
    else:
        # Backward compatibility for older Trainer-adopted entries that predate
        # source_split_manifest metadata.
        split_path = baseline_split_path(config, dataset)
        if not split_path.is_file():
            raise FileNotFoundError(f"Frozen baseline split does not exist: {split_path}")
    manifest = load_split_manifest(split_path)
    images = [str(value) for value in load_images(str(dataset))]
    manifest.verify_source(images)

    checkpoint = Path(entry.checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trainer-adopted baseline checkpoint does not exist: {checkpoint}")

    workspace = dataset / "output" / "miirag"
    training_dir = workspace / "training" / entry.version_id
    report_path = training_dir / "miirag_baseline_report.json"
    metrics_path = training_dir / "miirag_mask_metrics.json"

    parameters = dict(entry.metadata.get("training_parameters") or {})
    image_size = int(parameters.get("image_size", parameters.get("imgsz", 640)) or 640)
    if image_size <= 0:
        image_size = 640
    device = str(parameters.get("device", "cpu") or "cpu").strip() or "cpu"
    assignment_digest = split_manifest_digest(manifest)

    expected_report = {
        "schema_version": BASELINE_REPORT_SCHEMA_VERSION,
        "created_at": entry.created_at.isoformat(),
        "version_id": entry.version_id,
        "model_family": entry.model_family,
        "adapter_id": entry.adapter_id,
        "checkpoint_path": str(checkpoint),
        "source": "trainer-adoption",
        "trainer_run_id": entry.metadata.get("trainer_run_id"),
        "trainer_snapshot_id": entry.metadata.get("trainer_snapshot_id"),
        "source_split_digest": manifest.source_digest,
        "source_split_manifest": str(split_path),
        "source_split_manifest_digest": assignment_digest,
        "source_count": manifest.source_count,
        "roles": {
            "train": {"image_count": len(manifest.train)},
            "validation": {"image_count": len(manifest.validation)},
            "test": {"image_count": len(manifest.test)},
        },
        "training": {
            **parameters,
            "untouched_test_used_for_candidate_promotion": False,
        },
        "validation_metrics": {},
        "untouched_test_metrics": {},
    }

    if report_path.is_file():
        existing = _load_json(report_path, "Trainer baseline report")
        if (
            str(existing.get("version_id") or "") != entry.version_id
            or str(existing.get("source_split_digest") or "") != manifest.source_digest
            or str(existing.get("source_split_manifest_digest") or "") != assignment_digest
            or str(existing.get("checkpoint_path") or "") != str(checkpoint)
        ):
            raise ValueError(
                "Existing Trainer baseline evidence does not match the active V0 lineage."
            )
    else:
        _atomic_json(report_path, expected_report)

    result: dict[str, Any] = {
        "baseline_report": str(report_path),
        "mask_metrics": str(metrics_path),
        "source_split_digest": manifest.source_digest,
        "source_split_manifest": str(split_path),
        "source_split_manifest_digest": assignment_digest,
        "source_count": manifest.source_count,
        "train_count": len(manifest.train),
        "validation_count": len(manifest.validation),
        "test_count": len(manifest.test),
        "mask_metrics_ready": metrics_path.is_file(),
    }
    if not evaluate_masks:
        if progress_callback is not None:
            progress_callback(100.0, "Baseline lineage evidence ready", None, None)
        return result

    semantics_path = workspace / "mask_semantics.json"
    if not semantics_path.is_file():
        # Older Trainer-adopted baselines may predate MIIRAG dataset
        # preparation. The raster evaluation contract can be reconstructed
        # deterministically from the unchanged source image/mask inventory;
        # this does not alter training membership or retrain either model.
        if progress_callback is not None:
            progress_callback(3.0, "Recovering Human Loop mask semantics", None, None)
        audit = audit_dataset(dataset, inspect_dimensions=True, verify_files=False)
        summary = dict(audit.get("summary") or {})
        if not bool(summary.get("ready_for_split")):
            raise ValueError(
                "Human Loop mask semantics are missing and the source dataset "
                "cannot be safely re-audited for raster evaluation."
            )
        audit_image_ids = [str(item.get("image") or "") for item in audit.get("pairs", [])]
        # The semantics evidence must describe the same immutable source
        # inventory as the recovered Trainer V0 split.
        manifest.verify_source(audit_image_ids)
        write_audit_report(audit, workspace / "dataset_audit.json")
        semantics = inspect_mask_semantics(dataset, audit)
        semantics_summary = dict(semantics.get("summary") or {})
        if not bool(semantics_summary.get("ready_for_conversion")):
            raise ValueError(
                "Recovered mask semantics are not safe for binary raster evaluation."
            )
        write_mask_semantics_report(semantics, semantics_path)
        if progress_callback is not None:
            progress_callback(
                8.0,
                "Human Loop mask semantics recovered",
                int(semantics_summary.get("profiled_count", 0) or 0),
                int(semantics_summary.get("mask_count", 0) or 0),
            )

    if metrics_path.is_file():
        metrics = _load_json(metrics_path, "Trainer baseline mask metrics")
        if (
            str(metrics.get("version_id") or "") != entry.version_id
            or str(metrics.get("source_split_digest") or "") != manifest.source_digest
            or str(metrics.get("source_split_manifest_digest") or "") != assignment_digest
            or "validation" not in list(metrics.get("roles_evaluated") or [])
        ):
            raise ValueError(
                "Existing Trainer baseline mask metrics do not match the active V0 lineage."
            )
        if progress_callback is not None:
            validation_count = len(manifest.validation)
            progress_callback(
                100.0,
                "Reusing existing baseline validation evidence",
                validation_count,
                validation_count,
            )
    else:
        metrics = evaluate_baseline_masks(
            BaselineMaskEvaluationSpec(
                dataset_root=dataset,
                baseline_report=report_path,
                split_manifest=split_path,
                mask_semantics_report=semantics_path,
                output_path=metrics_path,
                image_size=image_size,
                device=device,
                roles=("validation",),
            ),
            model_factory=model_factory,
            evaluated_at=datetime.now(timezone.utc),
            progress_callback=progress_callback,
        )

    result["mask_metrics_ready"] = True
    result["mask_metrics_report"] = metrics
    return result

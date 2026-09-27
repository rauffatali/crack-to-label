"""Frozen-rule candidate validation and promotion-gate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from .candidate_validation import CandidateValidationSpec, evaluate_candidate_validation
from .evaluation import MetricRule, evaluate_candidate, save_evaluation_report
from .project_config import resolve_project_config
from .project_training import baseline_split_path
from .service import HumanLoopService
from .trainer_baseline_evidence import ensure_trainer_baseline_evidence


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe(value: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Unable to derive a safe MIIRAG identifier.")
    return cleaned


@dataclass(frozen=True)
class ProjectCandidateEvaluationResult:
    baseline_version: str
    candidate_version: str
    validation_report: Path
    evaluation_report: Path
    passed: bool
    baseline_metrics: Mapping[str, Any]
    candidate_metrics: Mapping[str, Any]
    deltas: Mapping[str, Any]
    rules: tuple[Mapping[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_version": self.baseline_version,
            "candidate_version": self.candidate_version,
            "validation_report": str(self.validation_report),
            "evaluation_report": str(self.evaluation_report),
            "passed": self.passed,
            "baseline_metrics": dict(self.baseline_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "deltas": dict(self.deltas),
            "rules": [dict(item) for item in self.rules],
        }


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return payload


def _candidate_for_evaluation(service: HumanLoopService, candidate_version: str | None):
    if candidate_version:
        return service.model_registry.get(candidate_version)
    candidates = [
        entry for entry in service.model_registry.versions()
        if entry.status.value == "candidate"
    ]
    if not candidates:
        raise ValueError("No candidate model is registered for evaluation.")
    if len(candidates) > 1:
        raise ValueError("More than one candidate exists. Select a candidate version explicitly.")
    return candidates[0]


def evaluate_configured_candidate(
    config: Mapping[str, Any] | None = None,
    *,
    candidate_version: str | None = None,
    progress_callback: Callable[[float, str, int | None, int | None], None] | None = None,
) -> ProjectCandidateEvaluationResult:
    """Compare V1 on frozen validation and apply rules frozen with its feedback batch."""

    def report(
        percent: float,
        stage: str,
        current: int | None = None,
        total: int | None = None,
    ) -> None:
        if progress_callback is not None:
            progress_callback(percent, stage, current, total)

    report(2.0, "Validating evaluation configuration")
    resolved = dict(config or resolve_project_config())
    dataset_cfg = dict(resolved.get("dataset") or {})
    dataset_raw = str(dataset_cfg.get("path", "") or "").strip()
    if not dataset_raw:
        raise ValueError("Dataset path is not configured.")
    dataset = Path(dataset_raw).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")

    service = HumanLoopService(dataset / "output" / "miirag")
    candidate = _candidate_for_evaluation(service, candidate_version)
    report(8.0, "Checking candidate lineage")
    if not candidate.parent_version:
        raise ValueError("Candidate has no parent baseline version.")
    batch_id = str(candidate.metadata.get("feedback_batch_id", "") or "").strip()
    if not batch_id:
        raise ValueError("Candidate metadata is missing feedback_batch_id.")

    snapshot_path = service.root / "experiments" / f"{_safe(batch_id)}.json"
    snapshot = _load_json(snapshot_path, "Frozen experiment snapshot")
    snapshot_config = dict(snapshot.get("project_config") or {})
    promotion = dict(snapshot_config.get("promotion") or {})
    raw_rules = list(promotion.get("rules") or [])
    if not raw_rules:
        raise ValueError(
            "Frozen experiment snapshot has no promotion rules. Fix rules before candidate creation."
        )
    rules = tuple(MetricRule.from_dict(dict(item)) for item in raw_rules)
    report(12.0, "Frozen promotion rules loaded")

    baseline_mask_report = (
        service.root / "training" / candidate.parent_version / "miirag_mask_metrics.json"
    )
    parent = service.model_registry.get(candidate.parent_version)
    if str(parent.metadata.get("training_owner") or "") == "standalone-trainer":
        # Trainer owns V0 training, but Human Loop owns the frozen validation
        # comparison used for V1 promotion. Generate this evidence once for
        # adopted baselines and reuse it on later candidate evaluations.
        report(15.0, "Preparing baseline validation evidence")
        evidence = ensure_trainer_baseline_evidence(
            dataset,
            parent,
            config=snapshot_config or resolved,
            evaluate_masks=True,
            progress_callback=lambda pct, stage, current, total: report(
                15.0 + (float(pct) * 0.35),
                stage,
                current,
                total,
            ),
        )
        baseline_mask_report = Path(str(evidence["mask_metrics"]))
        # The evidence bridge resolves the exact split frozen when Trainer V0
        # was adopted. Do not recalculate a legacy/default baseline_split.json.
        split_manifest = Path(str(evidence["source_split_manifest"]))
    else:
        split_manifest = baseline_split_path(snapshot_config or resolved, dataset)
        report(50.0, "Baseline validation evidence ready")
    semantics = service.root / "mask_semantics.json"
    validation_path = (
        service.root / "training" / candidate.version_id / "miirag_candidate_validation.json"
    )

    if validation_path.exists():
        report(88.0, "Reusing existing candidate validation")
        validation = _load_json(validation_path, "Candidate validation report")
        if str(validation.get("candidate_version", "")) != candidate.version_id:
            raise ValueError("Existing candidate validation report belongs to another model.")
        if str(validation.get("baseline_version", "")) != candidate.parent_version:
            raise ValueError("Existing candidate validation report belongs to another baseline.")
    else:
        device = str((snapshot_config.get("adaptation") or {}).get("device", "cpu") or "cpu")
        report(52.0, "Starting candidate validation")
        validation = evaluate_candidate_validation(
            CandidateValidationSpec(
                dataset_root=dataset,
                candidate_version=candidate.version_id,
                baseline_mask_report=baseline_mask_report,
                split_manifest=split_manifest,
                mask_semantics_report=semantics,
                output_path=validation_path,
                device=device,
            ),
            service.model_registry,
            progress_callback=lambda pct, stage, current, total: report(
                52.0 + (float(pct) * 0.38),
                stage,
                current,
                total,
            ),
        )

    report(92.0, "Comparing parent and candidate metrics")
    baseline_metrics = dict(validation.get("baseline_validation") or {})
    candidate_metrics = dict(validation.get("candidate_validation") or {})
    gate = evaluate_candidate(
        candidate.parent_version,
        candidate.version_id,
        baseline_metrics,
        candidate_metrics,
        rules,
    )
    evaluation_path = service.root / "evaluations" / f"{_safe(candidate.version_id)}.json"
    save_evaluation_report(evaluation_path, gate, overwrite=True)
    report(100.0, "Evaluation complete")

    return ProjectCandidateEvaluationResult(
        baseline_version=candidate.parent_version,
        candidate_version=candidate.version_id,
        validation_report=validation_path,
        evaluation_report=evaluation_path,
        passed=gate.passed,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        deltas=dict(validation.get("candidate_minus_baseline") or {}),
        rules=tuple(rule.to_dict() for rule in rules),
    )

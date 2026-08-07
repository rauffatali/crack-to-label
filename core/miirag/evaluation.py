"""Configurable V0-versus-candidate evaluation gate for MIIRAG.

MIIRAG intentionally does not hard-code project pass thresholds.  The mentor and
team can agree the priority metrics and tolerances, then encode them as
`MetricRule` objects.  The same engine supports model-quality metrics (higher is
usually better) and human-efficiency metrics (lower is often better).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


class MetricDirection(str, Enum):
    """Whether an evaluation metric should increase or decrease."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass(frozen=True)
class MetricRule:
    """One metric requirement for candidate promotion.

    `minimum_improvement` is expressed in the metric's native units.  For a
    MAXIMIZE rule, improvement = candidate - baseline.  For a MINIMIZE rule,
    improvement = baseline - candidate.  Use zero to forbid regression, a
    positive value to demand improvement, or a small negative value to allow a
    documented tolerance.
    """

    metric: str
    direction: MetricDirection
    minimum_improvement: float = 0.0
    required: bool = True

    def __post_init__(self) -> None:
        if not self.metric.strip():
            raise ValueError("Metric rule name must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "direction": self.direction.value,
            "minimum_improvement": self.minimum_improvement,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MetricRule":
        return cls(
            metric=str(value["metric"]),
            direction=MetricDirection(str(value["direction"])),
            minimum_improvement=float(value.get("minimum_improvement", 0.0)),
            required=bool(value.get("required", True)),
        )


@dataclass(frozen=True)
class MetricEvaluation:
    """Result of applying one metric rule to V0 and candidate values."""

    rule: MetricRule
    baseline_value: float | None
    candidate_value: float | None
    improvement: float | None
    passed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule.to_dict(),
            "baseline_value": self.baseline_value,
            "candidate_value": self.candidate_value,
            "improvement": self.improvement,
            "passed": self.passed,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MetricEvaluation":
        return cls(
            rule=MetricRule.from_dict(dict(value["rule"])),
            baseline_value=None if value.get("baseline_value") is None else float(value["baseline_value"]),
            candidate_value=None if value.get("candidate_value") is None else float(value["candidate_value"]),
            improvement=None if value.get("improvement") is None else float(value["improvement"]),
            passed=bool(value["passed"]),
            reason=str(value["reason"]),
        )


@dataclass(frozen=True)
class CandidateEvaluationReport:
    """Versionable result of evaluating one candidate model against a baseline."""

    baseline_version: str
    candidate_version: str
    evaluated_at: datetime
    results: tuple[MetricEvaluation, ...]
    passed: bool

    def __post_init__(self) -> None:
        if not self.baseline_version.strip() or not self.candidate_version.strip():
            raise ValueError("Baseline and candidate version IDs must not be empty.")
        if not self.results:
            raise ValueError("Candidate evaluation requires at least one metric rule.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_version": self.baseline_version,
            "candidate_version": self.candidate_version,
            "evaluated_at": self.evaluated_at.isoformat(),
            "results": [result.to_dict() for result in self.results],
            "passed": self.passed,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateEvaluationReport":
        return cls(
            baseline_version=str(value["baseline_version"]),
            candidate_version=str(value["candidate_version"]),
            evaluated_at=datetime.fromisoformat(str(value["evaluated_at"])),
            results=tuple(MetricEvaluation.from_dict(dict(item)) for item in value["results"]),
            passed=bool(value["passed"]),
        )


def evaluate_candidate(
    baseline_version: str,
    candidate_version: str,
    baseline_metrics: Mapping[str, float],
    candidate_metrics: Mapping[str, float],
    rules: Sequence[MetricRule],
    *,
    evaluated_at: datetime | None = None,
) -> CandidateEvaluationReport:
    """Compare a candidate with V0 using explicitly configured metric rules."""

    if not rules:
        raise ValueError("At least one evaluation rule is required.")

    results: list[MetricEvaluation] = []
    for rule in rules:
        baseline_raw = baseline_metrics.get(rule.metric)
        candidate_raw = candidate_metrics.get(rule.metric)
        if baseline_raw is None or candidate_raw is None:
            missing = []
            if baseline_raw is None:
                missing.append("baseline")
            if candidate_raw is None:
                missing.append("candidate")
            required_failure = rule.required
            results.append(
                MetricEvaluation(
                    rule=rule,
                    baseline_value=None if baseline_raw is None else float(baseline_raw),
                    candidate_value=None if candidate_raw is None else float(candidate_raw),
                    improvement=None,
                    passed=not required_failure,
                    reason=(
                        f"Missing {' and '.join(missing)} value for required metric."
                        if required_failure
                        else f"Optional metric skipped because {' and '.join(missing)} value is missing."
                    ),
                )
            )
            continue

        baseline_value = float(baseline_raw)
        candidate_value = float(candidate_raw)
        if rule.direction is MetricDirection.MAXIMIZE:
            improvement = candidate_value - baseline_value
        else:
            improvement = baseline_value - candidate_value
        passed = improvement >= rule.minimum_improvement
        results.append(
            MetricEvaluation(
                rule=rule,
                baseline_value=baseline_value,
                candidate_value=candidate_value,
                improvement=improvement,
                passed=passed,
                reason=(
                    f"Improvement {improvement:.6g} meets required {rule.minimum_improvement:.6g}."
                    if passed
                    else f"Improvement {improvement:.6g} is below required {rule.minimum_improvement:.6g}."
                ),
            )
        )

    passed = all(result.passed or not result.rule.required for result in results)
    return CandidateEvaluationReport(
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        evaluated_at=evaluated_at or datetime.now(timezone.utc),
        results=tuple(results),
        passed=passed,
    )


def save_evaluation_report(
    path: str | Path,
    report: CandidateEvaluationReport,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist an evaluation report atomically for promotion auditability."""

    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Evaluation report already exists at '{destination}'. Use a new versioned path instead."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(destination)
    return destination


def load_evaluation_report(path: str | Path) -> CandidateEvaluationReport:
    """Load a previously persisted candidate evaluation report."""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Candidate evaluation report must be a JSON object.")
    return CandidateEvaluationReport.from_dict(payload)

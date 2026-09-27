"""Human-friendly MIIRAG project and machine-local configuration.

The shared project configuration lives in ``configs/miirag/project.yaml``.
Machine-specific values (dataset path, device overrides, etc.) live in
``.miirag/local.yaml`` and are intentionally gitignored.

Configuration is merged in this order:
    shared project -> machine-local overrides -> environment dataset override.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
from typing import Any, Mapping

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_CONFIG = REPO_ROOT / "configs" / "miirag" / "project.yaml"
DEFAULT_LOCAL_CONFIG = REPO_ROOT / ".miirag" / "local.yaml"
DATASET_PROFILE_DIR = REPO_ROOT / "configs" / "miirag" / "datasets"
DATASET_ENV_VAR = "MIIRAG_DATASET"


def _read_yaml(path: Path, *, required: bool = False) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"MIIRAG configuration file not found: {path}")
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"MIIRAG YAML must contain a mapping at the top level: {path}")
    return dict(payload)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(dict(result[key]), value)
        else:
            result[key] = deepcopy(value)
    return result


def available_dataset_profiles(profile_dir: str | Path | None = None) -> list[str]:
    root = Path(profile_dir) if profile_dir is not None else DATASET_PROFILE_DIR
    if not root.is_dir():
        return []
    return sorted(
        path.stem
        for path in root.glob("*.yaml")
        if path.is_file() and not path.name.startswith("_")
    )


def load_dataset_profile(
    profile_name: str,
    *,
    profile_dir: str | Path | None = None,
) -> dict[str, Any]:
    name = str(profile_name or "").strip()
    if not name:
        raise ValueError("dataset.profile must not be empty.")
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in name):
        raise ValueError("dataset.profile may contain only letters, numbers, '-' and '_'.")
    root = Path(profile_dir) if profile_dir is not None else DATASET_PROFILE_DIR
    path = root / f"{name}.yaml"
    payload = _read_yaml(path, required=True)
    payload.setdefault("id", name)
    return payload


def resolve_project_config(
    *,
    project_path: str | Path | None = None,
    local_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    profile_dir: str | Path | None = None,
) -> dict[str, Any]:
    project = Path(project_path) if project_path is not None else DEFAULT_PROJECT_CONFIG
    local = Path(local_path) if local_path is not None else DEFAULT_LOCAL_CONFIG
    env = dict(os.environ if environ is None else environ)

    resolved = _deep_merge(_read_yaml(project, required=True), _read_yaml(local))
    dataset = dict(resolved.get("dataset") or {})
    env_dataset = str(env.get(DATASET_ENV_VAR, "") or "").strip()
    if env_dataset:
        dataset["path"] = env_dataset
    resolved["dataset"] = dataset

    profile_name = str(dataset.get("profile", "") or "").strip()
    if profile_name:
        resolved["dataset_profile"] = load_dataset_profile(
            profile_name,
            profile_dir=profile_dir,
        )
    else:
        resolved["dataset_profile"] = None

    validate_project_config(resolved)
    return resolved


def _validate_training_block(config: Mapping[str, Any], name: str) -> None:
    block = dict(config.get(name) or {})
    if int(block.get("epochs", 0)) <= 0:
        raise ValueError(f"{name}.epochs must be greater than zero.")
    if int(block.get("image_size", 0)) <= 0:
        raise ValueError(f"{name}.image_size must be greater than zero.")
    if int(block.get("batch_size", 0)) <= 0:
        raise ValueError(f"{name}.batch_size must be greater than zero.")
    if int(block.get("workers", 0)) < 0:
        raise ValueError(f"{name}.workers cannot be negative.")
    if not str(block.get("device", "") or "").strip():
        raise ValueError(f"{name}.device must not be empty.")


def validate_project_config(config: Mapping[str, Any]) -> None:
    dataset = dict(config.get("dataset") or {})
    profile = str(dataset.get("profile", "") or "").strip()
    if not profile:
        raise ValueError("dataset.profile must be configured.")

    model = dict(config.get("model") or {})
    if not str(model.get("family", "") or "").strip():
        raise ValueError("model.family must be configured.")
    if not str(model.get("pretrained", "") or "").strip():
        raise ValueError("model.pretrained must be configured.")

    split = dict(config.get("baseline_split") or {})
    train = float(split.get("train_fraction", 0))
    validation = float(split.get("validation_fraction", 0))
    test = float(split.get("test_fraction", 0))
    if any(value <= 0 or value >= 1 for value in (train, validation, test)):
        raise ValueError("baseline_split fractions must all be between 0 and 1.")
    if abs((train + validation + test) - 1.0) > 1e-9:
        raise ValueError("baseline_split fractions must sum to 1.0.")

    human_loop = dict(config.get("human_loop") or {})
    threshold = int(human_loop.get("threshold", 0))
    minimum_corrected = int(human_loop.get("minimum_corrected", 0))
    if threshold <= 0:
        raise ValueError("human_loop.threshold must be greater than zero.")
    if minimum_corrected < 0 or minimum_corrected > threshold:
        raise ValueError("human_loop.minimum_corrected must be between 0 and threshold.")
    outcomes = list(human_loop.get("eligible_outcomes") or [])
    allowed = {"accepted", "corrected", "redrawn", "rejected"}
    if not outcomes or any(str(item) not in allowed for item in outcomes):
        raise ValueError(
            "human_loop.eligible_outcomes must contain supported feedback outcomes."
        )

    _validate_training_block(config, "baseline_training")
    _validate_training_block(config, "adaptation")

    promotion = dict(config.get("promotion") or {})
    rules = list(promotion.get("rules") or [])
    if not rules:
        raise ValueError("promotion.rules must contain at least one pre-agreed evaluation rule.")
    for index, rule_raw in enumerate(rules):
        if not isinstance(rule_raw, Mapping):
            raise ValueError(f"promotion.rules[{index}] must be a mapping.")
        rule = dict(rule_raw)
        metric = str(rule.get("metric", "") or "").strip()
        direction = str(rule.get("direction", "") or "").strip()
        if not metric:
            raise ValueError(f"promotion.rules[{index}].metric must not be empty.")
        if direction not in {"maximize", "minimize"}:
            raise ValueError(
                f"promotion.rules[{index}].direction must be 'maximize' or 'minimize'."
            )
        float(rule.get("minimum_improvement", 0.0))


def human_loop_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    values = dict(config.get("human_loop") or {})
    outcomes = [
        str(item)
        for item in (
            values.get("eligible_outcomes")
            or ["accepted", "corrected", "rejected", "redrawn"]
        )
    ]
    if "rejected" not in outcomes:
        outcomes.append("rejected")
    return {
        "enabled": bool(values.get("enabled", False)),
        "threshold": int(values.get("threshold", 50)),
        "eligible_outcomes": outcomes,
        "minimum_corrected": int(values.get("minimum_corrected", 1)),
        "manual_promotion": bool(values.get("manual_promotion", True)),
    }


def write_local_config(
    payload: Mapping[str, Any],
    *,
    path: str | Path | None = None,
) -> Path:
    destination = Path(path) if path is not None else DEFAULT_LOCAL_CONFIG
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def update_local_config(
    patch: Mapping[str, Any],
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    destination = Path(path) if path is not None else DEFAULT_LOCAL_CONFIG
    current = _read_yaml(destination)
    merged = _deep_merge(current, patch)
    write_local_config(merged, path=destination)
    return merged

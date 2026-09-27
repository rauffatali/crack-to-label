"""Teammate-facing MIIRAG configuration and dashboard endpoints."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import yaml

from core.miirag import FeedbackOutcome, HumanLoopConfig, HumanLoopService
from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.evaluation import load_evaluation_report
from core.miirag.project_config import (
    DEFAULT_LOCAL_CONFIG,
    available_dataset_profiles,
    resolve_project_config,
    update_local_config,
    write_local_config,
)
from ..session import get_session


router = APIRouter(prefix="/api/miirag", tags=["miirag-project"])
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_YOLO_SEGMENTATION_PRETRAINED = [
    "yolo11n-seg.pt",
    "yolo11s-seg.pt",
    "yolo11m-seg.pt",
    "yolo11l-seg.pt",
    "yolo11x-seg.pt",
]


class ProjectConfigPatch(BaseModel):
    dataset_profile: str | None = None
    dataset_path: str | None = None
    enabled: bool | None = None
    threshold: int | None = Field(default=None, ge=1)
    minimum_corrected: int | None = Field(default=None, ge=0)
    eligible_outcomes: list[FeedbackOutcome] | None = None
    manual_promotion: bool | None = None
    device: str | None = None
    epochs: int | None = Field(default=None, ge=1)
    image_size: int | None = Field(default=None, ge=32)
    batch_size: int | None = Field(default=None, ge=1)
    workers: int | None = Field(default=None, ge=0)
    adaptation_seed: int | None = None
    model_family: str | None = None
    pretrained: str | None = None
    train_fraction: float | None = Field(default=None, gt=0, lt=1)
    validation_fraction: float | None = Field(default=None, gt=0, lt=1)
    test_fraction: float | None = Field(default=None, gt=0, lt=1)
    split_seed: int | None = None
    baseline_epochs: int | None = Field(default=None, ge=1)
    baseline_image_size: int | None = Field(default=None, ge=32)
    baseline_batch_size: int | None = Field(default=None, ge=1)
    baseline_device: str | None = None
    baseline_workers: int | None = Field(default=None, ge=0)
    baseline_seed: int | None = None


def _safe_name(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", str(value or "").strip()).strip("-._")
    if not cleaned:
        raise ValueError("Version identifier must contain at least one safe character.")
    return cleaned[:120]


def _current_service() -> HumanLoopService | None:
    session = get_session()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return None
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _baseline_structure_locked(service: HumanLoopService | None) -> bool:
    """Return whether dataset/split/family identity is established.

    Training hyperparameters and the pretrained checkpoint intentionally remain
    editable after V0 exists so a user can launch an explicit versioned V0
    retraining run. The dataset profile, frozen split and model family remain
    immutable within an established experiment because changing them would alter
    the experiment identity rather than merely retrain its baseline.
    """

    if service is None:
        return False
    try:
        return bool(service.model_registry.versions())
    except (OSError, ValueError):
        return False


def _project_payload() -> dict[str, Any]:
    resolved = resolve_project_config()
    return {
        "resolved": resolved,
        "profiles": available_dataset_profiles(),
        "local_config_path": str(DEFAULT_LOCAL_CONFIG),
        "local_config_exists": DEFAULT_LOCAL_CONFIG.is_file(),
    }


def _raw_local_config() -> dict[str, Any]:
    if not DEFAULT_LOCAL_CONFIG.is_file():
        return {}
    payload = yaml.safe_load(DEFAULT_LOCAL_CONFIG.read_text(encoding="utf-8"))
    return dict(payload) if isinstance(payload, dict) else {}


def _normalised_path(value: str | Path | None) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        path = Path(raw).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        path = Path(raw).expanduser().absolute()
    text = str(path)
    return text.casefold() if os.name == "nt" else text


def _hardware_payload() -> dict[str, Any]:
    """Return lightweight device choices plus safe auto-managed training defaults."""

    cpu_count = max(1, int(os.cpu_count() or 1))
    cpu_workers = 0 if os.name == "nt" else min(4, max(1, cpu_count // 2))
    devices: list[dict[str, Any]] = [
        {
            "value": "cpu",
            "label": f"CPU ({cpu_count} logical cores)",
            "kind": "cpu",
            "memory_gb": None,
        }
    ]
    device_defaults: dict[str, dict[str, int]] = {
        "cpu": {"image_size": 640, "workers": cpu_workers},
    }
    recommended = "cpu"

    try:
        import torch  # type: ignore
    except Exception:
        torch = None

    if torch is not None:
        try:
            if bool(torch.cuda.is_available()):
                for index in range(int(torch.cuda.device_count())):
                    props = torch.cuda.get_device_properties(index)
                    memory_gb = float(props.total_memory) / (1024**3)
                    value = str(index)
                    image_size = 512 if memory_gb < 4 else 640 if memory_gb < 12 else 768
                    devices.append(
                        {
                            "value": value,
                            "label": f"GPU {index}: {props.name} ({memory_gb:.1f} GB)",
                            "kind": "cuda",
                            "memory_gb": round(memory_gb, 2),
                        }
                    )
                    device_defaults[value] = {
                        "image_size": image_size,
                        "workers": 0 if os.name == "nt" else min(4, max(1, cpu_count // 2)),
                    }
                recommended = "0"
            elif bool(getattr(getattr(torch, "backends", None), "mps", None)) and bool(
                torch.backends.mps.is_available()
            ):
                devices.append(
                    {
                        "value": "mps",
                        "label": "Apple GPU (MPS)",
                        "kind": "mps",
                        "memory_gb": None,
                    }
                )
                device_defaults["mps"] = {"image_size": 640, "workers": 0}
                recommended = "mps"
        except Exception:
            pass

    return {
        "devices": devices,
        "recommended_device": recommended,
        "device_defaults": device_defaults,
        "managed_fields": ["image_size", "workers"],
    }


def _model_options() -> dict[str, Any]:
    return {
        "families": [
            {
                "value": "yolo-segmentation",
                "label": "YOLO Segmentation",
                "pretrained": list(_YOLO_SEGMENTATION_PRETRAINED),
            }
        ]
    }


def _workflow_payload(dataset_path: str | Path | None, project: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(project.get("resolved") or {})
    configured = str((resolved.get("dataset") or {}).get("path", "") or "").strip()
    if dataset_path is None:
        return {
            "dataset_bound": False,
            "prepared": False,
            "configured_path_matches_loaded": False,
        }

    dataset = Path(dataset_path)
    workspace = dataset / "output" / "miirag"
    prepared = all(
        path.is_file()
        for path in (
            workspace / "dataset_audit.json",
            workspace / "mask_semantics.json",
            workspace / "v0_yolo_seg" / "data.yaml",
            workspace / "v0_yolo_seg" / "preparation_report.json",
        )
    )
    return {
        "dataset_bound": bool(configured),
        "prepared": prepared,
        "configured_path_matches_loaded": bool(configured)
        and _normalised_path(configured) == _normalised_path(dataset),
    }


@router.get("/project-config")
def get_project_config() -> dict[str, Any]:
    try:
        return _project_payload()
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=500, detail=f"Unable to resolve MIIRAG project config: {exc}") from exc


@router.put("/project-config")
def update_project_config(body: ProjectConfigPatch) -> dict[str, Any]:
    """Persist teammate settings without mutating established data/split identity."""

    service = _current_service()
    structure_locked = _baseline_structure_locked(service)

    patch: dict[str, Any] = {}
    dataset_patch: dict[str, Any] = {}
    human_patch: dict[str, Any] = {}
    adaptation_patch: dict[str, Any] = {}
    baseline_training_patch: dict[str, Any] = {}
    model_patch: dict[str, Any] = {}
    split_patch: dict[str, Any] = {}

    if body.dataset_path is not None:
        dataset_patch["path"] = body.dataset_path.strip()
    if body.dataset_profile is not None and not structure_locked:
        dataset_patch["profile"] = body.dataset_profile.strip()
    if dataset_patch:
        patch["dataset"] = dataset_patch

    for key in ("enabled", "threshold", "minimum_corrected", "manual_promotion"):
        value = getattr(body, key)
        if value is not None:
            human_patch[key] = value
    if body.eligible_outcomes is not None:
        human_patch["eligible_outcomes"] = [item.value for item in body.eligible_outcomes]
    if human_patch:
        patch["human_loop"] = human_patch

    # V1 adaptation settings always remain configurable for the next candidate.
    if body.device is not None:
        adaptation_patch["device"] = body.device.strip()
    for key in ("epochs", "image_size", "batch_size", "workers"):
        value = getattr(body, key)
        if value is not None:
            adaptation_patch[key] = value
    if body.adaptation_seed is not None:
        adaptation_patch["seed"] = body.adaptation_seed
    if adaptation_patch:
        patch["adaptation"] = adaptation_patch

    # V0 training settings also remain configurable. If a baseline already
    # exists these values apply only to a future explicit Retrain V0 operation;
    # historical registry/report metadata is never rewritten.
    if body.baseline_device is not None:
        baseline_training_patch["device"] = body.baseline_device.strip()
    for source, target in (
        (body.baseline_epochs, "epochs"),
        (body.baseline_image_size, "image_size"),
        (body.baseline_batch_size, "batch_size"),
        (body.baseline_workers, "workers"),
        (body.baseline_seed, "seed"),
    ):
        if source is not None:
            baseline_training_patch[target] = source
    if baseline_training_patch:
        patch["baseline_training"] = baseline_training_patch

    # The trainable family is experiment identity and stays fixed once model
    # history exists. The pretrained checkpoint is a retraining choice and may
    # change for a new versioned V0 run within that family.
    if body.model_family is not None and not structure_locked:
        model_patch["family"] = body.model_family.strip()
    if body.pretrained is not None:
        model_patch["pretrained"] = body.pretrained.strip()
    if model_patch:
        patch["model"] = model_patch

    # Frozen split identity cannot change after model history exists.
    if not structure_locked:
        if body.train_fraction is not None:
            split_patch["train_fraction"] = body.train_fraction
        if body.validation_fraction is not None:
            split_patch["validation_fraction"] = body.validation_fraction
        if body.test_fraction is not None:
            split_patch["test_fraction"] = body.test_fraction
        if body.split_seed is not None:
            split_patch["seed"] = body.split_seed
        if split_patch:
            patch["baseline_split"] = split_patch

    old_local = _raw_local_config()
    try:
        update_local_config(patch)
        resolved = resolve_project_config()
    except (OSError, ValueError, FileNotFoundError) as exc:
        try:
            write_local_config(old_local)
        except OSError:
            pass
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if service is not None and human_patch:
        try:
            current = service.load_config().to_dict()
            current.update(human_patch)
            service.save_config(HumanLoopConfig.from_dict(current))
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Project config was saved but live Human Loop settings could not be updated: {exc}",
            ) from exc

    return {
        "resolved": resolved,
        "profiles": available_dataset_profiles(),
        "local_config_path": str(DEFAULT_LOCAL_CONFIG),
        "local_config_exists": True,
    }


def _evaluation_summaries(service: HumanLoopService) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for entry in service.model_registry.versions():
        if entry.status.value not in {"candidate", "active", "superseded", "rejected"}:
            continue
        path = service.root / "evaluations" / f"{_safe_name(entry.version_id)}.json"
        if not path.is_file():
            continue
        try:
            report = load_evaluation_report(path)
        except (OSError, ValueError, KeyError):
            continue
        summaries[entry.version_id] = {
            "baseline_version": report.baseline_version,
            "candidate_version": report.candidate_version,
            "evaluated_at": report.evaluated_at.isoformat(),
            "passed": report.passed,
            "results": [result.to_dict() for result in report.results],
            "report_path": str(path),
        }
    return summaries


def _campaign_config(campaign: Any, service: HumanLoopService) -> HumanLoopConfig:
    """Rebuild the frozen campaign policy used by the authoritative workflow count."""

    current = service.load_config()
    return HumanLoopConfig(
        enabled=True,
        threshold=int(campaign.feedback_target),
        minimum_corrected=int(campaign.minimum_corrected),
        eligible_outcomes=frozenset(FeedbackOutcome(value) for value in campaign.eligible_outcomes),
        manual_promotion=current.manual_promotion,
    )


@router.get("/dashboard")
def get_dashboard() -> dict[str, Any]:
    session = get_session()
    project = _project_payload()
    hardware = _hardware_payload()
    model_options = _model_options()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return {
            "dataset_loaded": False,
            "dataset_path": None,
            "project": project,
            "hardware": hardware,
            "model_options": model_options,
            "workflow": _workflow_payload(None, project),
            "human_loop": None,
            "capabilities": None,
            "models": [],
            "history": [],
            "active_model": None,
            "feedback": None,
            "evaluations": {},
        }

    service = HumanLoopService(Path(dataset_path) / "output" / "miirag")
    versions = service.model_registry.versions()
    active = next((entry for entry in versions if entry.status.value == "active"), None)
    feedback = None
    if active is not None:
        try:
            campaign = ReviewCampaignStore(service.root).active()
            if campaign is not None and campaign.model_version == active.version_id:
                feedback = service.feedback_store.status(
                    active.version_id,
                    _campaign_config(campaign, service),
                    campaign_id=campaign.campaign_id,
                ).to_dict()
            else:
                feedback = service.feedback_status(active.version_id).to_dict()
        except (OSError, ValueError):
            feedback = None

    return {
        "dataset_loaded": True,
        "dataset_path": str(dataset_path),
        "project": project,
        "hardware": hardware,
        "model_options": model_options,
        "workflow": _workflow_payload(dataset_path, project),
        "human_loop": service.load_config().to_dict(),
        "capabilities": service.capabilities(),
        "models": [entry.to_dict() for entry in versions],
        "history": [event.to_dict() for event in service.model_registry.history()],
        "active_model": None if active is None else active.to_dict(),
        "feedback": feedback,
        "evaluations": _evaluation_summaries(service),
    }

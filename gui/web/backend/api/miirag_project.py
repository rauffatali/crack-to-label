"""Teammate-facing MIIRAG configuration and dashboard endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import yaml

from core.miirag import FeedbackOutcome, HumanLoopConfig, HumanLoopService
from core.miirag.project_config import (
    DEFAULT_LOCAL_CONFIG,
    available_dataset_profiles,
    resolve_project_config,
    update_local_config,
    write_local_config,
)
from ..session import get_session


router = APIRouter(prefix="/api/miirag", tags=["miirag-project"])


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


def _current_service() -> HumanLoopService | None:
    session = get_session()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return None
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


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


@router.get("/project-config")
def get_project_config() -> dict[str, Any]:
    """Return resolved shared + machine-local MIIRAG configuration."""

    try:
        return _project_payload()
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=500, detail=f"Unable to resolve MIIRAG project config: {exc}") from exc


@router.put("/project-config")
def update_project_config(body: ProjectConfigPatch) -> dict[str, Any]:
    """Persist common teammate settings without requiring source-code edits."""

    patch: dict[str, Any] = {}
    dataset_patch: dict[str, Any] = {}
    human_patch: dict[str, Any] = {}
    adaptation_patch: dict[str, Any] = {}
    model_patch: dict[str, Any] = {}
    split_patch: dict[str, Any] = {}

    if body.dataset_profile is not None:
        dataset_patch["profile"] = body.dataset_profile.strip()
    if body.dataset_path is not None:
        dataset_patch["path"] = body.dataset_path.strip()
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

    if body.model_family is not None:
        model_patch["family"] = body.model_family.strip()
    if body.pretrained is not None:
        model_patch["pretrained"] = body.pretrained.strip()
    if model_patch:
        patch["model"] = model_patch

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

    service = _current_service()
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


@router.get("/dashboard")
def get_dashboard() -> dict[str, Any]:
    """Return the compact state required by the browser MIIRAG dashboard."""

    session = get_session()
    project = _project_payload()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        return {
            "dataset_loaded": False,
            "dataset_path": None,
            "project": project,
            "human_loop": None,
            "capabilities": None,
            "models": [],
            "history": [],
            "active_model": None,
            "feedback": None,
        }

    service = HumanLoopService(Path(dataset_path) / "output" / "miirag")
    versions = service.model_registry.versions()
    active = next((entry for entry in versions if entry.status.value == "active"), None)
    feedback = None
    if active is not None:
        try:
            feedback = service.feedback_status(active.version_id).to_dict()
        except (OSError, ValueError):
            feedback = None

    return {
        "dataset_loaded": True,
        "dataset_path": str(dataset_path),
        "project": project,
        "human_loop": service.load_config().to_dict(),
        "capabilities": service.capabilities(),
        "models": [entry.to_dict() for entry in versions],
        "history": [event.to_dict() for event in service.model_registry.history()],
        "active_model": None if active is None else active.to_dict(),
        "feedback": feedback,
    }

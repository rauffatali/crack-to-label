"""Load the active MIIRAG checkpoint through Crack-to-Label's existing AI runner.

This module deliberately contains no model implementation.  It resolves the
active dataset-scoped MIIRAG registry entry, validates that the checkpoint is a
managed artifact below the current dataset's ``output/miirag`` workspace, maps
the model lineage back to an existing Crack-to-Label model descriptor, and then
hands the load request to the normal AI API.

Keeping the bridge dataset-scoped is important: an active version in one
annotation dataset must never silently affect another dataset.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.miirag import HumanLoopService, ModelVersionEntry
from ..session import get_session


router = APIRouter(tags=["miirag"])

_YOLO_SEGMENTATION_CHECKPOINT_RE = re.compile(
    r"^(yolo11|yolov8|yolo26)([nsmxl])-seg\.pt$",
    re.IGNORECASE,
)
_MODEL_NAMES = {
    "yolo11": "YOLO11 Segmentation",
    "yolov8": "YOLOv8 Segmentation",
    "yolo26": "YOLO26 Segmentation",
}
_SUPPORTED_FAMILY = "yolo-segmentation"


class ActiveModelLoadPayload(BaseModel):
    """Select the trainable model family whose active version should be loaded."""

    model_family: str = Field(default=_SUPPORTED_FAMILY, min_length=1)


def _normalise_family(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _service_for_current_dataset() -> HumanLoopService:
    session = get_session()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        raise HTTPException(
            status_code=409,
            detail="Load a dataset before loading an active MIIRAG model.",
        )
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _checkpoint_inside_workspace(service: HumanLoopService, entry: ModelVersionEntry) -> Path:
    """Resolve an active checkpoint and reject registry paths outside this dataset."""

    raw = str(entry.checkpoint_path or "").strip()
    if not raw:
        raise ValueError("The active MIIRAG model has no checkpoint path.")

    checkpoint = Path(raw).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = service.root / checkpoint
    checkpoint = checkpoint.resolve(strict=False)
    workspace = service.root.expanduser().resolve(strict=False)

    try:
        checkpoint.relative_to(workspace)
    except ValueError as exc:
        raise ValueError(
            "The active MIIRAG checkpoint is outside the current dataset workspace and will not be loaded."
        ) from exc

    if checkpoint.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("The active MIIRAG checkpoint must be a .pt or .pth file.")
    if not checkpoint.is_file():
        raise ValueError(f"The active MIIRAG checkpoint was not found: {checkpoint}")
    return checkpoint


def _pretrained_lineage_checkpoint(service: HumanLoopService, active: ModelVersionEntry) -> str:
    """Find the original pretrained checkpoint metadata by following parent versions."""

    current = active
    seen: set[str] = set()
    while True:
        if current.version_id in seen:
            raise ValueError("The MIIRAG model registry contains a parent-version cycle.")
        seen.add(current.version_id)

        pretrained = str(current.metadata.get("pretrained_checkpoint", "") or "").strip()
        if pretrained:
            return Path(pretrained).name

        if not current.parent_version:
            break
        try:
            current = service.model_registry.get(current.parent_version)
        except KeyError as exc:
            raise ValueError(
                f"MIIRAG parent model '{current.parent_version}' is missing from the registry."
            ) from exc

    raise ValueError(
        "Unable to determine the Crack-to-Label model descriptor from MIIRAG model lineage metadata."
    )


def _descriptor_from_lineage(pretrained_checkpoint: str) -> tuple[str, str]:
    """Map a supported Ultralytics segmentation checkpoint to app model + size."""

    match = _YOLO_SEGMENTATION_CHECKPOINT_RE.fullmatch(Path(pretrained_checkpoint).name)
    if match is None:
        raise ValueError(
            f"Unsupported MIIRAG pretrained checkpoint lineage '{pretrained_checkpoint}'."
        )
    family_key = match.group(1).lower()
    size = match.group(2).lower()
    return _MODEL_NAMES[family_key], size


def active_model_load_spec(
    service: HumanLoopService,
    model_family: str = _SUPPORTED_FAMILY,
) -> dict[str, Any]:
    """Return the exact AI configuration required to load the active checkpoint."""

    family = _normalise_family(model_family)
    if family != _SUPPORTED_FAMILY:
        raise ValueError(
            f"Active inference loading is currently supported only for '{_SUPPORTED_FAMILY}'."
        )

    active = service.model_registry.active(family)
    if active is None:
        raise ValueError(f"No active MIIRAG model is registered for '{family}'.")

    checkpoint = _checkpoint_inside_workspace(service, active)
    pretrained = _pretrained_lineage_checkpoint(service, active)
    model_name, size = _descriptor_from_lineage(pretrained)

    return {
        "version_id": active.version_id,
        "model_family": family,
        "adapter_id": active.adapter_id,
        "checkpoint_path": str(checkpoint),
        "parent_version": active.parent_version,
        "category": "Instance Segmentation",
        "model": model_name,
        "size": size,
        "weights": "custom",
        "pretrained_lineage": pretrained,
    }


def _start_ai_load(spec: dict[str, Any]):
    """Delegate to the normal AI loader; isolated for lightweight API tests."""

    from ..schemas import AIConfigRequest
    from .ai import set_ai_config

    return set_ai_config(
        AIConfigRequest(
            category=spec["category"],
            model=spec["model"],
            size=spec["size"],
            weights="custom",
            custom_path=spec["checkpoint_path"],
            # Registry entries are locally produced MIIRAG artifacts.  The
            # bridge still applies all server-side source classification and
            # checkpoint-loader policies in set_ai_config().
            trust_acknowledged=True,
        )
    )


@router.get("/models/active/inference")
def get_active_model_inference_spec(
    model_family: str = _SUPPORTED_FAMILY,
) -> dict[str, Any]:
    """Inspect which active MIIRAG checkpoint Crack-to-Label would load."""

    service = _service_for_current_dataset()
    try:
        return active_model_load_spec(service, model_family)
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/models/active/load")
def load_active_model(body: ActiveModelLoadPayload | None = None) -> dict[str, Any]:
    """Start loading the active MIIRAG checkpoint into the existing AI runner."""

    payload = body or ActiveModelLoadPayload()
    service = _service_for_current_dataset()
    try:
        spec = active_model_load_spec(service, payload.model_family)
        started = _start_ai_load(spec)
    except HTTPException:
        raise
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if hasattr(started, "model_dump"):
        load_result = started.model_dump()
    elif isinstance(started, dict):
        load_result = dict(started)
    else:
        load_result = {
            "success": bool(getattr(started, "success", True)),
            "message": str(getattr(started, "message", "Active MIIRAG model load started.")),
            "load_attempt_id": getattr(started, "load_attempt_id", None),
        }

    return {
        "miirag": spec,
        "load": load_result,
    }

"""Load MIIRAG checkpoints through Crack-to-Label's existing AI runner.

The bridge keeps registry state and inference runtime intentionally separate:
active-model loading follows the registry, while candidate preview temporarily
loads a non-active candidate for human inspection without promoting it.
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
    model_family: str = Field(default=_SUPPORTED_FAMILY, min_length=1)


def _normalise_family(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def _service_for_current_dataset() -> HumanLoopService:
    session = get_session()
    dataset_path = getattr(session, "dataset_path", None)
    if dataset_path is None:
        raise HTTPException(status_code=409, detail="Load a dataset before loading a MIIRAG model.")
    return HumanLoopService(Path(dataset_path) / "output" / "miirag")


def _checkpoint_inside_workspace(service: HumanLoopService, entry: ModelVersionEntry) -> Path:
    raw = str(entry.checkpoint_path or "").strip()
    if not raw:
        raise ValueError("The MIIRAG model has no checkpoint path.")
    checkpoint = Path(raw).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = service.root / checkpoint
    checkpoint = checkpoint.resolve(strict=False)
    workspace = service.root.expanduser().resolve(strict=False)
    try:
        checkpoint.relative_to(workspace)
    except ValueError as exc:
        raise ValueError("The MIIRAG checkpoint is outside the current dataset workspace and will not be loaded.") from exc
    if checkpoint.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("The MIIRAG checkpoint must be a .pt or .pth file.")
    if not checkpoint.is_file():
        raise ValueError(f"The MIIRAG checkpoint was not found: {checkpoint}")
    return checkpoint


def _pretrained_lineage_checkpoint(service: HumanLoopService, entry: ModelVersionEntry) -> str:
    current = entry
    seen: set[str] = set()
    while True:
        if current.version_id in seen:
            raise ValueError("The MIIRAG model registry contains a parent-version cycle.")
        seen.add(current.version_id)
        pretrained = str(current.metadata.get("pretrained_checkpoint", "") or "").strip()
        if pretrained:
            return Path(pretrained).name
        # Trainer-adopted models may not carry the old MIIRAG pretrained field.
        model_size = str(current.metadata.get("model_size", "") or "").strip().lower()
        if current.metadata.get("training_owner") == "standalone-trainer" and model_size in {"nano", "small", "medium", "large", "xlarge"}:
            suffix = {"nano": "n", "small": "s", "medium": "m", "large": "l", "xlarge": "x"}[model_size]
            return f"yolo11{suffix}-seg.pt"
        if not current.parent_version:
            break
        try:
            current = service.model_registry.get(current.parent_version)
        except KeyError as exc:
            raise ValueError(f"MIIRAG parent model '{current.parent_version}' is missing from the registry.") from exc
    raise ValueError("Unable to determine the Crack-to-Label model descriptor from MIIRAG model lineage metadata.")


def _descriptor_from_lineage(pretrained_checkpoint: str) -> tuple[str, str]:
    match = _YOLO_SEGMENTATION_CHECKPOINT_RE.fullmatch(Path(pretrained_checkpoint).name)
    if match is None:
        raise ValueError(f"Unsupported MIIRAG pretrained checkpoint lineage '{pretrained_checkpoint}'.")
    family_key = match.group(1).lower()
    return _MODEL_NAMES[family_key], match.group(2).lower()


def model_entry_load_spec(service: HumanLoopService, entry: ModelVersionEntry) -> dict[str, Any]:
    if _normalise_family(entry.model_family) != _SUPPORTED_FAMILY:
        raise ValueError(f"Inference loading is currently supported only for '{_SUPPORTED_FAMILY}'.")
    checkpoint = _checkpoint_inside_workspace(service, entry)
    pretrained = _pretrained_lineage_checkpoint(service, entry)
    model_name, size = _descriptor_from_lineage(pretrained)
    return {
        "version_id": entry.version_id,
        "model_family": _SUPPORTED_FAMILY,
        "adapter_id": entry.adapter_id,
        "checkpoint_path": str(checkpoint),
        "parent_version": entry.parent_version,
        "category": "Instance Segmentation",
        "model": model_name,
        "size": size,
        "weights": "custom",
        "pretrained_lineage": pretrained,
    }


def active_model_load_spec(service: HumanLoopService, model_family: str = _SUPPORTED_FAMILY) -> dict[str, Any]:
    family = _normalise_family(model_family)
    if family != _SUPPORTED_FAMILY:
        raise ValueError(f"Active inference loading is currently supported only for '{_SUPPORTED_FAMILY}'.")
    active = service.model_registry.active(family)
    if active is None:
        raise ValueError(f"No active MIIRAG model is registered for '{family}'.")
    return model_entry_load_spec(service, active)


def _start_ai_load(spec: dict[str, Any]):
    from ..schemas import AIConfigRequest
    from .ai import set_ai_config
    return set_ai_config(
        AIConfigRequest(
            category=spec["category"],
            model=spec["model"],
            size=spec["size"],
            weights="custom",
            custom_path=spec["checkpoint_path"],
            trust_acknowledged=True,
        )
    )


def _load_response(spec: dict[str, Any], started: Any, *, preview: bool) -> dict[str, Any]:
    if hasattr(started, "model_dump"):
        load_result = started.model_dump()
    elif isinstance(started, dict):
        load_result = dict(started)
    else:
        load_result = {
            "success": bool(getattr(started, "success", True)),
            "message": str(getattr(started, "message", "MIIRAG model load started.")),
            "load_attempt_id": getattr(started, "load_attempt_id", None),
        }
    return {"miirag": spec, "load": load_result, "preview": preview}


@router.get("/models/active/inference")
def get_active_model_inference_spec(model_family: str = _SUPPORTED_FAMILY) -> dict[str, Any]:
    service = _service_for_current_dataset()
    try:
        return active_model_load_spec(service, model_family)
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/models/active/load")
def load_active_model(body: ActiveModelLoadPayload | None = None) -> dict[str, Any]:
    payload = body or ActiveModelLoadPayload()
    service = _service_for_current_dataset()
    try:
        spec = active_model_load_spec(service, payload.model_family)
        started = _start_ai_load(spec)
        setattr(get_session(), "miirag_preview_version", None)
    except HTTPException:
        raise
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _load_response(spec, started, preview=False)


@router.post("/models/{version_id}/preview-load")
def preview_model(version_id: str) -> dict[str, Any]:
    """Load a candidate for temporary Annotator review without registry promotion.

    Feedback capture is suspended while preview mode is active. Returning to the
    Human Loop and restoring the active model exits preview mode.
    """
    service = _service_for_current_dataset()
    try:
        entry = service.model_registry.get(version_id)
        status = getattr(entry.status, "value", str(entry.status)).lower()
        if status != "candidate":
            raise ValueError("Only a MIIRAG candidate can be previewed before promotion.")
        spec = model_entry_load_spec(service, entry)
        started = _start_ai_load(spec)
        setattr(get_session(), "miirag_preview_version", entry.version_id)
    except HTTPException:
        raise
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _load_response(spec, started, preview=True)

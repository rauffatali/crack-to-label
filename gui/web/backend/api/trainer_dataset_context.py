"""Trainer-only dataset binding used by Human Loop adaptation handoffs."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from core.io.data_loader import load_image_payload
from ..services.trainer_dataset_context import (
    bind_trainer_dataset,
    clear_trainer_dataset,
    current_trainer_dataset,
)


router = APIRouter(prefix="/api/trainer/dataset-context", tags=["trainer"])


class TrainerDatasetBindRequest(BaseModel):
    path: str = Field(min_length=1)
    handoff_id: str = Field(min_length=1, max_length=160)
    source_dataset_path: str | None = None
    role: str = Field(default="human-loop-feedback", max_length=80)


@router.get("")
def trainer_dataset_context() -> dict:
    context = current_trainer_dataset()
    return {
        "active": context is not None,
        "context": None if context is None else context.to_dict(),
    }


@router.post("")
def bind_trainer_dataset_context(body: TrainerDatasetBindRequest) -> dict:
    try:
        context = bind_trainer_dataset(
            body.path,
            handoff_id=body.handoff_id,
            source_dataset_path=body.source_dataset_path,
            role=body.role,
        )
    except (ValueError, OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"active": True, "context": context.to_dict()}


@router.delete("")
def clear_trainer_dataset_context(handoff_id: str | None = Query(default=None)) -> dict:
    cleared = clear_trainer_dataset(handoff_id=handoff_id)
    return {"active": current_trainer_dataset() is not None, "cleared": cleared}


@router.get("/images/{image_id}/thumbnail")
def trainer_dataset_thumbnail(
    image_id: int,
    size: int = Query(default=256, ge=16, le=2048),
) -> Response:
    """Serve Trainer-context thumbnails without borrowing Annotator image ids."""
    context = current_trainer_dataset()
    if context is None:
        raise HTTPException(status_code=404, detail="No isolated Trainer dataset is active.")
    if image_id < 0 or image_id >= len(context.images):
        raise HTTPException(status_code=404, detail="Trainer image id is out of range.")
    rel_path = context.images[image_id]
    try:
        payload = load_image_payload(str(context.dataset_path), rel_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    image = payload.get("image")
    if image is None:
        raise HTTPException(status_code=404, detail="Trainer image could not be decoded.")
    from PIL import Image

    thumb = image.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    if thumb.mode not in ("RGB", "L"):
        thumb = thumb.convert("RGB")
    buffer = BytesIO()
    thumb.save(buffer, format="JPEG", quality=90, optimize=True)
    return Response(content=buffer.getvalue(), media_type="image/jpeg")

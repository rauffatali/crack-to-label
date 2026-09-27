"""Human Loop-aware Trainer parameter defaults.

A Human Loop candidate should start from the same training resolution as its
active parent so V0/V1 comparisons do not accidentally mix feedback adaptation
with a resolution change. Trainer still owns every training parameter and the
user may override the inherited value before validating the draft.

This router is mounted before the legacy Trainer router and delegates the normal
parameter schema to it. Only the YOLO segmentation image-size default is changed,
and only when an exact durable Human Loop handoff is currently bound to the
isolated Trainer dataset context.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from fastapi import APIRouter

from core.miirag.service import HumanLoopService
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID
from ..schemas import TrainingAdapterParametersResponse
from ..services.trainer_dataset_context import current_trainer_dataset
from . import trainer as legacy_trainer


router = APIRouter(prefix="/api/trainer", tags=["trainer"])
_HANDOFF_RE = re.compile(r"^handoff-[0-9a-f]{12}$")
_CANCELLED_HANDOFF_STATES = frozenset({"cancelled", "cancellation_requested"})


def _resolved(value: str | Path | None) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return Path(raw).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        return Path(raw).expanduser().absolute()


def _same_path(left: str | Path | None, right: str | Path | None) -> bool:
    a = _resolved(left)
    b = _resolved(right)
    if a is None or b is None:
        return False
    return a == b


def _valid_image_size(value: object, field: dict[str, Any]) -> int | None:
    if type(value) is not int:
        return None
    minimum = int(field.get("minimum", 1) or 1)
    maximum = int(field.get("maximum", 2_147_483_647) or 2_147_483_647)
    multiple = int(field.get("multiple_of", 1) or 1)
    if value < minimum or value > maximum or value % multiple:
        return None
    return value


def _parent_image_size(image_field: dict[str, Any]) -> tuple[int, str] | None:
    """Return the exact active parent resolution for the bound Human Loop handoff."""

    context = current_trainer_dataset()
    if context is None or str(context.role or "") != "human-loop-feedback":
        return None
    if context.source_dataset_path is None or not _HANDOFF_RE.fullmatch(context.handoff_id):
        return None

    source = _resolved(context.source_dataset_path)
    training = _resolved(context.dataset_path)
    if source is None or training is None:
        return None
    path = source / "output" / "miirag" / "trainer_handoffs" / f"{context.handoff_id}.json"
    if not path.is_file():
        return None
    try:
        handoff = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(handoff, dict):
        return None
    if str(handoff.get("handoff_id") or "") != context.handoff_id:
        return None
    if str(handoff.get("purpose") or "") != "human-loop-adaptation":
        return None
    if str(handoff.get("status") or "").strip().casefold() in _CANCELLED_HANDOFF_STATES:
        return None
    if str(handoff.get("model_family_id") or "") != "yolo11-segmentation":
        return None
    if not _same_path(handoff.get("source_dataset_path"), source):
        return None
    if not _same_path(handoff.get("training_dataset_path"), training):
        return None

    parent_version = str(handoff.get("parent_version") or "").strip()
    if not parent_version:
        return None
    try:
        service = HumanLoopService(source / "output" / "miirag")
        parent = service.model_registry.get(parent_version)
    except (KeyError, OSError, ValueError):
        return None
    if parent.version_id != parent_version or parent.status.value != "active":
        return None

    metadata = parent.metadata if isinstance(parent.metadata, dict) else {}
    training_parameters = metadata.get("training_parameters")
    if not isinstance(training_parameters, dict):
        return None
    image_size = _valid_image_size(training_parameters.get("image_size"), image_field)
    if image_size is None:
        return None
    return image_size, parent_version


@router.get(
    "/adapters/{adapter_id}/parameters",
    response_model=TrainingAdapterParametersResponse,
)
def trainer_adapter_parameters_with_human_loop_defaults(
    adapter_id: str,
) -> TrainingAdapterParametersResponse:
    """Use the parent resolution as the editable default for Human Loop candidates."""

    response = legacy_trainer.trainer_adapter_parameters(adapter_id)
    if adapter_id != SEGMENTATION_ADAPTER_ID:
        return response

    payload = response.model_dump()
    fields = dict(payload.get("fields") or {})
    image_field = dict(fields.get("image_size") or {})
    inherited = _parent_image_size(image_field)
    if inherited is None:
        return response

    image_size, parent_version = inherited
    image_field["default"] = image_size
    image_field["recommendation"] = (
        f"Inherited from Human Loop parent {parent_version} ({image_size}px) for "
        "resolution-consistent candidate comparison. You may override it deliberately."
    )
    fields["image_size"] = image_field
    payload["fields"] = fields
    return TrainingAdapterParametersResponse.model_validate(payload)

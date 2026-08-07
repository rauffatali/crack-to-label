"""Runtime helpers that connect Crack-to-Label model config to MIIRAG.

Only standard Ultralytics YOLO segmentation models are currently trainable.
YOLO object detectors and YOLO-E/open-vocabulary variants remain available for
inference but are not admitted to the first MIIRAG training adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping

from .adapters import TrainingAdapterRegistry
from .lifecycle import ModelVersionRegistry
from .proposals import AnnotationSnapshot


@dataclass(frozen=True)
class RuntimeModelContext:
    """Trainable model identity resolved from the currently loaded AI config."""

    model_family: str
    model_version: str
    model_name: str
    size: str
    weights: str


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(value: str) -> str:
    return _SLUG_RE.sub("-", str(value or "").strip().lower()).strip("-")


def _checkpoint_identity(value: str | Path | None) -> str | None:
    """Return a stable local identity for comparing loaded/registered checkpoints."""

    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return str(Path(raw).expanduser().resolve(strict=False)).casefold()
    except (OSError, RuntimeError, ValueError):
        return raw.replace("\\", "/").casefold()


def resolve_runtime_model_context(
    ai_config: Mapping[str, Any] | None,
    adapter_registry: TrainingAdapterRegistry,
    model_registry: ModelVersionRegistry,
) -> RuntimeModelContext | None:
    """Return MIIRAG context only for a model family with a training adapter.

    The first supported family is ordinary Ultralytics YOLO segmentation.  The
    explicit category/backend/name checks prevent a YOLO detector or YOLO-E
    prompt model from entering a segmentation fine-tuning pool accidentally.

    Once MIIRAG has an active registered version, predictions are attributed to
    that version only when Crack-to-Label is actually running the same custom
    checkpoint. This prevents feedback from being mislabeled as V0/V1 merely
    because another YOLO segmentation model happens to be loaded.
    """

    config = dict(ai_config or {})
    category = str(config.get("category", "") or "").strip().lower()
    backend = str(config.get("backend", "") or "").strip().lower()
    model_name = str(config.get("model", "") or "").strip()
    model_lower = model_name.lower()

    if category != "instance segmentation":
        return None
    if backend != "ultralytics":
        return None
    if "yolo" not in model_lower or "segmentation" not in model_lower:
        return None
    if "yolo26-e" in model_lower or "yoloe" in model_lower:
        return None

    family = "yolo-segmentation"
    if not adapter_registry.is_supported(family):
        return None

    active = model_registry.active(family)
    if active is not None:
        weights = str(config.get("weights", "") or "").strip().lower()
        loaded_checkpoint = _checkpoint_identity(config.get("custom_path"))
        active_checkpoint = _checkpoint_identity(active.checkpoint_path)
        if weights != "custom" or loaded_checkpoint is None:
            return None
        if active_checkpoint is None or loaded_checkpoint != active_checkpoint:
            return None
        version = active.version_id
    else:
        size = str(config.get("size", "default") or "default")
        weights = str(config.get("weights", "pretrained") or "pretrained")
        if weights == "custom" and str(config.get("custom_path", "") or "").strip():
            custom_name = Path(str(config["custom_path"])).stem
            version = f"{_slug(custom_name) or _slug(model_name)}-v0"
        else:
            version = f"{_slug(model_name)}-{_slug(size) or 'default'}-v0"

    return RuntimeModelContext(
        model_family=family,
        model_version=version,
        model_name=model_name,
        size=str(config.get("size", "default") or "default"),
        weights=str(config.get("weights", "pretrained") or "pretrained"),
    )


def annotation_snapshot_from_state(annotation: Any | None) -> AnnotationSnapshot:
    """Convert an ImageAnnotation-like object into a stable MIIRAG snapshot."""

    if annotation is None:
        return AnnotationSnapshot()
    return AnnotationSnapshot.from_geometry(
        boxes=list(getattr(annotation, "boxes", []) or []),
        box_labels=list(getattr(annotation, "labels", []) or []),
        polygons=list(getattr(annotation, "polygons", []) or []),
        polygon_labels=list(getattr(annotation, "polygon_labels", []) or []),
    )


def annotation_snapshot_from_payload(payload: Mapping[str, Any]) -> AnnotationSnapshot:
    """Convert prediction/save JSON into a MIIRAG annotation snapshot.

    Prediction responses expose one combined ``labels`` list: box labels first,
    followed by polygon labels. Save requests already expose separate box and
    polygon label arrays. This helper accepts both forms.
    """

    boxes = list(payload.get("boxes", []) or [])
    polygons = list(payload.get("polygons", []) or [])
    if "box_labels" in payload or "polygon_labels" in payload:
        box_labels = list(payload.get("box_labels", []) or [])
        polygon_labels = list(payload.get("polygon_labels", []) or [])
    else:
        labels = [str(value or "") for value in list(payload.get("labels", []) or [])]
        box_labels = labels[: len(boxes)]
        polygon_labels = labels[len(boxes) : len(boxes) + len(polygons)]
    return AnnotationSnapshot.from_geometry(
        boxes=boxes,
        box_labels=box_labels,
        polygons=polygons,
        polygon_labels=polygon_labels,
    )

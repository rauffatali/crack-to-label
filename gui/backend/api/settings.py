"""
Settings endpoints.

GET /api/settings          – return current session settings
PUT /api/settings          – update session settings
GET /api/settings/schema   – return a static schema describing all setting fields
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from ..schemas import (
    AISettings,
    MaskSettings,
    SettingFieldSchema,
    SettingsData,
    SettingsGroupSchema,
    SettingsSchemaResponse,
    SuccessResponse,
)
from ..session import get_session

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])

try:
    from core.models.hypes import load_hypes, resolve_hypes_key  # type: ignore

    _HYPES_OK = True
except Exception as _e:  # pragma: no cover
    logger.warning("core.models.hypes import failed: %s", _e)
    _HYPES_OK = False

# ---------------------------------------------------------------------------
# Static schema (mirrors CTk SettingsWindow knowledge)
# ---------------------------------------------------------------------------

_SETTINGS_SCHEMA = SettingsSchemaResponse(
    groups=[
        SettingsGroupSchema(
            group="mask",
            fields=[
                SettingFieldSchema(
                    key="polygon_detail",
                    label="Polygon Detail",
                    type="float",
                    default=0.1,
                    min=0.0,
                    max=10.0,
                    description=(
                        "Controls how closely polygons follow contour edges. "
                        "Higher values preserve more detail (fewer simplifications). "
                        "Maps to approxPolyDP epsilon = detail / 1000 × perimeter."
                    ),
                ),
                SettingFieldSchema(
                    key="polygon_min_area",
                    label="Polygon Min Area (px²)",
                    type="int",
                    default=10,
                    min=0,
                    max=None,
                    description=(
                        "Minimum polygon area in square pixels. "
                        "Polygons smaller than this are discarded during contour extraction."
                    ),
                ),
                SettingFieldSchema(
                    key="use_connected_components",
                    label="Use Connected Components",
                    type="bool",
                    default=False,
                    description=(
                        "When enabled, split disconnected mask regions into separate "
                        "instances before polygon extraction."
                    ),
                ),
                SettingFieldSchema(
                    key="connectivity",
                    label="Connectivity",
                    type="enum",
                    default=8,
                    options=[4, 8, 12, 24, 80],
                    description=(
                        "Pixel connectivity used for connected-component analysis. "
                        "4 = cardinal neighbours only; 8 = includes diagonals."
                    ),
                ),
                SettingFieldSchema(
                    key="min_area_px",
                    label="Min Component Area (px²)",
                    type="int",
                    default=100,
                    min=0,
                    max=None,
                    description=(
                        "Minimum pixel area for a connected component to be kept "
                        "when use_connected_components is enabled."
                    ),
                ),
                SettingFieldSchema(
                    key="gap_closing",
                    label="Gap Closing (px)",
                    type="int",
                    default=2,
                    min=0,
                    max=None,
                    description=(
                        "Morphological closing radius (in pixels) applied to the "
                        "binary mask before contour extraction. "
                        "Helps bridge small gaps in broken contours."
                    ),
                ),
            ],
        ),
        SettingsGroupSchema(
            group="ai",
            fields=[
                SettingFieldSchema(
                    key="min_area",
                    label="Min Detection Area (px²)",
                    type="int",
                    default=500,
                    min=0,
                    max=None,
                    description=(
                        "Minimum bounding-box area (in square pixels) for a "
                        "detection to be kept after inference."
                    ),
                ),
                SettingFieldSchema(
                    key="confidence",
                    label="Confidence Threshold",
                    type="float",
                    default=0.25,
                    min=0.0,
                    max=1.0,
                    description=(
                        "Minimum confidence score for a detection to be included "
                        "in the results. Applied during or after model inference."
                    ),
                ),
                SettingFieldSchema(
                    key="iou_threshold",
                    label="IoU Threshold (NMS)",
                    type="float",
                    default=0.45,
                    min=0.0,
                    max=1.0,
                    description=(
                        "Intersection-over-Union threshold used for Non-Maximum "
                        "Suppression. Higher values allow more overlapping boxes."
                    ),
                ),
            ],
        ),
    ]
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _session_to_settings_data(session) -> SettingsData:
    """Convert the raw session settings dict to a validated SettingsData model."""
    raw: Dict[str, Any] = session.settings or {}
    raw_mask: Dict[str, Any] = raw.get("mask", {})
    raw_ai: Dict[str, Any] = raw.get("ai", {})

    mask = MaskSettings(
        polygon_detail=float(raw_mask.get("polygon_detail", 0.1)),
        polygon_min_area=int(raw_mask.get("polygon_min_area", 10)),
        use_connected_components=bool(raw_mask.get("use_connected_components", False)),
        connectivity=int(raw_mask.get("connectivity", 8)),
        min_area_px=int(raw_mask.get("min_area_px", 100)),
        gap_closing=int(raw_mask.get("gap_closing", 2)),
    )

    ai = AISettings(
        min_area=int(raw_ai.get("min_area", 500)),
        confidence=float(raw_ai.get("confidence", 0.25)),
        iou_threshold=float(raw_ai.get("iou_threshold", 0.45)),
        model_params=dict(raw_ai.get("model_params", {}) or {}),
    )

    return SettingsData(mask=mask, ai=ai)


def _merge_into_session(session, data: SettingsData) -> None:
    """Write a validated SettingsData back into the session settings dict."""
    session.settings["mask"] = {
        "polygon_detail": data.mask.polygon_detail,
        "polygon_min_area": data.mask.polygon_min_area,
        "use_connected_components": data.mask.use_connected_components,
        "connectivity": data.mask.connectivity,
        "min_area_px": data.mask.min_area_px,
        "gap_closing": data.mask.gap_closing,
    }
    session.settings["ai"] = {
        "min_area": data.ai.min_area,
        "confidence": data.ai.confidence,
        "iou_threshold": data.ai.iou_threshold,
        "model_params": data.ai.model_params or {},
    }


# ---------------------------------------------------------------------------
# GET /api/settings
# ---------------------------------------------------------------------------


@router.get("", response_model=SettingsData)
def get_settings() -> SettingsData:
    """Return the current session settings."""
    session = get_session()
    return _session_to_settings_data(session)


# ---------------------------------------------------------------------------
# PUT /api/settings
# ---------------------------------------------------------------------------


@router.put("", response_model=SettingsData)
def update_settings(body: SettingsData) -> SettingsData:
    """
    Update session settings.

    The request body must be a full ``SettingsData`` object (both ``mask``
    and ``ai`` sub-objects).  Any omitted fields revert to their Pydantic
    model defaults.

    Returns the persisted settings (same shape as GET /api/settings).
    """
    session = get_session()
    try:
        with session._lock:
            previous_mask = dict(session.get_mask_settings())
            _merge_into_session(session, body)
            if previous_mask != session.get_mask_settings():
                session.invalidate_class_counts()
    except Exception as exc:
        logger.exception("Failed to update settings")
        raise HTTPException(
            status_code=500, detail=f"Settings update failed: {exc}"
        ) from exc

    return _session_to_settings_data(session)


# ---------------------------------------------------------------------------
# PUT /api/settings/mask  (partial update helper)
# ---------------------------------------------------------------------------


@router.put("/mask", response_model=SuccessResponse)
def update_mask_settings(body: MaskSettings) -> SuccessResponse:
    """Update only the mask-processing settings."""
    session = get_session()
    try:
        with session._lock:
            previous_mask = dict(session.get_mask_settings())
            session.settings["mask"] = {
                "polygon_detail": body.polygon_detail,
                "polygon_min_area": body.polygon_min_area,
                "use_connected_components": body.use_connected_components,
                "connectivity": body.connectivity,
                "min_area_px": body.min_area_px,
                "gap_closing": body.gap_closing,
            }
            if previous_mask != session.get_mask_settings():
                session.invalidate_class_counts()
    except Exception as exc:
        logger.exception("Failed to update mask settings")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SuccessResponse(success=True, message="Mask settings updated.")


# ---------------------------------------------------------------------------
# PUT /api/settings/ai  (partial update helper)
# ---------------------------------------------------------------------------


@router.put("/ai", response_model=SuccessResponse)
def update_ai_settings(body: AISettings) -> SuccessResponse:
    """Update only the AI inference settings."""
    session = get_session()
    try:
        session.settings["ai"] = {
            "min_area": body.min_area,
            "confidence": body.confidence,
            "iou_threshold": body.iou_threshold,
            "model_params": body.model_params or {},
        }
    except Exception as exc:
        logger.exception("Failed to update AI settings")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SuccessResponse(success=True, message="AI settings updated.")


# ---------------------------------------------------------------------------
# GET /api/settings/schema
# ---------------------------------------------------------------------------


@router.get("/schema", response_model=SettingsSchemaResponse)
def settings_schema() -> SettingsSchemaResponse:
    """
    Return a static machine-readable description of every available setting
    field, including its type, default value, and valid range / options.

    This is useful for frontend forms that want to auto-render setting controls
    without hard-coding field names.
    """
    session = get_session()

    # Start from mask schema (static) and build AI schema dynamically
    mask_group = next((g for g in _SETTINGS_SCHEMA.groups if g.group == "mask"), None)
    mask_fields = mask_group.fields if mask_group else []

    model_name = str((session.ai_config or {}).get("model", "") or "").strip()
    ai_fields: List[SettingFieldSchema] = []

    if model_name:
        # Common AI params always present when a model is selected (CTk parity)
        ai_fields.extend(
            [
                SettingFieldSchema(
                    key="min_area",
                    label="Min Detection Area (px²)",
                    type="int",
                    default=session.get_ai_settings().get("min_area", 500),
                    min=0,
                    max=None,
                    description="Minimum bounding-box area (in square pixels) for a detection to be kept.",
                ),
                SettingFieldSchema(
                    key="confidence",
                    label="Confidence Threshold",
                    type="float",
                    default=session.get_ai_settings().get("confidence", 0.25),
                    min=0.0,
                    max=1.0,
                    description="Minimum confidence score for a detection to be included in the results.",
                ),
                SettingFieldSchema(
                    key="iou_threshold",
                    label="IoU Threshold (NMS)",
                    type="float",
                    default=session.get_ai_settings().get("iou_threshold", 0.45),
                    min=0.0,
                    max=1.0,
                    description="Intersection-over-Union threshold used for Non-Maximum Suppression.",
                ),
            ]
        )

        # Per-model hypes params
        if _HYPES_OK:
            try:
                models = load_hypes()
                model_key = resolve_hypes_key(model_name, models)
                params = list(models.get(model_key or model_name, {}).get("params", []))

                if model_name == "Faster R-CNN (Torchvision)":
                    params = [p for p in params if str(p.get("key", "")).strip() != "mask_threshold"]

                for p in params:
                    key = str(p.get("key", "")).strip()
                    if not key:
                        continue
                    # Avoid duplicates with the common AI params rendered above.
                    # Many model hypes define YOLO-style `conf`/`iou` (or similar)
                    # which should map to the shared Settings.ai fields.
                    if key in (
                        "min_area",
                        "confidence",
                        "conf",
                        "threshold",
                        "confidence_threshold",
                        "iou_threshold",
                        "iou",
                    ):
                        continue
                    if p.get("mask_only") and "mask" not in model_name.lower():
                        continue
                    ptype = str(p.get("type", "str")).strip().lower()
                    if ptype not in ("int", "float", "bool", "enum"):
                        # Web schema supports only these; represent other types as string inputs client-side.
                        ptype = "str"

                    # Prefer persisted per-model value; fall back to hypes default.
                    stored = session.get_ai_settings().get("model_params", {}) or {}
                    default_val = stored.get(key, p.get("default"))

                    ai_fields.append(
                        SettingFieldSchema(
                            key=f"model_params.{key}",
                            label=str(p.get("label", key)),
                            type=ptype,
                            default=default_val,
                            min=p.get("min"),
                            max=p.get("max"),
                            options=p.get("options"),
                            description=str(p.get("description", "")).strip() or None,
                        )
                    )
            except Exception as exc:
                logger.warning("Failed to build AI schema from hypes for '%s': %s", model_name, exc)

    return SettingsSchemaResponse(
        groups=[
            SettingsGroupSchema(group="mask", fields=mask_fields),
            SettingsGroupSchema(group="ai", fields=ai_fields),
        ]
    )

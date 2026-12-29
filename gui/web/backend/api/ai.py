"""
AI model configuration, status, prediction and WebSocket endpoints.

HTTP routes (prefix /api/ai):
    GET  /api/ai/categories    - list available model categories
    GET  /api/ai/models        - list models for a category (?category=...)
    GET  /api/ai/config        - current loaded model config or null
    POST /api/ai/config        - start background model load, returns job_id
    GET  /api/ai/status        - loading / loaded state + progress
    POST /api/ai/predict       - run inference on an image

WebSocket routes (no prefix):
    WS   /ws/ai/progress       - stream loading-progress events
"""

from __future__ import annotations

import asyncio
from hashlib import sha256
from io import BytesIO
from dataclasses import replace
import logging
from pathlib import Path
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    UploadFile,
    File,
)

from ..schemas import (
    AICategory,
    InferenceDevices,
    AIConfigRequest,
    AIModelInfo,
    AIRuntimeIdentity,
    AIStatusResponse,
    HFAuthStatusResponse,
    HFAuthValidateRequest,
    HFAuthValidateResponse,
    PredictRequest,
    PredictResponse,
    SuccessResponse,
)
from ..session import get_session
from ..services import inference_devices as devices
from ..services import annotation_feedback as feedback_service
from ..services.annotation_persistence.save_coordination import dataset_export_lock
from core.trainer.annotation_feedback import FeedbackShape, image_bytes, revision
from core.trainer.readiness import dataset_lifecycle_lock
from core.services.huggingface_auth import (
    HFErrorCode,
    HFAuthError,
    classify_hf_exception,
    is_loopback_request,
    persist_hf_token,
    resolve_token,
    validate_token_for_descriptor,
)
from core.services.checkpoint_trust import (
    CHECKPOINT_TRUST_WARNING,
    TRUST_ACK_REQUIRED_CODE,
    checkpoint_requires_trust_acknowledgement,
    classify_checkpoint_loader_policy,
    classify_checkpoint_source,
)
from core.services.restricted_checkpoint import RestrictedCheckpointError
from ..services.custom_model_uploads import (
    UploadPolicyError,
    managed_upload_reference,
    managed_weights_root,
    resolve_managed_upload_reference,
    store_custom_weights,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/ai", tags=["ai"])
ws_router = APIRouter(tags=["ai-ws"])

# ---------------------------------------------------------------------------
# Uploads (custom weights for browser mode)
# ---------------------------------------------------------------------------


@router.post("/weights/upload")
async def upload_custom_weights(file: UploadFile = File(...)) -> dict:
    """Store custom weights transactionally in the browser-managed folder."""
    try:
        root = managed_weights_root(create=True)
        stored = await store_custom_weights(file, root)
    except UploadPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Failed to store custom weights")
        raise HTTPException(
            status_code=500,
            detail="Failed to store the uploaded weights safely.",
        ) from exc
    finally:
        try:
            await file.close()
        except Exception:
            pass

    return {"ok": True, "path": managed_upload_reference(stored.path, root)}

# ---------------------------------------------------------------------------
# Core imports (wrapped so missing optional deps don't crash the server)
# ---------------------------------------------------------------------------

try:
    from core.models.config import (
        AI_MODEL_LIBRARY,
        find_model_descriptor,
        get_category_names,
        get_models_for_category,
        normalize_model_backend_filter,
    )

    _CONFIG_OK = True
except ImportError as _e:
    logger.error("core.models.config import failed: %s", _e)
    _CONFIG_OK = False

try:
    from core.models.registry import create_model_runner

    _REGISTRY_OK = True
except ImportError as _e:
    logger.error("core.models.registry import failed: %s", _e)
    _REGISTRY_OK = False

try:
    from core.models.hypes import load_hypes, resolve_hypes_key

    _HYPES_OK = True
except ImportError as _e:
    logger.warning("core.models.hypes import failed: %s", _e)
    _HYPES_OK = False

try:
    from core.models.sam import SAMPrompt

    _SAM_OK = True
except ImportError as _e:
    logger.warning("core.models.sam import failed: %s", _e)
    _SAM_OK = False
    SAMPrompt = None  # type: ignore[assignment,misc]

try:
    from core.models.prompt import prompt_capabilities, prompt_model_kind

    _PROMPT_OK = True
except ImportError as _e:
    logger.warning("core.models.prompt import failed: %s", _e)
    _PROMPT_OK = False
    prompt_capabilities = None  # type: ignore[assignment,misc]
    prompt_model_kind = None  # type: ignore[assignment,misc]

try:
    from core.models.utils import filter_prediction_by_label

    _MODEL_UTILS_OK = True
except ImportError as _e:
    logger.warning("core.models.utils import failed: %s", _e)
    _MODEL_UTILS_OK = False
    filter_prediction_by_label = None  # type: ignore[assignment,misc]

try:
    from core.services.mask import polygons_from_instance_mask, polygons_from_mask

    _MASK_OK = True
except ImportError as _e:
    logger.error("core.services.mask import failed: %s", _e)
    _MASK_OK = False

try:
    from core.io.data_loader import load_image_payload

    _LOADER_OK = True
except ImportError as _e:
    logger.error("core.io.data_loader import failed: %s", _e)
    _LOADER_OK = False

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_config() -> None:
    if not _CONFIG_OK:
        raise HTTPException(
            status_code=500,
            detail="core.models.config is not importable – check your environment.",
        )


def _require_session():
    return get_session()


def _serialize_polygons(
    polygons: List[List[Any]],
) -> List[List[List[int]]]:
    """Convert raw polygons to API `List[List[List[int]]]` int format."""
    result: List[List[List[int]]] = []
    for poly in polygons:
        pts: List[List[int]] = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([int(pt[0]), int(pt[1])])
        if len(pts) >= 3:
            result.append(pts)
    return result


@dataclass
class _GenericPromptPayload:
    boxes: List[List[int]] = field(default_factory=list)
    box_labels: List[Optional[str]] = field(default_factory=list)
    box_prompt_labels: List[int] = field(default_factory=list)
    positive_points: List[tuple[int, int]] = field(default_factory=list)
    negative_points: List[tuple[int, int]] = field(default_factory=list)
    mask: Optional[np.ndarray] = None
    text_prompt: Optional[str] = None

    def has_inputs(self) -> bool:
        if self.boxes:
            return True
        if self.positive_points or self.negative_points:
            return True
        if self.mask is not None and np.asarray(self.mask).any():
            return True
        if self.text_prompt:
            return True
        return False


def _process_prediction_mask(
    mask_array: Optional[np.ndarray],
    prediction_labels: List[str],
    min_area: int,
    simplify_factor: float,
    strict_classes: bool = False,
) -> tuple[List[List[List[int]]], List[str], Optional[List[int]]]:
    """Convert a model mask (binary/instance) into API polygons + labels."""
    if mask_array is None or not _MASK_OK:
        return [], [], None

    if not isinstance(mask_array, np.ndarray):
        try:
            mask_array = np.asarray(mask_array)
        except Exception:
            return [], [], None

    # Collapse (N,H,W) masks into a single instance mask
    if mask_array.ndim == 3:
        n_channels = mask_array.shape[0]
        if n_channels == 1:
            mask_array = mask_array[0]
        else:
            # Each channel is a separate instance; assign sequential IDs
            instance_mask = np.zeros(mask_array.shape[1:], dtype=np.uint16)
            for i, channel in enumerate(mask_array, start=1):
                fg = channel > 0
                # Later instances win (preserve last-written instance)
                instance_mask[fg] = i
            mask_array = instance_mask

    # Determine mask type
    unique_vals = np.unique(mask_array)
    non_zero_vals = [int(v) for v in unique_vals if v != 0]

    if not non_zero_vals:
        return [], [], []

    polygons_raw: List[Any] = []
    polygon_labels: List[str] = []
    polygon_instance_ids: List[int] = []

    has_sparse_instance_id = 1 < non_zero_vals[0] <= len(prediction_labels)
    if len(non_zero_vals) > 1 or strict_classes or has_sparse_instance_id:
        # Instance mask: multiple non-zero IDs
        try:
            polys, labels_out, instance_ids = polygons_from_instance_mask(
                mask_array=mask_array,
                labels=prediction_labels,
                fallback_label="" if strict_classes else (prediction_labels[0] if prediction_labels else ""),
                min_area=min_area,
                simplify_factor=simplify_factor,
            )
            polygons_raw = polys
            polygon_labels = labels_out
            polygon_instance_ids = [int(v) for v in (instance_ids or [])]
        except Exception as exc:
            logger.warning("polygons_from_instance_mask failed: %s", exc)
    else:
        # Binary / single-class mask
        try:
            polys = polygons_from_mask(
                mask_array=mask_array,
                min_area=min_area,
                simplify_factor=simplify_factor,
            )
            fallback = prediction_labels[0] if prediction_labels else ""
            polygons_raw = polys
            polygon_labels = [fallback] * len(polys)
            polygon_instance_ids = [1] * len(polys)
        except Exception as exc:
            logger.warning("polygons_from_mask failed: %s", exc)

    # Keep polygons/labels/instance-ids aligned when applying any additional
    # area cutoff after simplification.
    if polygons_raw and min_area > 0:
        try:
            kept_polys: List[Any] = []
            kept_labels: List[str] = []
            kept_instance_ids: List[int] = []
            for idx, poly in enumerate(polygons_raw):
                if not isinstance(poly, list) or len(poly) < 3:
                    continue
                area = 0.0
                for p_idx in range(len(poly)):
                    p1 = poly[p_idx]
                    p2 = poly[(p_idx + 1) % len(poly)]
                    area += float(p1[0]) * float(p2[1]) - float(p2[0]) * float(p1[1])
                area = abs(area) * 0.5
                if area < float(min_area):
                    continue
                kept_polys.append(poly)
                kept_labels.append(
                    polygon_labels[idx] if idx < len(polygon_labels) else ""
                )
                kept_instance_ids.append(
                    int(polygon_instance_ids[idx])
                    if idx < len(polygon_instance_ids)
                    else (idx + 1)
                )

            polygons_raw = kept_polys
            polygon_labels = kept_labels
            polygon_instance_ids = kept_instance_ids
        except Exception as exc:
            logger.warning("polygon area filtering failed: %s", exc)

    keep_box_indices = sorted(
        {
            int(mask_id) - 1
            for mask_id in polygon_instance_ids
            if isinstance(mask_id, (int, np.integer)) and int(mask_id) > 0
        }
    )
    return _serialize_polygons(polygons_raw), polygon_labels, keep_box_indices


def _build_sam_prompt(prompt_data) -> Optional[Any]:
    """Convert API `SAMPromptData` to internal prompt payload (or None when empty)."""

    if prompt_data is None:
        return None

    prompt_cls = SAMPrompt or _GenericPromptPayload

    boxes = [list(b) for b in (prompt_data.boxes or [])]
    raw_box_prompt_labels = list(getattr(prompt_data, "box_prompt_labels", None) or [])
    positive_points = [tuple(p) for p in (prompt_data.positive_points or [])]
    negative_points = [tuple(p) for p in (prompt_data.negative_points or [])]
    box_labels: List[Optional[str]] = list(prompt_data.box_labels or [])
    text_prompt = (getattr(prompt_data, "text_prompt", None) or None)
    if isinstance(text_prompt, str):
        text_prompt = text_prompt.strip() or None
    else:
        text_prompt = None

    # Pad box_labels to match boxes length
    while len(box_labels) < len(boxes):
        box_labels.append(None)
    box_labels = box_labels[: len(boxes)]

    # Normalize prompt labels to 0/1 and pad to match boxes length
    box_prompt_labels: List[int] = []
    for idx in range(len(boxes)):
        raw_val = raw_box_prompt_labels[idx] if idx < len(raw_box_prompt_labels) else 1
        try:
            box_prompt_labels.append(1 if int(raw_val) else 0)
        except Exception:
            box_prompt_labels.append(1)

    prompt = prompt_cls(
        boxes=boxes,
        box_labels=box_labels,
        box_prompt_labels=box_prompt_labels,
        positive_points=positive_points,
        negative_points=negative_points,
        text_prompt=text_prompt,
    )

    if not prompt.has_inputs():
        return None

    return prompt


def _rasterize_polygon_mask(points: Any, size_wh: tuple[int, int]) -> Optional[np.ndarray]:
    """Rasterize a polygon into a binary (H,W) uint8 mask (or None if invalid)."""
    try:
        pts = [(int(p[0]), int(p[1])) for p in (points or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
    except Exception:
        return None
    if len(pts) < 3:
        return None

    w, h = int(size_wh[0]), int(size_wh[1])
    if w <= 1 or h <= 1:
        return None

    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None

    img = Image.new("L", (w, h), 0)
    try:
        ImageDraw.Draw(img).polygon(pts, fill=1, outline=1)
    except Exception:
        return None
    return np.asarray(img, dtype=np.uint8)


def _polygon_anchor_point(points: Any, size_wh: tuple[int, int]) -> Optional[tuple[int, int]]:
    """Compute an anchor point to stabilize SAM1/2 mask-only prompts."""
    try:
        pts = [
            (float(p[0]), float(p[1]))
            for p in (points or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
    except Exception:
        return None

    if len(pts) < 3:
        return None

    area2 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx_acc += (x1 + x2) * cross
        cy_acc += (y1 + y2) * cross

    if abs(area2) > 1e-6:
        cx = cx_acc / (3.0 * area2)
        cy = cy_acc / (3.0 * area2)
    else:
        # Degenerate polygon fallback
        cx = sum(x for x, _ in pts) / len(pts)
        cy = sum(y for _, y in pts) / len(pts)

    w, h = int(size_wh[0]), int(size_wh[1])
    if w <= 0 or h <= 0:
        return None
    ix = min(max(int(round(cx)), 0), max(0, w - 1))
    iy = min(max(int(round(cy)), 0), max(0, h - 1))
    return ix, iy


# ---------------------------------------------------------------------------
# Background model-loading thread
# ---------------------------------------------------------------------------


def _auth_descriptor_for_size(descriptor, size: str):
    """Return approved repository metadata for the selected descriptor/size."""
    if getattr(descriptor, "name", "") != "SAM 3":
        return descriptor
    try:
        from core.models.sam import checkpoint_info

        info = checkpoint_info("SAM3", size)
        return replace(
            descriptor,
            repository_id=info.get("repo_id"),
            repository_filename=info.get("filename"),
            repository_revision="main",
            repository_access_url=f"https://huggingface.co/{info.get('repo_id')}",
        )
    except Exception:
        return descriptor


def _local_weights_complete(descriptor, size: str, weights_source: str, custom_path: str) -> bool:
    """Perform a conservative local check for known gated native checkpoints."""
    if weights_source == "custom":
        return bool(custom_path and Path(custom_path).is_file())
    if getattr(descriptor, "name", "") == "SAM 3":
        try:
            from core.models.sam import checkpoint_info
            from core.models.weights import get_weights_dir

            filename = checkpoint_info("SAM3", size).get("filename")
            return bool(filename and (get_weights_dir() / filename).is_file())
        except Exception:
            return False
    if getattr(descriptor, "backend", "") == "hf":
        repository_id = getattr(descriptor, "repository_id", None)
        filename = getattr(descriptor, "repository_filename", None)
        if repository_id and filename:
            try:
                from huggingface_hub import try_to_load_from_cache
                from core.models.weights import get_huggingface_cache_dir

                cached = try_to_load_from_cache(
                    repository_id,
                    filename,
                    cache_dir=str(get_huggingface_cache_dir()),
                    revision=getattr(descriptor, "repository_revision", None),
                )
                return bool(cached)
            except Exception:
                return False
    return False


def _set_safe_load_error(
    session,
    attempt_id: str,
    exc: BaseException,
    previous_config: Optional[Dict] = None,
) -> None:
    if isinstance(exc, (RestrictedCheckpointError, devices.DeviceError)):
        error_code = exc.code
        safe_message = exc.safe_message
    else:
        classified = classify_hf_exception(exc)
        error_code = classified.code.value
        safe_message = classified.safe_message
    with session._lock:
        if session.ai_attempt_id != attempt_id:
            return
        session.ai_loading = False
        session.ai_loading_progress = 0.0
        session.ai_error_code = error_code
        session.ai_loading_message = safe_message
        if isinstance(exc, (RestrictedCheckpointError, devices.DeviceError)):
            session.ai_config = previous_config


def _dispose_runner(runner: Any) -> None:
    """Best-effort cleanup for a runner no longer usable."""
    from models.base import dispose_model_runner

    try:
        dispose_model_runner(runner, logger=logger)
    finally:
        lease = getattr(runner, "_annotation_lease", None)
        if lease is not None:
            try:
                lease.close()
            except Exception:
                logger.exception("Could not release the retired annotation runner's storage lease")


def _stale_prediction_error(message: str) -> HTTPException:
    """Build the stable error envelope used for expected stale predictions."""
    return HTTPException(
        status_code=409,
        detail={"code": "AI_PREDICTION_STALE", "message": message},
    )


def _checkpoint_trust_error() -> HTTPException:
    """Return the stable structured error for missing checkpoint consent."""
    return HTTPException(
        status_code=409,
        detail={
            "code": TRUST_ACK_REQUIRED_CODE,
            "message": CHECKPOINT_TRUST_WARNING,
        },
    )


def _load_model_thread(
    session,
    descriptor,
    weights_source: str,
    custom_path: str,
    config: Dict,
    model_params: Dict,
    attempt_id: str,
    previous_config: Optional[Dict] = None,
) -> None:
    """Load a model runner in a background thread and report progress to session."""
    runner = None
    try:
        with session._lock:
            if not session.is_current_ai_attempt(attempt_id):
                return
            session.set_ai_loading(True, 0.05, "Initialising model runner…")

        if not _REGISTRY_OK:
            raise RuntimeError("core.models.registry is not importable.")

        selected = devices.resolve(descriptor, config.get("requested_device", "auto"))
        runner = create_model_runner(descriptor, device=selected, model_params=model_params or None)
        if runner is None:
            raise RuntimeError(f"No runner available for model '{descriptor.name}'.")
        logger.info(
            "AI runner '%s' resolved runtime device=%s",
            descriptor.name,
            getattr(runner, "device", "unknown"),
        )

        if selected:
            runner.strict_device = True
            devices.verify(runner, selected)
        setattr(runner, "hf_token", resolve_token(session).token)
        with session._lock:
            current = session.is_current_ai_attempt(attempt_id)
            if current:
                session.set_ai_loading(True, 0.20, "Loading model weights…")
        if not current:
            _dispose_runner(runner)
            return
        runner.load_weights(weights_source, custom_path)

        devices.move(runner, selected, runner.ensure_model_device)

        with session._lock:
            current = session.ai_attempt_id == attempt_id
            if current:
                previous = session.set_ai_runner(runner, config)
        if not current:
            _dispose_runner(runner)
            return
        if previous is not None and previous is not runner:
            previous_lock = session.prediction_lock_for(previous)
            with previous_lock:
                _dispose_runner(previous)
                session.discard_prediction_lock(previous, previous_lock)
        # set_ai_runner sets ai_loading=False internally

        logger.info(
            "AI model '%s' (size=%s) loaded successfully on device=%s.",
            descriptor.name,
            config.get("size"),
            getattr(runner, "device", "unknown"),
        )
    except Exception as exc:
        _dispose_runner(runner)
        exc = devices.load_error(exc)
        if isinstance(exc, (RestrictedCheckpointError, devices.DeviceError)):
            error_code = exc.code
        else:
            error_code = classify_hf_exception(exc).code.value
        logger.error(
            "AI model loading failed code=%s type=%s",
            error_code,
            type(exc).__name__,
        )
        _set_safe_load_error(session, attempt_id, exc, previous_config)


# ---------------------------------------------------------------------------
# GET /api/ai/categories
# ---------------------------------------------------------------------------


@router.get("/devices", response_model=InferenceDevices)
def inference_devices() -> InferenceDevices:
    available = devices.available_devices()
    return InferenceDevices(available=available, cuda_name=devices.cuda_name() if "cuda" in available else None)


@router.get("/categories", response_model=List[AICategory])
def ai_categories(
    backend_filter: str = Query("all", description="Catalog backend filter"),
) -> List[AICategory]:
    """List AI model categories (available=True when models are configured)."""
    _require_config()

    backend_filter = normalize_model_backend_filter(backend_filter)
    categories: List[AICategory] = []
    for name in get_category_names():
        models = get_models_for_category(name, backend_filter=backend_filter)
        categories.append(AICategory(name=name, available=len(models) > 0))
    return categories


# ---------------------------------------------------------------------------
# GET /api/ai/models
# ---------------------------------------------------------------------------


@router.get("/models", response_model=List[AIModelInfo])
def ai_models(
    category: str = Query(..., description="Model category name"),
    backend_filter: str = Query("all", description="Catalog backend filter"),
) -> List[AIModelInfo]:
    """List model descriptors for a category."""
    _require_config()

    backend_filter = normalize_model_backend_filter(backend_filter)
    descriptors = get_models_for_category(category, backend_filter=backend_filter)
    if not descriptors:
        raise HTTPException(
            status_code=404,
            detail=f"No models found for category '{category}'.",
        )

    result: List[AIModelInfo] = []
    for d in descriptors:
        result.append(
            AIModelInfo(
                name=d.name,
                provider=d.provider or "",
                description=d.description or "",
                source=d.source,
                source_label=d.source_label or "",
                backend=d.backend or "native",
                runner_key=d.runner_key or "",
                sizes=list(d.available_sizes),
                default_size=d.default_size,
                size_labels=dict(d.size_labels or {}),
                checkpoint_ids=dict(d.checkpoint_ids or {}),
                supported_devices=list(d.supported_devices or []),
                explicit_devices=devices.supported(d),
                gated=bool(getattr(d, "gated", False)),
                auth_provider=getattr(d, "auth_provider", None),
                repository_id=getattr(d, "repository_id", None),
                repository_revision=getattr(d, "repository_revision", None),
                repository_filename=getattr(d, "repository_filename", None),
                repository_access_url=getattr(d, "repository_access_url", None),
                repository_ids=dict(getattr(d, "repository_ids", {}) or {}),
                repository_filenames=dict(getattr(d, "repository_filenames", {}) or {}),
            )
        )
    return result


# ---------------------------------------------------------------------------
# Hugging Face authentication
# ---------------------------------------------------------------------------


@router.get("/auth/status", response_model=HFAuthStatusResponse)
def hf_auth_status() -> HFAuthStatusResponse:
    session = _require_session()
    resolution = resolve_token(session)
    with session._lock:
        validation = session.hf_token_validation
        account = session.hf_account
        persistence = session.hf_persistence_confirmed
    return HFAuthStatusResponse(
        configured=resolution.configured,
        source=resolution.source,
        validation=validation,
        account=account,
        persistence_confirmed=persistence,
    )


@router.post("/auth/validate", response_model=HFAuthValidateResponse)
def hf_auth_validate(
    body: HFAuthValidateRequest,
    request: Request,
) -> HFAuthValidateResponse:
    if not is_loopback_request(request):
        raise HTTPException(
            status_code=403,
            detail="Hugging Face token submission is available only from the local application.",
        )
    _require_config()
    session = _require_session()
    category = body.category or ""
    descriptor = None
    if category:
        descriptor = find_model_descriptor(category, body.model_id)
    else:
        for candidate_category in get_category_names():
            descriptor = find_model_descriptor(candidate_category, body.model_id)
            if descriptor is not None:
                category = candidate_category
                break
    if descriptor is None:
        raise HTTPException(status_code=404, detail="The selected model is not available.")
    if body.load_attempt_id and not session.is_current_ai_attempt(body.load_attempt_id):
        return HFAuthValidateResponse(
            valid=False,
            code=HFErrorCode.STALE_LOAD_ATTEMPT.value,
            message="That model-load request is no longer active.",
            load_attempt_id=body.load_attempt_id,
        )

    selected_descriptor = _auth_descriptor_for_size(descriptor, body.size or descriptor.default_size)
    try:
        result = validate_token_for_descriptor(body.token, selected_descriptor)
        session.set_hf_session(body.token, source="session", account=result.account)
        try:
            persist_hf_token(body.token)
            session.set_hf_persistence_confirmed(True)
        except HFAuthError as exc:
            # The validated token remains available for this process/session.
            logger.error("Hugging Face token persistence failed code=%s", exc.code.value)
            return HFAuthValidateResponse(
                valid=True,
                code=exc.code.value,
                message=exc.safe_message,
                account=result.account,
                repository_id=result.repository_id,
                repository_access=result.repository_access,
                persistence_confirmed=False,
                load_attempt_id=body.load_attempt_id,
            )
        return HFAuthValidateResponse(
            valid=True,
            code="ok",
            message="Token and repository access validated. The model can be retried.",
            account=result.account,
            repository_id=result.repository_id,
            repository_access=result.repository_access,
            persistence_confirmed=True,
            load_attempt_id=body.load_attempt_id,
        )
    except HFAuthError as exc:
        with session._lock:
            session.hf_token_validation = "invalid"
        logger.info("Hugging Face validation failed code=%s", exc.code.value)
        return HFAuthValidateResponse(
            valid=False,
            code=exc.code.value,
            message=exc.safe_message,
            load_attempt_id=body.load_attempt_id,
        )


@router.delete("/auth/session", response_model=HFAuthStatusResponse)
def hf_auth_clear() -> HFAuthStatusResponse:
    session = _require_session()
    session.clear_hf_session()
    return hf_auth_status()


# ---------------------------------------------------------------------------
# GET /api/ai/config
# ---------------------------------------------------------------------------


@router.get("/config")
def ai_config() -> dict:
    """Return the currently loaded model configuration, or ``null`` if none."""
    session = _require_session()
    with session._lock:
        config = session.ai_config
    return {"config": config}


# ---------------------------------------------------------------------------
# POST /api/ai/config
# ---------------------------------------------------------------------------


@router.post("/config", response_model=SuccessResponse)
def set_ai_config(body: AIConfigRequest) -> SuccessResponse:
    """Validate config and start background model loading."""
    _require_config()
    if not _REGISTRY_OK:
        raise HTTPException(
            status_code=500,
            detail="core.models.registry is not importable – cannot create runners.",
        )

    # Validate config
    descriptor = find_model_descriptor(body.category, body.model)
    if descriptor is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{body.model}' not found in category '{body.category}'.",
        )

    if body.size not in descriptor.available_sizes:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Size '{body.size}' is not available for '{body.model}'. "
                f"Valid sizes: {list(descriptor.available_sizes)}"
            ),
        )

    if body.weights == "custom" and not body.custom_path:
        raise HTTPException(
            status_code=422,
            detail="custom_path is required when weights='custom'.",
        )

    source_type = classify_checkpoint_source(
        weights=body.weights,
        custom_path=body.custom_path,
        descriptor=descriptor,
    )
    loader_policy = classify_checkpoint_loader_policy(descriptor)

    model_params: Dict[str, Any] = {}
    if _HYPES_OK:
        try:
            hypes = load_hypes()
            hypes_key = resolve_hypes_key(body.model, hypes)
            if hypes_key:
                for param in hypes.get(hypes_key, {}).get("params", []):
                    key = str(param.get("key", "")).strip()
                    default = param.get("default")
                    if key and key not in model_params and default is not None:
                        model_params[key] = default
        except Exception as exc:
            logger.warning("Failed to load hypes for model '%s': %s", body.model, exc)

    session = _require_session()
    ai_settings = session.get_ai_settings()
    is_sam_family = "sam" in str(descriptor.name or "").lower()
    if not is_sam_family:
        confidence = ai_settings.get("confidence", 0.25)
        iou_thr = ai_settings.get("iou_threshold", 0.45)
        model_params.setdefault("conf", confidence)
        model_params.setdefault("iou", iou_thr)
        # RF-DETR / DETR-style runners use `threshold` (or `confidence`) rather than YOLO's `conf`.
        name_lc = str(descriptor.name or "").lower()
        if (
            "detr" in name_lc
            or "mask2former instance" in name_lc
            or "oneformer instance" in name_lc
        ):
            model_params.setdefault("threshold", confidence)
    try:
        stored_mp = (ai_settings.get("model_params", {}) or {}) if isinstance(ai_settings, dict) else {}
        for k, v in dict(stored_mp).items():
            if k and v is not None and k not in ("size", "conf", "iou"):
                model_params[k] = v
    except Exception:
        pass

    # Determine weights_source/custom_path for load_weights
    if body.weights == "custom" and body.custom_path:
        weights_source = "custom"
        try:
            managed_path = (resolve_managed_upload_reference(
                body.custom_path, managed_weights_root()
            ) if body.custom_path.strip().startswith("managed:") else None)
        except UploadPolicyError as exc:
            raise HTTPException(
                status_code=exc.status_code, detail=exc.message
            ) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Managed checkpoint storage is unavailable.") from exc
        custom_path = str(managed_path) if managed_path is not None else body.custom_path
    else:
        weights_source = body.size
        custom_path = ""

    # Source classification is authoritative on the server.  A descriptive
    # client value may be supplied, but it cannot weaken or bypass policy.
    if body.source_type and body.source_type != source_type.value:
        logger.info("Ignoring mismatched client checkpoint source classification")
    if (
        checkpoint_requires_trust_acknowledgement(source_type, body.custom_path)
        and not body.trust_acknowledged
    ):
        raise _checkpoint_trust_error()

    try:
        devices.resolve(descriptor, body.device)
    except devices.DeviceError as error:
        raise HTTPException(409, detail={"code": error.code, "message": error.safe_message}) from error

    config: Dict = {
        "requested_device": body.device,
        "category": body.category,
        "model": body.model,
        "provider": descriptor.provider,
        "backend": descriptor.backend,
        "source": descriptor.source,
        "size": body.size,
        "weights": body.weights,
        "custom_path": body.custom_path,
        "source_type": source_type.value,
        "trust_acknowledged": bool(body.trust_acknowledged),
        "checkpoint_load_policy": loader_policy.value,
        "gated": bool(getattr(descriptor, "gated", False)),
        "repository_id": getattr(_auth_descriptor_for_size(descriptor, body.size), "repository_id", None),
    }

    from ..services.annotation_loading import LOAD_SLOT

    if not LOAD_SLOT.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "annotation_load_busy"})
    launched = False
    attempt_id = None
    try:
        with session._lock:
            if body.load_attempt_id and session.ai_attempt_id != body.load_attempt_id:
                raise HTTPException(status_code=409, detail="That model-load request is no longer active.")
            previous_config = session.ai_active_config
            if previous_config is None and session.ai_runner is not None:
                previous_config = session.ai_config
            attempt_id = session.begin_ai_attempt(config)
        token_resolution = resolve_token(session)
        if (
            bool(getattr(descriptor, "gated", False))
            and body.weights != "custom"
            and not _local_weights_complete(descriptor, body.size, weights_source, custom_path)
            and not token_resolution.configured
        ):
            with session._lock:
                if session.ai_attempt_id == attempt_id:
                    session.ai_loading = False
                    session.ai_loading_progress = 0.0
                    session.ai_error_code = HFErrorCode.MISSING_TOKEN.value
                    session.ai_loading_message = "A Hugging Face access token is required for this model."
            return SuccessResponse(
                success=True, message="Authentication is required before downloading this model.",
                load_attempt_id=attempt_id,
            )

        def load():
            try:
                _load_model_thread(session, descriptor, weights_source, custom_path, config, model_params,
                                   attempt_id, previous_config)
            finally:
                LOAD_SLOT.release()

        threading.Thread(target=load, daemon=True, name=f"ai-loader-{body.model}-{body.size}").start()
        launched = True
    except Exception as error:
        if attempt_id:
            _set_safe_load_error(session, attempt_id, error, previous_config)
        raise
    finally:
        if not launched:
            LOAD_SLOT.release()

    return SuccessResponse(
        success=True,
        message=(
            f"Loading '{body.model}' ({body.size}) in background. "
            "Poll GET /api/ai/status for progress."
        ),
        load_attempt_id=attempt_id,
    )


# ---------------------------------------------------------------------------
# GET /api/ai/status
# ---------------------------------------------------------------------------


def _runtime_identity(config, generation, device=None):
    if not config or not config.get("model"):
        return None
    return AIRuntimeIdentity(
        display_name=config.get("display_name"), source_type=config.get("source_type"),
        source_label=config.get("source_label"), role=config.get("checkpoint_role"),
        destination_scope=config.get("destination_scope"), dataset_generation=config.get("dataset_generation"),
        selection_mode=config.get("selection_mode"),
        model=config["model"], scale=config.get("size"), family=config.get("model_family"),
        task=config.get("model_task") or config.get("category"), version_id=config.get("model_version_id"),
        checkpoint_sha256=config.get("checkpoint_sha256"), project_scope=config.get("model_lake_scope"),
        preview=bool(config.get("model_lake_preview")), generation=generation,
        device=devices.kind(device), requested_device=config.get("requested_device"),
    )


def _status(session):
    with session._lock:
        loaded = session.ai_runner is not None
        loading = session.ai_loading
        progress = session.ai_loading_progress
        message = session.ai_loading_message
        error_code = session.ai_error_code
        attempt_id = session.ai_attempt_id
        config = session.ai_active_config
        if not config and loaded and not loading and not error_code:
            config = session.ai_config
        loaded_model = (_runtime_identity(config, session.ai_loaded_generation,
                                         getattr(session.ai_runner, "device", None)) if loaded else None)
        requested = (session.ai_requested_config or session.ai_config) if loading or error_code else None
        requested_model = _runtime_identity(requested, attempt_id, (requested or {}).get("requested_device"))

    identity = loaded_model if loaded else requested_model
    model_label = (identity.display_name or f"{identity.model} ({identity.scale})") if identity else None

    caps = {
        "prompt_family": "none",
        "supports_prompt": False,
        "supports_box_prompt": False,
        "supports_text_prompt": False,
        "supports_point_prompt": False,
        "supports_mask_prompt": False,
        "supports_interactive_prompt": False,
    }
    if config and _PROMPT_OK and prompt_capabilities is not None:
        try:
            caps = {
                **caps,
                **dict(prompt_capabilities(config) or {}),
            }
        except Exception:
            pass

    return AIStatusResponse(
        loaded=loaded,
        loading=loading,
        model=model_label if (loaded or loading) else None,
        loaded_model=loaded_model,
        requested_model=requested_model,
        progress=progress,
        message=message,
        prompt_family=str(caps.get("prompt_family", "none")),
        supports_prompt=bool(caps.get("supports_prompt", False)),
        supports_box_prompt=bool(caps.get("supports_box_prompt", False)),
        supports_text_prompt=bool(caps.get("supports_text_prompt", False)),
        supports_point_prompt=bool(caps.get("supports_point_prompt", False)),
        supports_mask_prompt=bool(caps.get("supports_mask_prompt", False)),
        supports_interactive_prompt=bool(caps.get("supports_interactive_prompt", False)),
        error_code=error_code,
        load_attempt_id=attempt_id,
        auth_required=error_code in {
            HFErrorCode.MISSING_TOKEN.value,
            HFErrorCode.INVALID_TOKEN.value,
            HFErrorCode.REPOSITORY_ACCESS_REQUIRED.value,
            HFErrorCode.REPOSITORY_ACCESS_PENDING.value,
            HFErrorCode.REPOSITORY_ACCESS_DENIED.value,
            HFErrorCode.REPOSITORY_TERMS_REQUIRED.value,
        },
    )


@router.get("/status", response_model=AIStatusResponse)
def ai_status() -> AIStatusResponse:
    return _status(_require_session())


# ---------------------------------------------------------------------------
# POST /api/ai/predict
# ---------------------------------------------------------------------------


@router.post("/predict", response_model=PredictResponse)
def ai_predict(body: PredictRequest) -> PredictResponse:
    """
    Run AI inference on the specified image.

    If a ``prompt`` is supplied, the runner's ``prompt_predict()`` is called
    when the loaded model supports prompt-guided inference (for example SAM or
    YOLO26-E).
    Otherwise, ``predict()`` is called for fully-automatic detection.

    The response includes:
    • ``boxes``   - detected bounding boxes ``[[x1,y1,x2,y2], ...]``
    • ``labels``  - class label per box
    • ``scores``  - confidence score per box (empty list if unavailable)
    • ``polygons`` - instance polygons extracted from any mask output
    """
    if not _LOADER_OK:
        raise HTTPException(
            status_code=500,
            detail="core.io.data_loader is not importable.",
        )

    session = _require_session()
    automatic_capture = body.detect_context is not None
    capture = body.capture_proposals or automatic_capture
    feedback_warning = None

    def capture_unavailable():
        return "Detection completed. AI feedback could not be recorded for this image."

    # Check runner is ready
    with session._lock:
        runner = session.ai_runner
        loading = session.ai_loading
        attempt_id = session.ai_attempt_id
        active_config = session.ai_active_config
        proposal_labels = list(session.labels or []) if capture else []
        cfg = dict(session.ai_active_config or (session.ai_config if not loading else None) or {})
        if cfg.get("registered_classes") and not session._runner_classes_current():
            raise HTTPException(409, detail={"code": "annotation_class_mapping_changed"})
        generation = session.ai_loaded_generation
        dataset = session.dataset_path
        images = session.images

    if runner is None:
        if loading:
            raise HTTPException(
                status_code=503,
                detail="Model is still loading – please wait.",
            )
        raise HTTPException(
            status_code=400,
            detail="No AI model is loaded. POST /api/ai/config first.",
        )

    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    image_id = body.image_id
    if image_id < 0 or image_id >= len(images):
        raise HTTPException(
            status_code=404, detail=f"Image id {image_id} is out of range."
        )

    rel_path = images[image_id]

    # Decode the same bytes whose digest identifies a captured proposal.
    encoded = None
    try:
        if capture:
            from PIL import Image, ImageOps

            try:
                if not active_config or not generation or body.interactive:
                    raise feedback_service.conflict("Reload a model to generate reviewable proposals.")
                root = Path(dataset)
                with dataset_export_lock(str(root)), dataset_lifecycle_lock(root), session._lock:
                    if session.dataset_path != dataset or session.images is not images:
                        raise _stale_prediction_error("The project changed. Reload the image.")
                    feedback_service.require_distinct_output(root, rel_path, images)
                    journal, image_sha, raw_identity = feedback_service.load(root, rel_path, proposal_labels)
                    captured_revision = revision(journal, image_sha, raw_identity, proposal_labels)
                    if not automatic_capture and body.proposal_revision != captured_revision:
                        raise feedback_service.conflict("The image or annotations changed. Refresh proposal review.")
                    encoded = image_bytes(root, rel_path)
                with Image.open(BytesIO(encoded)) as original:
                    payload = {"image": ImageOps.exif_transpose(original)}
            except (HTTPException, OSError, ValueError):
                if not automatic_capture:
                    raise
                if session.dataset_path != dataset or session.images is not images:
                    raise _stale_prediction_error("The project changed. Reload the image.")
                capture = False
                encoded = None
                feedback_warning = capture_unavailable()
        if not capture:
            payload = load_image_payload(str(dataset), rel_path)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("load_image_payload failed for '%s'", rel_path)
        raise HTTPException(
            status_code=500, detail=f"Could not load image: {exc}"
        ) from exc

    pil_image = payload.get("image")
    if pil_image is None:
        raise HTTPException(status_code=500, detail="Image could not be decoded.")

    # Read inference settings from session
    ai_settings = session.get_ai_settings()
    mask_settings = session.get_mask_settings()

    min_area: int = int(ai_settings.get("min_area", 500))
    polygon_detail: float = float(mask_settings.get("polygon_detail", 0.1))
    simplify_factor: float = max(0.0, polygon_detail / 1000.0)

    # Read model id early so prompt restrictions can use it reliably.
    model_lc = str(cfg.get("model", "") or "").lower()
    if _PROMPT_OK and prompt_model_kind is not None:
        try:
            prompt_kind = str(prompt_model_kind(cfg))
        except Exception:
            prompt_kind = "none"
    else:
        prompt_kind = "sam" if "sam" in model_lc else "none"
    is_sam_family = prompt_kind == "sam"
    is_yoloe_family = prompt_kind == "yoloe"
    is_clipseg_family = prompt_kind == "clipseg"
    is_seggpt_family = prompt_kind == "seggpt"
    is_promptable_family = prompt_kind in {"sam", "yoloe", "clipseg", "seggpt"}
    is_sam3 = is_sam_family and (("sam 3" in model_lc) or ("sam3" in model_lc))
    supports_interactive_refinement = is_sam_family and not is_sam3
    label_filter = ""
    if body.prompt is not None and not is_promptable_family:
        try:
            raw_text = getattr(body.prompt, "text_prompt", None)
            if isinstance(raw_text, str):
                label_filter = raw_text.strip()
        except Exception:
            label_filter = ""

    def apply_runtime_thresholds():
        # Apply settings under the lock that guards the runner's prediction.
        try:
            confidence = float(ai_settings.get("confidence", 0.25))
            iou_thr = float(ai_settings.get("iou_threshold", 0.45))

            mp = getattr(runner, "model_params", None)
            if isinstance(mp, dict) and not cfg.get("operational_settings"):
                stored_mp = (ai_settings.get("model_params", {}) or {}) if isinstance(ai_settings, dict) else {}
                for key, value in dict(stored_mp).items():
                    if key and value is not None and key not in ("size",):
                        mp[key] = value

                if any(key in model_lc for key in ("yolos", "d-fine", "dfine", "deim")):
                    mp["conf"] = confidence
                    mp["threshold"] = confidence
                elif "mask2former instance" in model_lc or "oneformer instance" in model_lc:
                    mp["threshold"] = confidence
                # YOLO-family (Ultralytics)
                elif "yolo" in model_lc:
                    mp["conf"] = confidence
                    mp["iou"] = iou_thr
                # DETR-family (Roboflow RF-DETR / DETR-style)
                if "detr" in model_lc:
                    mp["threshold"] = confidence
                    # Some versions use `confidence` instead
                    mp["confidence"] = confidence
        except Exception:
            pass

    # Build prompt(s) for prompt-capable models (SAM / YOLO26-E).
    prompt_payload = None
    prompt_payloads: List[Any] = []
    if body.prompt is not None and is_promptable_family:
        prompt_payload = _build_sam_prompt(body.prompt)
        mask_polygons: List[Any] = []
        try:
            many = getattr(body.prompt, "mask_polygons", None)
            if isinstance(many, list):
                mask_polygons.extend([poly for poly in many if poly])
        except Exception:
            pass
        try:
            single = getattr(body.prompt, "mask_polygon", None)
            if single:
                mask_polygons.append(single)
        except Exception:
            pass

        if is_yoloe_family:
            if mask_polygons:
                raise HTTPException(
                    status_code=400,
                    detail="YOLO26-E does not support mask prompts. Use text and/or box prompts.",
                )
            if prompt_payload is not None:
                if prompt_payload.positive_points or prompt_payload.negative_points:
                    raise HTTPException(
                        status_code=400,
                        detail="YOLO26-E does not support point prompts. Use text and/or box prompts.",
                    )
                prompt_payload.positive_points = []
                prompt_payload.negative_points = []
                prompt_payload.mask = None
                prompt_payload.box_prompt_labels = []
                if prompt_payload.has_inputs():
                    has_supported_inputs = bool(prompt_payload.text_prompt or prompt_payload.boxes)
                    if has_supported_inputs:
                        prompt_payloads.append(prompt_payload)

        elif is_clipseg_family:
            if mask_polygons:
                raise HTTPException(
                    status_code=400,
                    detail="CLIPSeg does not support mask prompts. Use a text prompt.",
                )
            if prompt_payload is not None:
                if prompt_payload.boxes:
                    raise HTTPException(
                        status_code=400,
                        detail="CLIPSeg does not support box prompts. Use a text prompt.",
                    )
                if prompt_payload.positive_points or prompt_payload.negative_points:
                    raise HTTPException(
                        status_code=400,
                        detail="CLIPSeg does not support point prompts. Use a text prompt.",
                    )
                if not prompt_payload.text_prompt:
                    raise HTTPException(
                        status_code=400,
                        detail="CLIPSeg requires a text prompt.",
                    )
                prompt_payload.boxes = []
                prompt_payload.box_labels = []
                prompt_payload.box_prompt_labels = []
                prompt_payload.positive_points = []
                prompt_payload.negative_points = []
                prompt_payload.mask = None
                prompt_payloads.append(prompt_payload)

        elif is_seggpt_family:
            if prompt_payload is not None:
                if prompt_payload.boxes:
                    raise HTTPException(
                        status_code=400,
                        detail="SegGPT does not support box prompts in this app. Use a mask prompt.",
                    )
                if prompt_payload.positive_points or prompt_payload.negative_points:
                    raise HTTPException(
                        status_code=400,
                        detail="SegGPT does not support point prompts in this app. Use a mask prompt.",
                    )
                if prompt_payload.text_prompt:
                    raise HTTPException(
                        status_code=400,
                        detail="SegGPT does not support text prompts. Use a mask prompt.",
                    )
            if not mask_polygons:
                raise HTTPException(
                    status_code=400,
                    detail="SegGPT requires a selected polygon mask prompt.",
                )
            if _SAM_OK and SAMPrompt is not None:
                prompt_cls = SAMPrompt
            else:
                prompt_cls = _GenericPromptPayload
            for poly in mask_polygons:
                mask_arr = _rasterize_polygon_mask(poly, pil_image.size)
                if mask_arr is None:
                    continue
                prompt_payloads.append(prompt_cls(mask=mask_arr))
            if not prompt_payloads:
                raise HTTPException(
                    status_code=400,
                    detail="Mask prompt polygon is invalid or empty. Select a valid polygon and try again.",
                )

        elif mask_polygons:
            if is_sam3:
                raise HTTPException(
                    status_code=400,
                    detail="SAM 3 does not support mask prompts. Use boxes, points, or text.",
                )

            if prompt_payload is None and _SAM_OK and SAMPrompt is not None:
                prompt_payload = SAMPrompt()

            if prompt_payload is not None and _SAM_OK and SAMPrompt is not None:
                for poly in mask_polygons:
                    mask_arr = _rasterize_polygon_mask(poly, pil_image.size)
                    if mask_arr is None:
                        continue

                    positive_points = list(prompt_payload.positive_points or [])
                    negative_points = list(prompt_payload.negative_points or [])
                    if (
                        not (prompt_payload.boxes or [])
                        and not positive_points
                        and not negative_points
                    ):
                        # SAM1/2 mask-only prompts can drift; add a foreground anchor
                        anchor = _polygon_anchor_point(poly, pil_image.size)
                        if anchor is not None:
                            positive_points.append(anchor)

                    prompt_payloads.append(
                        SAMPrompt(
                            boxes=list(prompt_payload.boxes or []),
                            box_labels=list(prompt_payload.box_labels or []),
                            box_prompt_labels=list(prompt_payload.box_prompt_labels or []),
                            positive_points=positive_points,
                            negative_points=negative_points,
                            text_prompt=prompt_payload.text_prompt,
                            mask=mask_arr,
                        )
                    )

                # If all mask polygons were invalid, keep non-mask prompt inputs if present
                if not prompt_payloads and prompt_payload.has_inputs():
                    prompt_payloads.append(prompt_payload)
                elif not prompt_payloads:
                    raise HTTPException(
                        status_code=400,
                        detail="Mask prompt polygon is invalid or empty. Select a valid polygon and try again.",
                    )
        elif prompt_payload is not None:
            # SAM1/2 do not support text-only prompts
            if is_sam_family and not is_sam3 and prompt_payload.text_prompt:
                has_geometric_prompt = bool(
                    prompt_payload.boxes
                    or prompt_payload.positive_points
                    or prompt_payload.negative_points
                    or prompt_payload.mask is not None
                )
                if not has_geometric_prompt:
                    raise HTTPException(
                        status_code=400,
                        detail="SAM v1/v2 do not support text-only prompts. Use boxes, points, or mask prompts.",
                    )
                # CTk parity: ignore text for SAM v1/v2 even when other prompts exist
                prompt_payload.text_prompt = None
            prompt_payloads.append(prompt_payload)

    # Run inference
    predictions: List[Any] = []
    provenance = None
    inference_parameters = []

    def predict_on_device(operation, *args):
        nonlocal provenance
        expected = cfg.get("resolved_device") or cfg.get("requested_device")
        apply_runtime_thresholds()
        operation_settings = None
        if capture:
            parameters = cfg.get("operational_settings") or getattr(runner, "model_params", None) or {}
            operation_settings = {
                "operation": operation.__name__,
                "numeric_parameters": {key: value for key, value in parameters.items()
                                       if isinstance(value, (int, float, bool)) and np.isfinite(value)},
            }
        try:
            devices.verify(runner, expected)
            prediction = operation(pil_image, *args)
            devices.verify(runner, expected, weights=True)
        except devices.DeviceError as error:
            raise HTTPException(409, detail={"code": error.code, "message": error.safe_message}) from error
        if operation_settings is not None:
            inference_parameters.append(operation_settings)
        provenance = _runtime_identity(cfg, generation, getattr(runner, "device", None))
        return prediction

    cycle_id = None
    if automatic_capture and capture and cfg.get("model_lake_scope"):
        from ..services.human_loop import capture_cycle
        try:
            cycle_id = capture_cycle(cfg)
        except (OSError, ValueError, RuntimeError):
            logger.warning("Human Loop context could not be verified for Detect.", exc_info=True)

    prediction_lock = session.prediction_lock_for(runner)
    if not session.is_current_runner(runner, attempt_id):
        raise _stale_prediction_error("Prediction request is stale; reload the active model.")
    # Cache key for prompt inference (includes mtime to invalidate on change).
    try:
        _img_mtime = int((session.dataset_path / rel_path).stat().st_mtime)
    except Exception:
        _img_mtime = 0
    image_revision = sha256(encoded).hexdigest() if encoded is not None else _img_mtime
    prompt_image_key = f"{dataset}|{rel_path}|{pil_image.size}|{image_revision}"
    interactive = bool(getattr(body, "interactive", False))
    logger.info(
        "Running inference with model=%s device=%s prompts=%d",
        cfg.get("model", "unknown"),
        getattr(runner, "device", "unknown"),
        len(prompt_payloads),
    )
    try:
        if prompt_payloads:
            mark = getattr(runner, "mark_prompt_image", None)
            for prompt_item in prompt_payloads:
                if callable(mark):
                    try:
                        # Only allow interactive refinement when there's no user-provided mask
                        has_user_mask = getattr(prompt_item, "mask", None) is not None
                        mark(
                            prompt_image_key,
                            interactive=supports_interactive_refinement and interactive and not has_user_mask,
                        )
                    except Exception:
                        pass
                with prediction_lock:
                    if not session.is_current_runner(runner, attempt_id):
                        raise _stale_prediction_error("Prediction request is stale; reload the active model.")
                    predictions.append(predict_on_device(runner.prompt_predict, prompt_item))
        else:
            with prediction_lock:
                if not session.is_current_runner(runner, attempt_id):
                    raise _stale_prediction_error("Prediction request is stale; reload the active model.")
                predictions.append(predict_on_device(runner.predict))
            if label_filter and _MODEL_UTILS_OK and filter_prediction_by_label is not None:
                filtered = filter_prediction_by_label(predictions[-1], label_filter)
                if filtered is None:
                    predictions[-1].boxes = []
                    predictions[-1].labels = []
                    predictions[-1].scores = []
                    predictions[-1].mask = None
                else:
                    predictions[-1] = filtered
    except NotImplementedError as exc:
        logger.exception("Selected model does not implement the requested prediction mode")
        if prompt_payloads and is_promptable_family:
            raise HTTPException(
                status_code=500,
                detail=f"Prompt prediction failed: {exc}",
            ) from exc
        try:
            with prediction_lock:
                if not session.is_current_runner(runner, attempt_id):
                    raise _stale_prediction_error("Prediction request is stale; reload the active model.")
                predictions = [predict_on_device(runner.predict)]
            if label_filter and _MODEL_UTILS_OK and filter_prediction_by_label is not None:
                filtered = filter_prediction_by_label(predictions[-1], label_filter)
                if filtered is None:
                    predictions[-1].boxes = []
                    predictions[-1].labels = []
                    predictions[-1].scores = []
                    predictions[-1].mask = None
                else:
                    predictions[-1] = filtered
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("runner.predict failed")
            raise HTTPException(
                status_code=500, detail=f"Inference failed: {exc}"
            ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference raised an exception")
        sam3_oom_code = getattr(exc, "code", None)
        if sam3_oom_code in {
            "SAM_IMAGE_ENCODING_OOM",
            "SAM_PROMPT_GROUNDING_OOM",
            "SAM_FORWARD_GROUNDING_OOM",
            "SAM_MASK_RESIZE_OOM",
            "SAM_RESULT_TRANSFER_OOM",
        }:
            raise HTTPException(
                status_code=507,
                detail={
                    "code": sam3_oom_code,
                    "message": str(exc),
                },
            ) from exc
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    if not session.is_current_runner(runner, attempt_id):
        raise _stale_prediction_error("Prediction result is stale; discard and retry.")

    # Process results
    boxes: List[List[float]] = []
    box_labels: List[str] = []
    scores: List[float] = []
    polygons: List[List[List[int]]] = []
    polygon_labels: List[str] = []
    proposal_scores: List[float | None] = []

    for prediction in predictions:
        pred_boxes: List[List[float]] = [[float(v) for v in b] for b in (prediction.boxes or [])]
        pred_labels: List[str] = list(prediction.labels or [])
        raw_scores = list(prediction.scores or [])
        pred_scores: List[float] = []
        measured_scores: List[float | None] = []
        for raw_score in raw_scores:
            try:
                score_value = float(raw_score)
            except (TypeError, ValueError):
                score_value = float("nan")
            measured_scores.append(score_value if np.isfinite(score_value) else None)
            pred_scores.append(score_value if np.isfinite(score_value) else 1.0)

        while len(pred_labels) < len(pred_boxes):
            pred_labels.append("")
        pred_labels = pred_labels[: len(pred_boxes)]

        while len(pred_scores) < len(pred_boxes):
            pred_scores.append(1.0)
        pred_scores = pred_scores[: len(pred_boxes)]
        measured_scores = (measured_scores + [None] * len(pred_boxes))[:len(pred_boxes)]

        if prediction.mask is not None:
            (
                pred_polygons,
                pred_polygon_labels,
                keep_box_indices,
            ) = _process_prediction_mask(
                mask_array=prediction.mask,
                prediction_labels=pred_labels,
                min_area=min_area,
                simplify_factor=simplify_factor,
                strict_classes=capture or automatic_capture,
            )
            if keep_box_indices is not None and pred_boxes:
                keep_set = {int(i) for i in keep_box_indices if int(i) >= 0}
                if keep_set:
                    kept_boxes: List[List[float]] = []
                    kept_labels: List[str] = []
                    kept_scores: List[float] = []
                    kept_measured: List[float | None] = []
                    for i, box in enumerate(pred_boxes):
                        if i not in keep_set:
                            continue
                        kept_boxes.append(box)
                        kept_labels.append(pred_labels[i] if i < len(pred_labels) else "")
                        kept_scores.append(pred_scores[i])
                        kept_measured.append(measured_scores[i])
                    pred_boxes = kept_boxes
                    pred_labels = kept_labels
                    pred_scores = kept_scores
                    measured_scores = kept_measured
                else:
                    pred_boxes = []
                    pred_labels = []
                    pred_scores = []
                    measured_scores = []
            polygons.extend(pred_polygons)
            polygon_labels.extend(pred_polygon_labels)

        boxes.extend(pred_boxes)
        box_labels.extend(pred_labels)
        scores.extend(pred_scores)
        proposal_scores.extend(measured_scores)

    if automatic_capture:
        valid = [index for index, box in enumerate(boxes)
                 if len(box) == 4 and all(np.isfinite(box)) and box[0] != box[2] and box[1] != box[3]]
        valid_polygons = []
        for index, polygon in enumerate(polygons):
            try:
                FeedbackShape(kind="polygon", label=polygon_labels[index], geometry=polygon)
            except ValueError:
                continue
            valid_polygons.append(index)
        if len(valid) != len(boxes) or len(valid_polygons) != len(polygons):
            encoded = None
            feedback_warning = "Detection omitted invalid shapes. Valid geometry is available without AI feedback."
        boxes = [boxes[index] for index in valid]
        box_labels = [box_labels[index] for index in valid]
        scores = [scores[index] for index in valid]
        polygons = [polygons[index] for index in valid_polygons]
        polygon_labels = [polygon_labels[index] for index in valid_polygons]
    labels = box_labels + polygon_labels

    if not session.is_current_runner(runner, attempt_id):
        raise _stale_prediction_error("Prediction result is stale.")
    proposal_ids = []
    batch_id = None
    if encoded is not None and provenance is not None:
        try:
            shapes = [
                (FeedbackShape(kind="box", label=label, geometry=box), score)
                for box, label, score in zip(boxes, box_labels, proposal_scores, strict=True)
            ] + [
                (FeedbackShape(kind="polygon", label=label, geometry=polygon), None)
                for polygon, label in zip(polygons, polygon_labels, strict=True)
            ]
        except (ValueError, TypeError) as exc:
            if not automatic_capture:
                raise feedback_service.invalid("The runner returned invalid proposal geometry.") from exc
            shapes = None
            feedback_warning = capture_unavailable()
        runtime = {
            "runner": provenance.model_dump(mode="json"),
            "implementation": type(runner).__module__ + "." + type(runner).__qualname__,
            "provider": cfg.get("provider"),
            "backend": cfg.get("backend"),
            "weights_selection": cfg.get("weights"),
            "prompt": body.prompt.model_dump(mode="json") if body.prompt else None,
            "operations": inference_parameters,
            "min_area": min_area,
            "polygon_detail": polygon_detail,
            "image_size": list(pil_image.size),
            "candidate_labels": labels,
        }
        if cycle_id:
            runtime["human_loop_cycle"] = cycle_id
        try:
            with dataset_export_lock(str(root)), dataset_lifecycle_lock(root), session._lock:
                if (session.dataset_path != dataset or session.images is not images
                        or list(session.labels or []) != proposal_labels
                        or not session.is_current_runner(runner, attempt_id)):
                    raise _stale_prediction_error("The project, class map or loaded runner changed. Retry.")
                if shapes is not None:
                    with feedback_service.journal_lock(root, rel_path):
                        if automatic_capture:
                            proposal_ids, batch_id = feedback_service.add_detection(
                                root, rel_path, proposal_labels, encoded, shapes, runtime, captured_revision, body.detect_context,
                            )
                        else:
                            proposal_ids = feedback_service.add_proposals(
                                root, rel_path, proposal_labels, encoded, shapes, runtime, captured_revision,
                            )
        except (HTTPException, OSError, ValueError) as exc:
            if not automatic_capture:
                if isinstance(exc, HTTPException):
                    raise
                raise feedback_service.conflict("Proposals could not be saved for this image. Refresh and retry.") from exc
            if session.dataset_path != dataset or session.images is not images or not session.is_current_runner(runner, attempt_id):
                raise _stale_prediction_error("The project or loaded runner changed. Retry.") from exc
            feedback_warning = capture_unavailable()
    return PredictResponse(
        proposal_ids=proposal_ids,
        feedback_batch_id=batch_id,
        feedback_warning=feedback_warning,
        provenance=provenance,
        boxes=boxes,
        labels=labels,
        scores=scores,
        polygons=polygons,
    )


# ---------------------------------------------------------------------------
# WebSocket: /ws/ai/progress
# ---------------------------------------------------------------------------


@ws_router.websocket("/ws/ai/progress")
async def ws_ai_progress(websocket: WebSocket) -> None:
    """
    Stream AI model-loading progress to the client as JSON messages.

    Each message has the shape::

        {
            "loaded":   bool,
            "loading":  bool,
            "progress": float,   // 0.0 - 1.0
            "message":  str,
            "model":    str | null
        }

    The connection is closed by the server once loading completes (or fails).
    The client may also close the connection at any time.
    """
    await websocket.accept()
    try:
        while True:
            status = _status(get_session())
            await websocket.send_json(status.model_dump(mode="json"))
            if not status.loading:
                break

            await asyncio.sleep(0.25)

    except WebSocketDisconnect:
        logger.debug("/ws/ai/progress: client disconnected")
    except Exception as exc:
        logger.warning("/ws/ai/progress: unexpected error: %s", exc)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass

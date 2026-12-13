"""
Image listing, content, thumbnail and mask endpoints.
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Response

from ..schemas import ImageInfo, ImageMetadata, SuccessResponse
from ..session import get_session
from ..services.annotation_review import review_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/images", tags=["images"])

# ---------------------------------------------------------------------------
# Core imports
# ---------------------------------------------------------------------------

try:
    from core.io.data_loader import (
        find_source_annotation_files,
        load_image_payload,
        load_images,
    )

    _LOADER_OK = True
except ImportError as _e:
    logger.error("core.io.data_loader import failed: %s", _e)
    _LOADER_OK = False

try:
    from core.services.mask import (
        add_mask_labels_rgba,
        build_label_color_map,
        boxes_to_overlay_rgba,
        load_and_binarize_mask,
        mask_to_overlay_rgba,
        polygons_to_overlay_mask_image,
    )

    _MASK_OK = True
except ImportError as _e:
    logger.error("core.services.mask import failed: %s", _e)
    _MASK_OK = False

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_loader() -> None:
    if not _LOADER_OK:
        raise HTTPException(
            status_code=500,
            detail="core.io.data_loader is not importable – check environment.",
        )


def _require_session():
    session = get_session()
    if not session.is_loaded():
        raise HTTPException(status_code=400, detail="No dataset loaded.")
    return session


def _get_rel_path(session, image_id: int) -> str:
    """Resolve and validate an image_id → relative path string."""
    if image_id < 0 or image_id >= len(session.images):
        raise HTTPException(
            status_code=404, detail=f"Image id {image_id} is out of range."
        )
    return session.images[image_id]


def _pil_to_jpeg_bytes(img) -> bytes:
    """Convert a PIL image to JPEG bytes (RGB, quality 90)."""
    from PIL import Image

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue()


def _pil_to_png_bytes(img) -> bytes:
    """Convert a PIL image to PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _parse_size(size_str: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse a `WxH` string (e.g. `1024x768`) into `(width, height)`."""
    if not size_str:
        return None
    size_str = size_str.strip().lower()
    for sep in ("x", ",", " "):
        if sep in size_str:
            parts = size_str.split(sep, 1)
            try:
                w, h = int(parts[0]), int(parts[1])
                if w > 0 and h > 0:
                    return (w, h)
            except ValueError:
                pass
    return None


def _load_payload(session, rel_path: str) -> dict:
    """Load a single image payload (404 on missing)."""
    _check_loader()
    try:
        return load_image_payload(str(session.dataset_path), rel_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("load_image_payload failed for '%s'", rel_path)
        raise HTTPException(
            status_code=500, detail=f"Could not load image '{rel_path}': {exc}"
        ) from exc


def _annotation_sidecar_paths(rel_path: str, dataset_path: str) -> List[Path]:
    """Return sidecar annotation/mask files resolved for the given image rel path."""
    sidecars: List[Path] = []
    try:
        ann_files = find_source_annotation_files(rel_path, dataset_path)
    except Exception:
        ann_files = {}

    for value in ann_files.values():
        candidate = None
        if isinstance(value, (list, tuple)) and value:
            candidate = value[0]
        elif isinstance(value, str):
            candidate = value

        if not candidate:
            continue
        p = Path(str(candidate))
        if p.is_file():
            sidecars.append(p)

    # Preserve order while removing duplicates.
    out: List[Path] = []
    seen = set()
    for p in sidecars:
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# GET /api/images
# ---------------------------------------------------------------------------


@router.get("", response_model=List[ImageInfo])
def list_images() -> List[ImageInfo]:
    """Return the list of all images in the loaded dataset."""
    session = _require_session()
    return [
        ImageInfo(
            id=idx,
            filename=os.path.basename(rel),
            rel_path=rel,
        )
        for idx, rel in enumerate(session.images)
    ]


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}
# ---------------------------------------------------------------------------


@router.get("/{image_id}", response_model=ImageMetadata)
def image_metadata(image_id: int) -> ImageMetadata:
    """Return image metadata (dimensions + sidecar/mask presence)."""
    return _image_metadata(_require_session(), image_id)


def _review_image_geometry(session, image_id: int):
    """Read the EXIF-corrected display frame without decoding pixels or masks."""
    from PIL import Image
    from core.io.image import get_exif_orientation

    rel_path = _get_rel_path(session, image_id)
    try:
        with Image.open(session.dataset_path / rel_path) as raw:
            raw_size = raw.size
            orientation = int(get_exif_orientation(raw) or 1)
            width, height = raw_size[::-1] if orientation in (5, 6, 7, 8) else raw_size
            return width, height, orientation, raw_size
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image is no longer available.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not read review image.") from exc


def _image_metadata(session, image_id: int, *, geometry=None) -> ImageMetadata:
    rel_path = _get_rel_path(session, image_id)
    if geometry is None:
        payload = _load_payload(session, rel_path)
        img = payload["image"]
        width, height = img.size if img else (0, 0)
        has_mask = payload.get("mask") is not None
    else:
        width, height = geometry[:2]
        has_mask = False
    ann_files = find_source_annotation_files(rel_path, str(session.dataset_path))

    has_mask = has_mask or "IMAGE_MASK" in ann_files
    has_box_source = any(
        key in ann_files for key in ("YOLO_BBOX", "VOC", "COCO")
    )
    has_polygon_source = any(
        key in ann_files for key in ("YOLO_SEG", "VOC_SEG", "COCO_SEG", "IMAGE_MASK")
    )

    return ImageMetadata(
        id=image_id,
        filename=os.path.basename(rel_path),
        rel_path=rel_path,
        width=width,
        height=height,
        has_mask=has_mask,
        has_box_source=has_box_source,
        has_polygon_source=has_polygon_source,
    )


@router.delete("/{image_id}", response_model=SuccessResponse)
def delete_image(image_id: int) -> SuccessResponse:
    """Delete one image and its sidecar annotation/mask files, then refresh image index."""
    session = _require_session()
    rel_path = _get_rel_path(session, image_id)

    if session.dataset_path is None:
        raise HTTPException(status_code=400, detail="No dataset loaded.")

    dataset_path = Path(session.dataset_path)
    image_path = dataset_path / rel_path
    sidecars = _annotation_sidecar_paths(rel_path, str(dataset_path))

    deleted_files = 0
    failed_paths: List[str] = []

    # Delete sidecars first, then image.
    for path in [*sidecars, image_path]:
        try:
            path.unlink()
            deleted_files += 1
        except FileNotFoundError:
            continue
        except Exception:
            failed_paths.append(str(path))

    if failed_paths:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete: {', '.join(failed_paths)}",
        )

    try:
        session.images = load_images(str(dataset_path))
    except Exception as exc:
        logger.exception("load_images failed after delete for '%s'", rel_path)
        raise HTTPException(status_code=500, detail=f"Failed to refresh dataset index: {exc}") from exc

    abs_image_path = str(image_path)
    if session.app_state is not None and hasattr(session.app_state, "annotations"):
        try:
            session.app_state.annotations.pop(abs_image_path, None)
        except Exception:
            pass

    session.invalidate_class_counts()

    return SuccessResponse(
        success=True,
        message=f"Deleted image and related files ({deleted_files} file(s) removed).",
    )


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}/content
# ---------------------------------------------------------------------------


@router.get("/{image_id}/content")
def image_content(image_id: int) -> Response:
    """Stream the raw image as JPEG (EXIF already corrected in loader)."""
    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    payload = _load_payload(session, rel_path)

    img = payload.get("image")
    if img is None:
        raise HTTPException(status_code=404, detail="Image could not be decoded.")

    return Response(content=_pil_to_jpeg_bytes(img), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}/thumbnail
# ---------------------------------------------------------------------------


@router.get("/{image_id}/thumbnail")
def image_thumbnail(
    image_id: int,
    size: int = Query(
        default=256, ge=16, le=2048, description="Max edge length in pixels"
    ),
) -> Response:
    """Return a square-fit JPEG thumbnail (largest edge = size)."""
    return _thumbnail(_require_session(), image_id, size)


@router.get("/{image_id}/review-thumbnail")
def review_thumbnail(image_id: int, token: str, size: int = Query(640, ge=16, le=2048)) -> Response:
    with review_image(_require_session(), image_id, token) as snapshot:
        path = snapshot.dataset_path / _get_rel_path(snapshot, image_id)
        try:
            data = snapshot.review_reads.thumbnails.read(
                path, ("jpeg", size), lambda: _review_thumbnail_bytes(path, size)
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Image is no longer available.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Could not decode review thumbnail.") from exc
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _review_thumbnail_bytes(path: Path, size: int) -> bytes:
    """Same EXIF transform and JPEG quality as the editor, without mask I/O."""
    from PIL import Image
    from core.io.image import exif_transpose

    with Image.open(path) as raw:
        img = exif_transpose(raw)
        # Decode at original resolution, preserving existing thumbnail quality.
        img.load()
        img.thumbnail((size, size), Image.Resampling.LANCZOS)
        return _pil_to_jpeg_bytes(img)


def _thumbnail(session, image_id: int, size: int) -> Response:
    from PIL import Image

    rel_path = _get_rel_path(session, image_id)
    payload = _load_payload(session, rel_path)

    img = payload.get("image")
    if img is None:
        raise HTTPException(status_code=404, detail="Image could not be decoded.")

    # thumbnail() modifies in-place and keeps aspect ratio
    thumb = img.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)

    return Response(content=_pil_to_jpeg_bytes(thumb), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}/mask
# ---------------------------------------------------------------------------


@router.get("/{image_id}/mask")
def image_mask(
    image_id: int,
    labels: bool = Query(
        default=False,
        description="Draw class labels on top of the overlay.",
    ),
    size: Optional[str] = Query(
        default=None,
        description="Desired display size as WxH (e.g. '1024x768'). Defaults to original image size.",
    ),
) -> Response:
    """Return an RGBA PNG mask overlay (optional `?size=WxH`; 404 if no mask)."""
    if not _MASK_OK:
        raise HTTPException(
            status_code=500, detail="core.services.mask is not importable."
        )

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    payload = _load_payload(session, rel_path)
    from .annotations import _source_label_map

    mask_img = payload.get("mask")
    if mask_img is None:
        ann_files = find_source_annotation_files(rel_path, str(session.dataset_path))
        mask_path = ann_files.get("IMAGE_MASK", (None,))[0]
        if mask_path:
            source_img = payload.get("image")
            target_size = source_img.size if source_img is not None else None
            orientation = int(payload.get("orientation", 1) or 1)
            raw_size = payload.get("raw_size")
            try:
                mask_img = load_and_binarize_mask(
                    mask_path,
                    orientation=orientation,
                    target_size=target_size,
                    raw_size=raw_size,
                    corrected_image=source_img,
                    image_path=str(session.dataset_path / rel_path),
                    dataset_root=str(session.dataset_path),
                )
            except Exception:
                mask_img = None

    if mask_img is None:
        try:
            from .annotations import _load_polygons_from_annotation_files

            ann_files = find_source_annotation_files(rel_path, str(session.dataset_path))
            class_labels = _source_label_map(session)
            source_img = payload.get("image")
            if source_img is not None:
                image_width, image_height = source_img.size
            else:
                image_width, image_height = (0, 0)
            raw = payload.get("raw_size")
            raw_size = tuple(raw) if isinstance(raw, (list, tuple)) and len(raw) >= 2 else None
            polygons, polygon_labels = _load_polygons_from_annotation_files(
                ann_files,
                rel_path,
                class_labels,
                dataset_path=str(session.dataset_path),
                image_width=image_width,
                image_height=image_height,
                image_orientation=int(payload.get("orientation", 1) or 1),
                image_raw_size=raw_size,
                mask_only=False,
                corrected_image=source_img,
            )
            if polygons and image_width > 0 and image_height > 0:
                mask_img = polygons_to_overlay_mask_image(
                    polygons,
                    (image_width, image_height),
                    polygon_labels=polygon_labels,
                    class_labels=class_labels,
                )
        except Exception:
            mask_img = None

    if mask_img is None:
        raise HTTPException(
            status_code=404,
            detail=f"No mask file found for image '{os.path.basename(rel_path)}'.",
        )

    # Determine display size
    source_img = payload.get("image")
    if source_img is not None:
        default_size: Tuple[int, int] = source_img.size  # (width, height)
    else:
        default_size = mask_img.size

    display_size = _parse_size(size) or default_size

    # Build colour map from current session labels
    class_labels = _source_label_map(session)
    try:
        color_map = build_label_color_map(class_labels, alpha=140)
    except Exception as exc:
        logger.warning("build_label_color_map failed: %s – using defaults", exc)
        color_map = None

    # Produce RGBA overlay
    try:
        overlay = mask_to_overlay_rgba(mask_img, display_size, color_map=color_map)
    except Exception as exc:
        logger.exception("mask_to_overlay_rgba failed")
        raise HTTPException(
            status_code=500, detail=f"Mask colourisation failed: {exc}"
        ) from exc

    if overlay is not None and labels:
        try:
            overlay = add_mask_labels_rgba(
                overlay,
                mask_img,
                display_size,
                class_labels=class_labels,
            )
        except Exception:
            pass

    if overlay is None:
        raise HTTPException(
            status_code=500, detail="Mask colourisation produced no output."
        )

    return Response(content=_pil_to_png_bytes(overlay), media_type="image/png")


# ---------------------------------------------------------------------------
# GET /api/images/{image_id}/boxes
# ---------------------------------------------------------------------------


@router.get("/{image_id}/boxes")
def image_boxes(
    image_id: int,
    labels: bool = Query(
        default=False,
        description="Draw class labels on top of the overlay.",
    ),
    size: Optional[str] = Query(
        default=None,
        description="Desired display size as WxH (e.g. '1024x768'). Defaults to original image size.",
    ),
) -> Response:
    """Return an RGBA PNG box overlay (optional `?size=WxH`; 404 if no boxes)."""
    if not _MASK_OK:
        raise HTTPException(
            status_code=500, detail="core.services.mask is not importable."
        )

    session = _require_session()
    rel_path = _get_rel_path(session, image_id)
    payload = _load_payload(session, rel_path)

    source_img = payload.get("image")
    if source_img is not None:
        image_width, image_height = source_img.size
        default_size: Tuple[int, int] = source_img.size
    else:
        image_width, image_height = (0, 0)
        default_size = (0, 0)

    try:
        from .annotations import _load_boxes_from_annotation_files, _source_label_map

        ann_files = find_source_annotation_files(rel_path, str(session.dataset_path))
        boxes, box_labels = _load_boxes_from_annotation_files(
            ann_files,
            rel_path,
            _source_label_map(session),
            image_width=image_width,
            image_height=image_height,
        )
    except Exception:
        boxes, box_labels = [], []

    if not boxes:
        raise HTTPException(
            status_code=404,
            detail=f"No box file found for image '{os.path.basename(rel_path)}'.",
        )

    display_size = _parse_size(size) or default_size
    if display_size[0] <= 0 or display_size[1] <= 0:
        display_size = (image_width, image_height)

    class_labels = _source_label_map(session)

    try:
        overlay = boxes_to_overlay_rgba(
            boxes,
            display_size,
            box_labels=box_labels,
            class_labels=class_labels,
            source_size=(image_width, image_height),
            show_labels=labels,
        )
    except Exception as exc:
        logger.exception("boxes_to_overlay_rgba failed")
        raise HTTPException(
            status_code=500, detail=f"Box colourisation failed: {exc}"
        ) from exc

    if overlay is None:
        raise HTTPException(
            status_code=500, detail="Box colourisation produced no output."
        )

    return Response(content=_pil_to_png_bytes(overlay), media_type="image/png")

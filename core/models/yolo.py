from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from core.models.weights import ensure_weights_dir
from core.models.ultralytics_config import bind_ultralytics_weights, configure_ultralytics


def _resolve_yolo_family(name_lower: str) -> str:
    if "yolo26-e" in name_lower or "yoloe" in name_lower:
        return "yoloe-26"
    if "26" in name_lower:
        return "yolo26"
    if "11" in name_lower:
        return "yolo11"
    return "yolov8"


def default_weights_path(descriptor, size_override: str | None = None) -> str:
    name_lower = descriptor.name.lower()
    family = _resolve_yolo_family(name_lower)
    is_segmentation = "seg" in name_lower
    raw_size_code = (size_override or descriptor.default_size or "n").lower()

    if family == "yoloe-26":
        is_prompt_free = raw_size_code.endswith("-pf")
        size_code = raw_size_code[:-3] if is_prompt_free else raw_size_code
        if size_code not in ("n", "s", "m", "l", "x"):
            raise ValueError(f"Unsupported YOLO size '{raw_size_code}'.")
        suffix = "-seg" if is_segmentation else ""
        pf_suffix = "-pf" if is_prompt_free else ""
        filename = f"{family}{size_code}{suffix}{pf_suffix}.pt"
    else:
        size_code = raw_size_code
        if size_code not in ("n", "s", "m", "l", "x"):
            raise ValueError(f"Unsupported YOLO size '{size_code}'.")
        suffix = "-seg" if is_segmentation else ""
        filename = f"{family}{size_code}{suffix}.pt"

    weights_dir = ensure_weights_dir()
    local_path = weights_dir / filename
    if local_path.exists():
        return str(local_path)

    try:
        config = configure_ultralytics()
        from ultralytics.utils.downloads import attempt_download_asset
        bind_ultralytics_weights(config)
    except Exception as exc:
        raise RuntimeError("Ultralytics download helper is unavailable.") from exc

    downloaded = attempt_download_asset(str(local_path))
    return str(Path(downloaded))


def label_from_index(idx: int, names: Any) -> str:
    if isinstance(names, dict):
        return str(names.get(idx, f"class_{idx}"))
    if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
        return str(names[idx])
    return f"class_{idx}"


def build_mask_canvas(result) -> Optional[np.ndarray]:
    masks_obj = getattr(result, "masks", None)
    if masks_obj is None:
        return None

    orig_shape = getattr(result, "orig_shape", None)
    if orig_shape and getattr(masks_obj, "xy", None):
        height, width = int(orig_shape[0]), int(orig_shape[1])
        canvas = np.zeros((height, width), dtype=np.uint16)

        populated = False
        # Instance IDs address the original detection rows, including skipped masks.
        for mask_id, poly in enumerate(masks_obj.xy, start=1):
            if poly is None or len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32)
            if pts.ndim != 2 or pts.shape[1] != 2:
                continue
            cv2.fillPoly(canvas, [pts], mask_id)
            populated = True

        return canvas if populated else None

    # Fallback to raw mask tensor if xy is unavailable
    if getattr(masks_obj, "data", None) is None:
        return None

    masks = masks_obj.data
    if masks is None or masks.numel() == 0:
        return None

    masks = masks.detach().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0, :, :]
    if masks.ndim != 3 or masks.shape[0] == 0:
        return None

    height, width = masks.shape[1], masks.shape[2]
    canvas = np.zeros((height, width), dtype=np.uint16)
    populated = False
    for mask_id, mask in enumerate(masks, start=1):
        mask_bool = mask > 0.5
        if not mask_bool.any():
            continue
        canvas[mask_bool] = mask_id
        populated = True

    return canvas if populated else None

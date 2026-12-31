from __future__ import annotations

from typing import Any

import numpy as np


_SIZE_ALIASES = {
    "n": "n",
    "nano": "n",
    "s": "s",
    "small": "s",
    "m": "m",
    "medium": "m",
    "l": "l",
    "large": "l",
    "xl": "xl",
    "xlarge": "xl",
    "x-large": "xl",
    "2xl": "2xl",
    "2xlarge": "2xl",
    "2x-large": "2xl",
    "xxl": "2xl",
}


def coerce_size(size_code: str | None) -> str:
    raw = (size_code or "n").strip().lower()
    return _SIZE_ALIASES.get(raw, raw)


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        try:
            value = value.detach().cpu()
        except Exception:
            pass
    try:
        return np.asarray(value)
    except Exception:
        return None


def label_from_index(idx: int, names: Any) -> str:
    if isinstance(names, dict):
        return str(names.get(idx, f"class_{idx}"))
    if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
        return str(names[idx])
    return f"class_{idx}"


def build_mask_canvas(masks) -> np.ndarray | None:
    if masks is None:
        return None

    arr = to_numpy(masks)
    if arr is None:
        return None

    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[0] == 0:
        return None

    height, width = arr.shape[1], arr.shape[2]
    canvas = np.zeros((height, width), dtype=np.uint16)
    populated = False
    for mask_id, mask in enumerate(arr, start=1):
        if mask is None:
            continue
        if mask.dtype != np.bool_:
            mask_bool = mask > 0.5
        else:
            mask_bool = mask
        if not mask_bool.any():
            continue
        canvas[mask_bool] = mask_id
        populated = True

    return canvas if populated else None

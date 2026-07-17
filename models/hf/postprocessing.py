from __future__ import annotations

from typing import Iterable

import numpy as np


def instance_masks_to_canvas(masks: Iterable, threshold: float = 0.5) -> np.ndarray | None:
    """Convert model masks into this app's uint16 instance-mask canvas."""
    mask_arrays = [np.asarray(mask) for mask in masks]
    if not mask_arrays:
        return None

    first = mask_arrays[0]
    if first.ndim < 2:
        return None

    canvas = np.zeros(first.shape[-2:], dtype=np.uint16)
    mask_id = 1
    for mask in mask_arrays:
        if mask.ndim > 2:
            mask = np.squeeze(mask)
        if mask.shape != canvas.shape:
            continue
        mask_bool = mask > threshold
        if not mask_bool.any():
            continue
        canvas[mask_bool] = mask_id
        mask_id += 1

    return canvas if mask_id > 1 else None


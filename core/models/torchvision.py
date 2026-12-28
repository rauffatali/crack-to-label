from __future__ import annotations

from typing import Optional

import numpy as np

def _resolve_mask_threshold(mask_threshold: float | None) -> float:
    try:
        return float(mask_threshold)
    except (TypeError, ValueError):
        # Matches the default in hypes.yaml for Torchvision masks.
        return 0.05


def build_mask_canvas(output, mask_threshold: float | None = None) -> Optional[np.ndarray]:
    masks = output.get("masks")
    if masks is None or masks.numel() == 0:
        return None

    threshold = _resolve_mask_threshold(mask_threshold)

    masks = masks.detach().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0, :, :]
    if masks.ndim != 3 or masks.shape[0] == 0:
        return None

    height, width = masks.shape[1], masks.shape[2]
    canvas = np.zeros((height, width), dtype=np.uint16)
    populated = False
    for mask_id, mask in enumerate(masks, start=1):
        mask_bool = mask > threshold
        if not mask_bool.any():
            continue
        canvas[mask_bool] = mask_id
        populated = True

    return canvas if populated else None

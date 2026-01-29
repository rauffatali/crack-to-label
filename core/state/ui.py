from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class UIState:
    has_images: bool
    can_prev: bool
    can_next: bool
    image_label_text: str
    mask_available: bool
    has_labels: bool
    label_values: List[str]
    has_selection: bool
    allow_mask_export: bool
    export_mask_checked: bool
    num_labels: int

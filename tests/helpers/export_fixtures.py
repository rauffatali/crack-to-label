from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace


LABELS = ["crack", "spall"]
CENTERS = {(200, 200): "high", (500, 300): "medium", (300, 500): "low"}


class _Session:
    def __init__(self, root: Path):
        self.dataset_path = root
        self.images = ["images/a.jpg"]
        self.labels = list(LABELS)
        self.source_labels = list(LABELS)
        self.app_state = SimpleNamespace(annotations={})

    def __getattr__(self, name):
        if name.startswith(("get_",)) and name.endswith("_cache"):
            return lambda *args, **kwargs: None
        if name.startswith(("set_", "invalidate")):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def is_loaded(self):
        return True

    def get_mask_settings(self):
        return {"polygon_detail": 0.1}

    def get_ai_settings(self):
        return {"min_area": 0}


def _polygon(cx: float, cy: float, radius: float, n: int = 40):
    return [
        [
            cx + radius * math.cos(2 * math.pi * i / n) * (1 + 0.15 * math.sin(5 * i)) + 0.37,
            cy + radius * math.sin(2 * math.pi * i / n) + 0.61,
        ]
        for i in range(n)
    ]

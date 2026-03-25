from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Box = List[float]  # [x1, y1, x2, y2]
Point = Tuple[int, int]
Polygon = List[Point]


@dataclass
class DisplayImage:
    photo_image: object
    bbox: Tuple[int, int, int, int]  # canvas bbox (x1, y1, x2, y2)
    scale: float


@dataclass
class DisplayMask:
    photo_image: object
    bbox: Tuple[int, int, int, int] 


@dataclass
class DisplayBoxes:
    boxes: List[Box]
    labels: List[str]


@dataclass
class DisplayPolygons:
    polygons: List[Polygon]
    selected_index: Optional[int] = None
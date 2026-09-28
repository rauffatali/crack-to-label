from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Optional
import math

Point = Tuple[int, int]
Polygon = List[Point]
PointF = Tuple[float, float]
Polyline = List[PointF]
SerializedPolygon = List[List[int]]  # [[x, y], ...]
NearestHit = Optional[Tuple[int, int, float]]


def polygon_area(polygon: Polygon) -> float:
    """Shoelace formula; returns 0.0 if fewer than 3 points."""
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def filter_polygons_by_area(
    polygons: Sequence[Polygon],
    labels: Sequence[str],
    min_area_px: int,
) -> Tuple[List[Polygon], List[str], bool]:
    kept: List[Polygon] = []
    kept_labels: List[str] = []

    for idx, poly in enumerate(polygons):
        if polygon_area(poly) >= min_area_px:
            kept.append(poly)
            lbl = labels[idx] if idx < len(labels) else ""
            kept_labels.append(lbl)

    return kept, kept_labels, len(kept) != len(polygons)


def polygon_point_distance(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def polygon_nearest_vertex(vertices: Polygon, point: Point) -> Optional[int]:
    """Find the nearest vertex to a point."""
    px, py = point
    best_idx = None
    best_dist = float("inf")
    for idx, (vx, vy) in enumerate(vertices):
        d = polygon_point_distance((px, py), (vx, vy))
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


def polygon_vertex_distance(polygon: Polygon, idx: int, point: Point) -> float:
    """Distance from vertex at index to point."""
    if idx is None or idx < 0 or idx >= len(polygon):
        return float("inf")
    vx, vy = polygon[idx]
    px, py = point
    return math.hypot(px - vx, py - vy)


def distance_point_to_segment(p: Point, a: Point, b: Point) -> float:
    """Distance from point p to segment ab."""
    px, py = p
    ax, ay = a
    bx, by = b
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / float(dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def polygon_contains_point(polygon: Polygon, point: Point) -> bool:
    """Ray-casting algorithm for point-in-polygon test."""
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1):
            inside = not inside
    return inside


def polygon_distance_to_point(polygon: Polygon, point: Point) -> float:
    """Shortest distance from point to any edge of the polygon."""
    if len(polygon) < 2:
        return float("inf")
    min_dist = float("inf")
    for i in range(len(polygon)):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % len(polygon)]
        dist = distance_point_to_segment(point, p1, p2)
        if dist < min_dist:
            min_dist = dist
    return min_dist


def find_closest_vertex(
    x: float, y: float, polylines: List[Polyline], ignore_poly_idx: Optional[int] = None
) -> NearestHit:
    closest_info: NearestHit = None
    min_dist_sq = float("inf")
    for i, poly in enumerate(polylines):
        if i == ignore_poly_idx:
            continue
        for j, vertex in enumerate(poly):
            dist_sq = (vertex[0] - x) ** 2 + (vertex[1] - y) ** 2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                closest_info = (i, j, math.sqrt(dist_sq))
    return closest_info


def find_closest_edge(polygon: Polygon, point: Point, max_distance: float = float("inf")) -> Optional[Tuple[int, float]]:
    """Find the edge closest to a point."""
    n = len(polygon)
    if n < 2:
        return None
    
    best_edge_idx: Optional[int] = None
    best_dist = float("inf")
    for i in range(n):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % n]
        dist = distance_point_to_segment(point, p1, p2)
        if dist < best_dist and dist <= max_distance:
            best_dist = dist
            best_edge_idx = i
    
    if best_edge_idx is not None:
        return (best_edge_idx, best_dist)
    return None


def insert_vertex_on_edge(polygon: Polygon, edge_idx: int, point: Point) -> int:
    """Insert a new vertex on the specified edge."""
    insert_idx = edge_idx + 1
    polygon.insert(insert_idx, point)
    return insert_idx


def merge_polylines(
    poly1: Polyline, poly2: Polyline, v1_idx: int, v2_idx: int
) -> Polyline:
    if not (v1_idx == 0 or v1_idx == len(poly1) - 1):
        raise ValueError(f"Vertex for polyline 1 is not an endpoint (index {v1_idx}, length {len(poly1)}).")
    if not (v2_idx == 0 or v2_idx == len(poly2) - 1):
        raise ValueError(f"Vertex for polyline 2 is not an endpoint (index {v2_idx}, length {len(poly2)}).")
    p1_segment = list(poly1)
    if v1_idx == 0:
        p1_segment.reverse()
    p2_segment = list(poly2)
    if v2_idx != 0:
        p2_segment.reverse()
    return p1_segment + p2_segment[1:]


def dedupe_vertices(polygon: Polygon, closed: bool) -> List[Point]:
    if not polygon:
        return []
    cleaned: List[Point] = [polygon[0]]
    for pt in polygon[1:]:
        if pt != cleaned[-1]:
            cleaned.append(pt)
    if closed and len(cleaned) > 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()  # avoid double-start for closed polygons
    return cleaned


def cut_polygon_chain(polygon: Polygon, anchor_idx: int) -> List[Point]:
    n = len(polygon)
    if n == 0:
        return []
    anchor_idx %= n
    next_idx = (anchor_idx + 1) % n
    chain: Polygon = []
    i = next_idx
    while True:
        chain.append(polygon[i])
        i = (i + 1) % n
        if i == next_idx:
            break
    return chain  # starts at the vertex after anchor, ends at anchor


def cut_polygon_chain_direction(polygon: Polygon, anchor_idx: int, direction: int) -> List[Point]:
    n = len(polygon)
    if n == 0:
        return []
    anchor_idx %= n
    step = 1 if direction >= 0 else -1
    next_idx = (anchor_idx + step) % n
    chain: Polygon = []
    i = next_idx
    while True:
        chain.append(polygon[i])
        i = (i + step) % n
        if i == next_idx:
            break
    return chain


def polygon_perimeter(polygon: Polygon) -> float:
    if len(polygon) < 2:
        return 0.0
    total = 0.0
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    eps = 1e-9

    def sign(v: float) -> int:
        if v > eps:
            return 1
        if v < -eps:
            return -1
        return 0

    o1 = sign(_orientation(a, b, c))
    o2 = sign(_orientation(a, b, d))
    o3 = sign(_orientation(c, d, a))
    o4 = sign(_orientation(c, d, b))

    if o1 == 0 and _on_segment(a, b, c):
        return True
    if o2 == 0 and _on_segment(a, b, d):
        return True
    if o3 == 0 and _on_segment(c, d, a):
        return True
    if o4 == 0 and _on_segment(c, d, b):
        return True
    return o1 * o2 < 0 and o3 * o4 < 0


def _count_self_intersections(polygon: Polygon) -> int:
    n = len(polygon)
    if n < 4:
        return 0
    count = 0
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            c = polygon[j]
            d = polygon[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                count += 1
    return count


def _stitch_closed_polygon_candidate(
    poly_a: Polygon,
    poly_b: Polygon,
    anchor_a: int,
    anchor_b: int,
    dir_a: int,
    dir_b: int,
) -> List[Point]:
    chain_a = cut_polygon_chain_direction(poly_a, anchor_a, dir_a)
    chain_b = cut_polygon_chain_direction(poly_b, anchor_b, dir_b)
    if not chain_a or not chain_b:
        return []
    merged = list(chain_a) + list(chain_b[:-1] if len(chain_b) > 1 else [])
    return dedupe_vertices(merged, True)


def stitch_closed_polygons(poly_a: Polygon, poly_b: Polygon, anchor_a: int, anchor_b: int) -> Polygon:
    """
    Merge two closed polygons by cutting at anchor vertices and stitching.
    
    Each polygon is "cut" by removing the edge from anchor to (anchor+1).
    The resulting open chains are then joined to form one closed polygon.
    
    Args:
        poly_a: First polygon (source polygon being dragged)
        poly_b: Second polygon (target polygon snapped to)
        anchor_a: Vertex index of anchor on poly_a
        anchor_b: Vertex index of anchor on poly_b
    
    Returns:
        List of vertices forming the merged closed polygon, or empty if merge fails.
    """
    candidates = []
    for dir_a in (1, -1):
        for dir_b in (1, -1):
            merged = _stitch_closed_polygon_candidate(poly_a, poly_b, anchor_a, anchor_b, dir_a, dir_b)
            if len(merged) < 3:
                continue
            candidates.append((
                _count_self_intersections(merged),
                polygon_perimeter(merged),
                merged,
            ))

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def normalize_polygon(polygon: Polygon, img_width: int, img_height: int) -> List[float]:
    """Convert polygon points to flattened normalized coords (YOLO seg format).

    Coordinates are clamped to [0, 1]: YOLO rejects labels outside the image.
    """
    if not polygon or img_width <= 0 or img_height <= 0:
        return []
    normalized = []
    for x, y in polygon:
        normalized.append(min(1.0, max(0.0, x / img_width)))
        normalized.append(min(1.0, max(0.0, y / img_height)))
    return normalized


def normalize_polygons(polygons: Iterable[Polyline]) -> List[Polygon]:
    """
    Convert any iterable of float/int points into int-rounded polygons.
    Drops shapes with fewer than 3 points.
    """
    normalized: List[Polygon] = []
    for poly in polygons:
        pts: Polygon = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                x = int(round(pt[0]))
                y = int(round(pt[1]))
                pts.append((x, y))
        if len(pts) >= 3:
            normalized.append(pts)
    return normalized


def serialize_polygons(polygons: Sequence[Polygon]) -> List[SerializedPolygon]:
    """Convert polygons to JSON-serializable int lists."""
    return [[[int(x), int(y)] for (x, y) in poly] for poly in polygons]


def deserialize_polygons(polygons: Iterable[Iterable[Iterable[int]]]) -> List[Polygon]:
    """Convert JSON-friendly polygons back to int tuples; drops invalid ones."""
    result: List[Polygon] = []
    for poly in polygons or []:
        pts: Polygon = []
        for point in poly:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                pts.append((int(point[0]), int(point[1])))
        if len(pts) >= 3:
            result.append(pts)
    return result

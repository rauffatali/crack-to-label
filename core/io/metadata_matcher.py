"""Conservative one-to-one matching for persisted annotation review metadata."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from core.io.annotation_metadata import metadata_annotation_id
from core.io.utils import polygon_to_bbox

BOX_EXACT_QUANTUM = 1e-3
POLYGON_EXACT_QUANTUM = 1e-3
BOX_TOLERANCE_PX = 1.0
POLYGON_TOLERANCE_PX = 1.0
NEAR_TIE_MARGIN_PX = 0.25


@dataclass(frozen=True)
class MetadataMatchResult:
    matches: Dict[int, int]
    unmatched_targets: Tuple[int, ...]
    unmatched_records: Tuple[int, ...]
    ambiguous_targets: Tuple[int, ...]


def _label(value: object) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _positive_int(value: object) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def _box(value: object) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value[:4])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _points(value: object) -> Optional[Tuple[Tuple[float, float], ...]]:
    if not isinstance(value, (list, tuple)):
        return None
    out: List[Tuple[float, float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            parsed = (float(point[0]), float(point[1]))
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in parsed):
            return None
        out.append(parsed)
    while len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return tuple(out) if len(out) >= 3 else None


def _record_geometry(record: dict, kind: str):
    geometry = record.get("geometry")
    if not isinstance(geometry, dict):
        geometry = {}
    return _box(geometry.get("bbox_xyxy")) if kind == "bbox" else _points(geometry.get("polygon"))


def _least_rotation(seq: Tuple) -> Tuple:
    # The lexicographically smallest rotation starts at the smallest element,
    # so only rotations starting there need comparing (O(n) for normal
    # polygons instead of materializing all n rotations).
    smallest = min(seq)
    best = None
    for offset, value in enumerate(seq):
        if value == smallest:
            rotation = seq[offset:] + seq[:offset]
            if best is None or rotation < best:
                best = rotation
    return best


def _canonical_polygon(points: Tuple[Tuple[float, float], ...], quantum: float):
    quantized = tuple((round(x / quantum), round(y / quantum)) for x, y in points)
    return min(_least_rotation(quantized), _least_rotation(tuple(reversed(quantized))))


def _exact_geometry(value, kind: str):
    if value is None:
        return None
    if kind == "bbox":
        return tuple(round(v / BOX_EXACT_QUANTUM) for v in value)
    return _canonical_polygon(value, POLYGON_EXACT_QUANTUM)


def _bounds(points) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _polygon_distance(left, right) -> Optional[float]:
    """RMS distance of the best point alignment whose every point is within
    tolerance (any start offset, either direction), or None.

    Alignments that cannot qualify are skipped early: if every point is
    within tolerance, the bounds differ by at most the tolerance, and the
    first point must already be within tolerance. Results are unchanged.
    """
    if left is None or right is None or len(left) != len(right):
        return None
    if any(abs(a - b) > POLYGON_TOLERANCE_PX for a, b in zip(_bounds(left), _bounds(right))):
        return None
    best = math.inf
    n = len(left)
    x0, y0 = left[0]
    for candidate in (right, tuple(reversed(right))):
        for offset in range(n):
            cx, cy = candidate[offset]
            if math.hypot(x0 - cx, y0 - cy) > POLYGON_TOLERANCE_PX:
                continue
            squares = []
            for i in range(n):
                px, py = candidate[(i + offset) % n]
                d = math.hypot(left[i][0] - px, left[i][1] - py)
                if d > POLYGON_TOLERANCE_PX:
                    break
                squares.append(d * d)
            else:
                best = min(best, math.sqrt(sum(squares) / n))
    return best if math.isfinite(best) else None


def _distance(left, right, kind: str) -> Optional[float]:
    if left is None or right is None:
        return None
    if kind == "bbox":
        deltas = [abs(a - b) for a, b in zip(left, right)]
        return max(deltas) if max(deltas) <= BOX_TOLERANCE_PX else None
    return _polygon_distance(left, right)


def match_review_metadata(
    *,
    kind: str,
    geometries: Sequence[object],
    labels: Sequence[object],
    instance_ids: Sequence[object],
    records: Sequence[dict],
    source_dataset_id: str,
    image_id: str,
) -> MetadataMatchResult:
    """Match current shapes to sidecar records, rejecting every ambiguous stage."""
    kind = "bbox" if kind == "bbox" else "polygon"
    target_geometry = [(_box(v) if kind == "bbox" else _points(v)) for v in geometries]
    record_geometry = [_record_geometry(record, kind) for record in records]
    target_labels = [_label(labels[i] if i < len(labels) else "") for i in range(len(geometries))]
    record_labels = [_label(record.get("canonical_label")) for record in records]
    target_ids = [_positive_int(instance_ids[i] if i < len(instance_ids) else 0) for i in range(len(geometries))]
    record_ids = [_positive_int(record.get("instance_id")) for record in records]

    target_payloads: List[Optional[dict]] = []
    for i, geometry in enumerate(target_geometry):
        if geometry is None:
            target_payloads.append(None)
            continue
        if kind == "bbox":
            payload = {"bbox_xyxy": [float(v) for v in geometry]}
        else:
            bbox = polygon_to_bbox(list(geometry))
            payload = {"polygon": [[float(x), float(y)] for x, y in geometry], "bbox_xyxy": [float(v) for v in bbox]}
        target_payloads.append(payload)

    unmatched_t = set(range(len(geometries)))
    unmatched_r = set(range(len(records)))
    matches: Dict[int, int] = {}
    ambiguous = set()

    def resolve(keys_t: Sequence[object], keys_r: Sequence[object]) -> None:
        t_groups: Dict[object, List[int]] = defaultdict(list)
        r_groups: Dict[object, List[int]] = defaultdict(list)
        for i in unmatched_t:
            if keys_t[i] is not None:
                t_groups[keys_t[i]].append(i)
        for i in unmatched_r:
            if keys_r[i] is not None:
                r_groups[keys_r[i]].append(i)
        for key in t_groups.keys() & r_groups.keys():
            ts, rs = t_groups[key], r_groups[key]
            if len(ts) == len(rs) == 1:
                t, r = ts[0], rs[0]
                matches[t] = r
                unmatched_t.remove(t)
                unmatched_r.remove(r)
            else:
                ambiguous.update(ts)

    # 1. Exporter-compatible exact annotation id. Each record carries the
    # source id needed for custom-dataset exports; duplicate ids are ambiguous.
    exact_t: Dict[str, List[int]] = defaultdict(list)
    exact_r: Dict[str, List[int]] = defaultdict(list)
    # Expected ids depend on the record only through its source id, so hash
    # each target once per source instead of once per record.
    expected_by_source: Dict[str, Dict[str, List[int]]] = {}

    def _targets_with_id(record_source: str, annotation_id: str) -> List[int]:
        if record_source not in expected_by_source:
            by_id: Dict[str, List[int]] = defaultdict(list)
            for t, payload in enumerate(target_payloads):
                if payload is None:
                    continue
                expected = metadata_annotation_id(
                    record_source, image_id, kind, t,
                    str(labels[t] if t < len(labels) else "").strip(), target_ids[t], payload,
                )
                by_id[expected].append(t)
            expected_by_source[record_source] = by_id
        return expected_by_source[record_source].get(annotation_id, [])

    for r, record in enumerate(records):
        annotation_id = str(record.get("annotation_id") or "").strip()
        if not annotation_id:
            continue
        exact_r[annotation_id].append(r)
        record_source = str(record.get("source_dataset_id") or record.get("dataset_id") or source_dataset_id)
        exact_t[annotation_id].extend(_targets_with_id(record_source, annotation_id))
    for annotation_id in exact_t.keys() & exact_r.keys():
        ts, rs = exact_t[annotation_id], exact_r[annotation_id]
        if len(ts) == len(rs) == 1:
            t, r = ts[0], rs[0]
            matches[t] = r
            unmatched_t.remove(t)
            unmatched_r.remove(r)
        else:
            ambiguous.update(ts)

    # 2. Positive instance id is usable only with type and canonical label.
    resolve(
        [(target_ids[i], target_labels[i], kind) if target_ids[i] and target_labels[i] else None for i in range(len(geometries))],
        [(record_ids[i], record_labels[i], kind) if record_ids[i] and record_labels[i] else None for i in range(len(records))],
    )

    # 3. Canonical geometry and label, insensitive to box direction and polygon representation.
    resolve(
        [(_exact_geometry(target_geometry[i], kind), target_labels[i]) if target_geometry[i] is not None and target_labels[i] else None for i in range(len(geometries))],
        [(_exact_geometry(record_geometry[i], kind), record_labels[i]) if record_geometry[i] is not None and record_labels[i] else None for i in range(len(records))],
    )

    # 4. Bounded tolerance with uniqueness and near-tie rejection on both sides.
    candidates: Dict[int, List[Tuple[float, int]]] = {}
    for t in unmatched_t:
        scored = []
        for r in unmatched_r:
            if not target_labels[t] or target_labels[t] != record_labels[r]:
                continue
            score = _distance(target_geometry[t], record_geometry[r], kind)
            if score is not None:
                scored.append((score, r))
        candidates[t] = sorted(scored)
    proposals: Dict[int, Tuple[float, int]] = {}
    for t, scored in candidates.items():
        if not scored:
            continue
        if len(scored) > 1 and scored[1][0] - scored[0][0] <= NEAR_TIE_MARGIN_PX:
            ambiguous.add(t)
            continue
        proposals[t] = scored[0]
    by_record: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
    for t, (score, r) in proposals.items():
        by_record[r].append((score, t))
    for r, scored in by_record.items():
        scored.sort()
        if len(scored) > 1 and scored[1][0] - scored[0][0] <= NEAR_TIE_MARGIN_PX:
            ambiguous.update(t for _, t in scored)
            continue
        score, t = scored[0]
        if t in unmatched_t and r in unmatched_r:
            matches[t] = r
            unmatched_t.remove(t)
            unmatched_r.remove(r)

    # 5. Legacy positional records: only unique non-empty labels can prove order safe.
    if unmatched_t and len(unmatched_t) == len(unmatched_r):
        ts, rs = sorted(unmatched_t), sorted(unmatched_r)
        t_counts = Counter(target_labels[t] for t in ts)
        r_counts = Counter(record_labels[r] for r in rs)
        safe = all(
            target_labels[t]
            and target_labels[t] == record_labels[r]
            and t_counts[target_labels[t]] == 1
            and r_counts[record_labels[r]] == 1
            and record_geometry[r] is None
            for t, r in zip(ts, rs)
        )
        if safe:
            for t, r in zip(ts, rs):
                matches[t] = r
            unmatched_t.clear()
            unmatched_r.clear()

    return MetadataMatchResult(
        matches=matches,
        unmatched_targets=tuple(sorted(unmatched_t)),
        unmatched_records=tuple(sorted(unmatched_r)),
        ambiguous_targets=tuple(sorted(ambiguous & unmatched_t)),
    )


# Raster sources (VOC SegmentationObject PNGs, image masks) only yield traced
# outlines, which never reproduce the saved vertices. These thresholds match
# the mask-refinement pairing in the annotation API.
RASTER_MIN_SCORE = 0.55
RASTER_TIE_MARGIN = 0.08


def polygon_bounds(poly: object) -> Optional[Tuple[float, float, float, float]]:
    pts = [
        (float(pt[0]), float(pt[1]))
        for pt in list(poly or [])
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    if len(pts) < 3:
        return None
    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    return min(xs), min(ys), max(xs), max(ys)


def bounds_match_score(
    a: Optional[Tuple[float, float, float, float]],
    b: Optional[Tuple[float, float, float, float]],
) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return 0.0

    iou = inter / max(1.0, area_a + area_b - inter)
    area_similarity = min(area_a, area_b) / max(area_a, area_b)
    span = max(1.0, ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1)
    edge_distance = (
        abs(ax1 - bx1)
        + abs(ay1 - by1)
        + abs(ax2 - bx2)
        + abs(ay2 - by2)
    ) / (4.0 * span)
    edge_similarity = max(0.0, 1.0 - edge_distance)
    return 0.6 * iou + 0.25 * area_similarity + 0.15 * edge_similarity


def match_raster_metadata(
    *,
    kind: str,
    geometries: Sequence[object],
    labels: Sequence[object],
    records: Sequence[dict],
    result: MetadataMatchResult,
) -> Dict[int, int]:
    """Pair shapes left unmatched by ``match_review_metadata`` for raster geometry.

    Only mutual, clearly-best bounds matches are accepted; an empty target
    label (binary/instance masks carry none) is compatible with any record.
    """
    kind = "bbox" if kind == "bbox" else "polygon"
    targets = list(result.unmatched_targets)
    candidates = list(result.unmatched_records)
    if not targets or not candidates:
        return {}

    def target_bounds(t: int):
        return _box(geometries[t]) if kind == "bbox" else polygon_bounds(geometries[t])

    def record_bounds(r: int):
        geometry = records[r].get("geometry")
        if not isinstance(geometry, dict):
            return None
        if kind == "polygon":
            bounds = polygon_bounds(geometry.get("polygon"))
            if bounds is not None:
                return bounds
        return _box(geometry.get("bbox_xyxy"))

    t_bounds = {t: target_bounds(t) for t in targets}
    r_bounds = {r: record_bounds(r) for r in candidates}
    scores: Dict[Tuple[int, int], float] = {}
    for t in targets:
        t_label = _label(labels[t] if t < len(labels) else "")
        for r in candidates:
            if t_label and t_label != _label(records[r].get("canonical_label")):
                continue
            score = bounds_match_score(t_bounds[t], r_bounds[r])
            if score >= RASTER_MIN_SCORE:
                scores[(t, r)] = score

    def clear_best(options: List[Tuple[float, int]]) -> Optional[int]:
        options.sort(reverse=True)
        if not options:
            return None
        if len(options) > 1 and options[0][0] - options[1][0] < RASTER_TIE_MARGIN:
            return None
        return options[0][1]

    best_record = {t: clear_best([(s, r) for (tt, r), s in scores.items() if tt == t]) for t in targets}
    best_target = {r: clear_best([(s, t) for (t, rr), s in scores.items() if rr == r]) for r in candidates}
    return {
        t: r
        for t, r in best_record.items()
        if r is not None and best_target.get(r) == t
    }

from __future__ import annotations

import math
import unittest

from core.services.polygon import stitch_closed_polygons


def _segments_intersect(a, b, c, d) -> bool:
    eps = 1e-9

    def sign(v: float) -> int:
        if v > eps:
            return 1
        if v < -eps:
            return -1
        return 0

    def orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p, q, r) -> bool:
        return (
            min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
            and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
        )

    o1 = sign(orient(a, b, c))
    o2 = sign(orient(a, b, d))
    o3 = sign(orient(c, d, a))
    o4 = sign(orient(c, d, b))

    if o1 == 0 and on_segment(a, b, c):
        return True
    if o2 == 0 and on_segment(a, b, d):
        return True
    if o3 == 0 and on_segment(c, d, a):
        return True
    if o4 == 0 and on_segment(c, d, b):
        return True
    return o1 * o2 < 0 and o3 * o4 < 0


def has_self_intersection(points) -> bool:
    n = len(points)
    for i in range(n):
        a = points[i]
        b = points[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            c = points[j]
            d = points[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return True
    return False


class PolygonMergeTests(unittest.TestCase):
    def test_stitch_closed_polygons_prefers_non_crossing_orientation(self):
        poly_a = [(0, 0), (4, 0), (4, 4), (0, 4)]
        poly_b = [(10, 0), (14, 0), (14, 4), (10, 4)]

        merged = stitch_closed_polygons(poly_a, poly_b, 2, 0)

        self.assertEqual(
            merged,
            [(4, 0), (0, 0), (0, 4), (4, 4), (10, 4), (14, 4), (14, 0)],
        )
        self.assertFalse(has_self_intersection(merged))
        self.assertTrue(
            math.isclose(
                sum(
                    math.hypot(
                        merged[(i + 1) % len(merged)][0] - merged[i][0],
                        merged[(i + 1) % len(merged)][1] - merged[i][1],
                    )
                    for i in range(len(merged))
                ),
                36.0,
                rel_tol=1e-9,
            )
        )

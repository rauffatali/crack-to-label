"""Exact canonical geometry parity, including dense road-crack polygons."""
import itertools
import math
import random
import tracemalloc
import unittest

from core.trainer.output_identity import _canonical_ring, _float, _digest_json


def brute_reference(points):
    ring = [(_float(p[0]), _float(p[1])) for p in points]
    if len(ring)>1 and ring[0]==ring[-1]:
        ring.pop()
    if len(ring)<3:
        raise ValueError("polygon has fewer than three vertices")
    chosen=min(tuple(seq[i:]+seq[:i]) for seq in (ring,ring[::-1]) for i in range(len(ring)))
    if len(set(chosen))<3:
        raise ValueError("polygon has fewer than three distinct vertices")
    return [list(p) for p in chosen]


class CanonicalRingPerformanceTests(unittest.TestCase):
    def test_exact_parity_exhaustive_small_and_repeated_minima(self):
        points=[(-1.,0.),(0.,-0.),(0.,1.),(2.,2.)]
        for size in range(3,7):
            for ring in itertools.product(points,repeat=size):
                try:
                    expected=brute_reference(ring)
                except ValueError:
                    with self.assertRaises(ValueError):
                        _canonical_ring(ring)
                else:
                    self.assertEqual(_canonical_ring(ring),expected)
        rng=random.Random(42)
        for size in (17,53,128,401):
            ring=[rng.choice(points) if i%2 else (rng.random(),rng.random()) for i in range(size)]
            for candidate in (ring,ring[::-1],ring[11:]+ring[:11],ring+[ring[0]]):
                self.assertEqual(_canonical_ring(candidate),brute_reference(candidate))

    def test_dense_ring_digest_and_memory_bound(self):
        n=900
        points=[(.12+.76*j/(n//2-1),.45+.007*math.sin(j*.13)) for j in range(n//2)]
        ring=points+[(x,y+.012) for x,y in reversed(points)]
        expected=brute_reference(ring)
        tracemalloc.start()
        try:
            actual=_canonical_ring(ring)
            _,peak=tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(actual,expected)
        self.assertEqual(_digest_json(actual),_digest_json(expected))
        self.assertLess(peak,4*1024*1024,"dense rings must not allocate every cyclic rotation")

    def test_invalid_nonfinite_geometry_still_rejected(self):
        for ring in ([],[(1,1)]*4,[(0,0),(1,1),(float("nan"),1)],
                     [(0,0),(1,1),(float("inf"),1)]):
            with self.assertRaises(ValueError):
                _canonical_ring(ring)


if __name__=="__main__":
    unittest.main()

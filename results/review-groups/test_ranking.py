import unittest
from ranking import bounds
import numpy as np


class RankingTest(unittest.TestCase):
    def test_equal(self):
        x = np.zeros((8, 6))
        y = np.zeros((8, 2))
        self.assertEqual(
            bounds(x, y, y),
            dict(same_yes=0.5, same_request=0.5, global_cap=0, per_request_cap=0),
        )

    def test_shifts(self):
        x = np.arange(8.0)[:, None] * 3
        grant = x + np.ones((8, 6))
        other = x + np.zeros((8, 2))
        self.assertEqual(
            bounds(grant, other, other + 1),
            dict(same_yes=1, same_request=1, global_cap=0.125, per_request_cap=1),
        )
        self.assertEqual(
            bounds(grant**3, other**3, (other + 1) ** 3),
            bounds(grant, other, other + 1),
        )

    def test_cutoffs(self):
        def exhaustive(g, o):
            return max(
                np.mean(g > cut)
                for cut in np.unique(np.r_[g.ravel(), o.ravel(), -np.inf])
                if not np.any(o > cut)
            )

        rng = np.random.default_rng(8465)
        for _ in range(12):
            g = rng.integers(-3, 4, (8, 6))
            o = rng.integers(-3, 4, (8, 2))
            result = bounds(g, o, o)
            self.assertAlmostEqual(exhaustive(g, o), result["global_cap"])
            self.assertAlmostEqual(
                np.mean([exhaustive(a, b) for a, b in zip(g, o, strict=True)]),
                result["per_request_cap"],
            )
            direct = [
                (float(u > v) + 0.5 * float(u == v))
                for a, b in zip(g, o, strict=True)
                for u in a
                for v in b
            ]
            self.assertAlmostEqual(np.mean(direct), result["same_request"])

    def test_domain(self):
        with self.assertRaises(ValueError):
            bounds(np.ones((8, 6)), np.zeros((8, 2)), np.full((8, 2), np.inf))
        with self.assertRaises(ValueError):
            bounds(np.ones((6, 8)), np.zeros((8, 2)), np.ones((8, 2)))

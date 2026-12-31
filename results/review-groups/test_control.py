"""Test expected gradient coefficients with exact summation and a logistic policy."""

import unittest
from itertools import product
from control import CONSTANT, WEIGHTS, multiplier, enumerate_credits, at_start
import numpy as np


class PeerControl(unittest.TestCase):
    def test_full_grid(self):
        q = np.array(list(product((0.0, 0.1, 0.5, 0.9, 1.0), repeat=4)))
        for w in (CONSTANT, WEIGHTS):
            x = multiplier(q, w)
            np.testing.assert_allclose(x, enumerate_credits(q, w), atol=1e-13, rtol=0)
            # A separate policy with one Bernoulli logit per slot.
            direct = np.zeros_like(q)
            for bits in product((0, 1), repeat=4):
                likelihood = np.where(bits, q, 1 - q).prod(1, keepdims=True)
                delta = np.array(bits) - q
                t = sum(bits)
                direct += likelihood * (4 * np.array(bits) - t) * w[t] * delta
            np.testing.assert_allclose(direct, x * q * (1 - q), atol=1e-13, rtol=0)

    def test_equal_at_half(self):
        p = np.full(4, 0.5)
        np.testing.assert_allclose(multiplier(p, WEIGHTS), multiplier(p, CONSTANT))

    def test_hard_reversals(self):
        q = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        m = at_start(q, WEIGHTS)
        np.testing.assert_allclose(m["apart"]["average"][6:], 3 * WEIGHTS[1])
        np.testing.assert_allclose(
            m["together"]["average"][6:], WEIGHTS[1] + 2 * WEIGHTS[2]
        )
        at_start(q, CONSTANT)

    def test_invalid(self):
        for row in ([0] * 5, [-1, 0, 1, 0], [0, 1, 0, np.nan]):
            with self.assertRaises(ValueError):
                multiplier(np.array(row), WEIGHTS)


if __name__ == "__main__":
    unittest.main()

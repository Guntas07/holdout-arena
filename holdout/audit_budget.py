"""Minimax conditional bias for binary group advantages with a hard audit cap.

The only labels accepted by Rule.advantages are the queried ones. Sample the
indices uniformly *without replacement*. See docs/audit-proof.md for proof.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from itertools import combinations
from math import comb, fsum, prod, sqrt

D = Decimal
MAX_GROUP = 32


@dataclass(frozen=True)
class Rule:
    n: int
    b: int
    checked_only: bool
    weights: tuple[float, ...]  # indexed by count of matching labels
    bias: float
    # (pass count, signed weight) supporting a lower bound on the error
    dual: tuple[tuple[int, float], ...]

    def advantages(self, reviews: Mapping[int, int]) -> tuple[float, ...]:
        """Assign one advantage per rollout, given exactly b binary reviews."""
        if not isinstance(reviews, Mapping) or len(reviews) != self.b:
            raise ValueError("Supply exactly the configured number of distinct reviews")
        for i, y in reviews.items():
            if type(i) is not int or not 0 <= i < self.n:
                raise ValueError("Invalid rollout index")
            if type(y) is not int or y not in (0, 1):
                raise ValueError("A trusted review must be an integer zero or one")
        t = sum(reviews.values())
        a = [0.0] * self.n
        if self.checked_only or self.b == self.n:
            for i, y in reviews.items():
                a[i] = (self.b * y - t) * self.weights[t]
        else:
            for i, y in reviews.items():
                a[i] = self.weights[t] if y else -self.weights[self.b - t]
            mean = fsum(a) / self.n
            a = [v - mean for v in a]
        return tuple(a)


def _interpolate(xs, ys, x):
    if x in xs:
        return ys[xs.index(x)]
    return sum(
        (
            y * prod(x - z for z in xs if z != u) / prod(u - z for z in xs if z != u)
            for u, y in zip(xs, ys)
        ),
        D(0),
    )


@lru_cache(maxsize=None)
def _approximation(n, terms):
    """Solve the discrete relative Chebyshev problem by explicit dual witnesses."""
    xs = tuple((n - 2 * s) ** 2 for s in range(1, n // 2 + 1))
    f = tuple(1 / D(s * (n - s)).sqrt() for s in range(1, n // 2 + 1))
    if terms >= len(xs):
        return f, D(0), ()
    # A divided difference on terms + 1 nodes kills any degree < terms.
    # Maximize the resulting lower bound. Reconstruct and check a matching
    # polynomial. Only 12,870 candidate supports at the largest single solve.
    best, support, witness = D(-1), (), ()
    for idx in combinations(range(len(xs)), terms + 1):
        w = tuple(1 / D(prod(xs[i] - xs[j] for j in idx if j != i)) for i in idx)
        gap = sum(v * f[i] for i, v in zip(idx, w))
        norm = sum(abs(v) * f[i] for i, v in zip(idx, w))
        if abs(gap) / norm > best:
            best, support = abs(gap) / norm, idx
            witness = tuple((v if gap >= 0 else -v) / norm for v in w)
    # Interpolate on all but one support point. The dual fixes the last.
    nodes = tuple(xs[i] for i in support[:-1])
    targets = tuple(f[i] * (1 - best if v > 0 else 1 + best) for i, v in zip(support[:-1], witness))
    values = tuple(_interpolate(nodes, targets, x) for x in xs)
    if max(abs(y / z - 1) for y, z in zip(values, f)) > best + D("1e-50"):
        raise ArithmeticError("Primal and dual disagree")
    dual = tuple((i + 1, float(v)) for i, v in zip(support, witness))
    return values, best, dual


def _invert(population, draws, target):
    """Solve E[h(X) | K] = target[K] for hypergeometric X, by triangular substitution."""
    h = []
    denom = comb(population, draws)
    for k in range(draws + 1):
        counts = [comb(k, j) * comb(population - k, draws - j) for j in range(k + 1)]
        h.append((target[k] * denom - sum(c * v for c, v in zip(counts, h))) / counts[k])
    return h


def _validate(n, b):
    if type(n) is not int or not 2 <= n <= MAX_GROUP:
        raise ValueError(f"Group size must be an integer from 2 through {MAX_GROUP}")
    if type(b) is not int or not 0 <= b <= n:
        raise ValueError("Audit cap must be an integer from zero through group size")


def fit(n: int, b: int, *, checked_only: bool = True) -> Rule:
    """Construct a signed optimum. It can reward failures, even on reviewed rows.

    Use review_signs.sign_rule for per-row sign guarantees.
    """
    _validate(n, b)
    if type(checked_only) is not bool:
        raise ValueError("checked_only must be boolean")
    return _fit(n, b, checked_only)


@lru_cache(maxsize=None)
def _fit(n, b, checked_only):
    with localcontext() as ctx:
        ctx.prec = 80
        terms = b // 2 if checked_only else (b + 1) // 2
        half, error, dual = _approximation(n, terms)
        target = [half[min(s, n - s) - 1] for s in range(1, n)]
        weights = [D(0)] * (b + 1)
        if b and (checked_only or b == n):
            if b >= 2:
                h = _invert(n - 2, b - 2, target)
                scale = D(n * (n - 1)) / (b * (b - 1))
                weights[1:b] = [scale * v for v in h]
        elif b:
            h = _invert(n - 1, b - 1, target)
            weights[1:] = [D(n * n) * v / (2 * b) for v in h]
        return Rule(n, b, checked_only, tuple(map(float, weights)), float(error), dual)


def subset(n: int, b: int, *, rescale: bool = False) -> Rule:
    """Standardize reviewed outcomes alone, scale by n/b, optionally recalibrate."""
    _validate(n, b)
    if b < 2:
        return fit(n, b)
    w = [0.0] + [n / (b * sqrt(t * (b - t))) for t in range(1, b)] + [0.0]
    provisional = Rule(n, b, True, tuple(w), 0.0, ())
    scales = [moments(provisional, s)[0] for s in range(1, n)]
    lo, hi = min(scales), max(scales)
    factor = 2 / (lo + hi) if rescale else 1.0
    return Rule(
        n,
        b,
        True,
        tuple(factor * v for v in w),
        max(abs(factor * lo - 1), abs(factor * hi - 1)),
        (),
    )


def moments(rule: Rule, s: int) -> tuple[float, float, float]:
    """For a mixed group return mean scale, normalized variance and relative MSE.

    Enumerate the observed count t. Symmetry makes E[estimate] = scale * target.
    The full vector has squared norm n. The two returned errors are per row.
    """
    n, b = rule.n, rule.b
    if type(s) is not int or not 0 < s < n:
        raise ValueError("Expected a mixed group")
    cross, square = [], []
    for t in range(max(0, b - (n - s)), min(b, s) + 1):
        prob = comb(s, t) * comb(n - s, b - t) / comb(n, b)
        reviews = {i: 1 for i in range(t)}
        reviews.update({i: 0 for i in range(s, s + b - t)})
        a = rule.advantages(reviews)
        cross.append(prob * fsum(a[:s]) / sqrt(s * (n - s)))
        square.append(prob * fsum(v * v for v in a) / n)
    scale = fsum(cross)
    variance = max(0.0, fsum(square) - scale**2)
    return scale, variance, variance + (scale - 1) ** 2

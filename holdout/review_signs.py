"""A sign-preserving alternative to minimizing bias with signed weights.

A certificate consists of the review weights and an independently checkable
lower bound. The tiny linear program needs no external solver.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache
from math import comb, fsum, isfinite, sqrt

from .audit_budget import Rule, _validate, fit, moments

D = Decimal


def _design(n, b):
    # Entry (s,k) maps the common weight at t=k and b-k to the mean scale.
    rows = []
    for s in range(1, n // 2 + 1):
        row = [D(0)] * (b // 2)
        for t in range(1, b):
            count = comb(s - 1, t - 1) * comb(n - s - 1, b - t - 1)
            row[min(t, b - t) - 1] += count
        multiplier = D(s * (n - s)).sqrt() / comb(n, b)
        rows.append([v * multiplier for v in row])
    return rows


def _solve(rows):
    """Maximize u with u <= Rh <= 2-u and h,u >= 0. Return primal and dual."""
    width = len(rows[0])
    m = len(rows)
    # Variables are u, h, then slack variables for lower and upper inequalities.
    basis = list(range(width + 1, width + 1 + 2 * m))
    tableau = []
    for i in range(2 * m):
        r = rows[i % m]
        a = [-v for v in r] if i < m else r
        slack = [D(i == j) for j in range(2 * m)]
        tableau.append([D(1), *a, *slack, D(0 if i < m else 2)])
    cost = [D(-1)] + [D(0)] * (width + 2 * m + 1)
    eps = D("1e-55")
    # Bland-style pivot choices also handle ties in the initial zero RHS.
    for _ in range(5000):
        col = next((j for j, v in enumerate(cost[:-1]) if v < -eps), None)
        if col is None:
            break
        candidates = [
            (row[-1] / row[col], basis[i], i) for i, row in enumerate(tableau) if row[col] > eps
        ]
        if not candidates:
            raise ArithmeticError("Unbounded sign program")
        minimum = min(candidates)[0]
        _, pivot = min((var, i) for ratio, var, i in candidates if ratio < minimum + eps)
        basis[pivot] = col
        p = tableau[pivot]
        p = [v / p[col] for v in p]
        for i, row in enumerate(tableau):
            if i != pivot and row[col]:
                tableau[i] = [v - row[col] * w for v, w in zip(row, p)]
        tableau[pivot] = p
        cost = [v - cost[col] * w for v, w in zip(cost, p)]
    else:
        raise ArithmeticError("Sign program did not finish")

    sol = dict(zip(basis, (r[-1] for r in tableau)))
    h = [sol.get(j, D(0)) for j in range(1, width + 1)]
    dual = cost[width + 1 : -1]
    v = [dual[i] - dual[m + i] for i in range(m)]
    gap = 1 - cost[-1]
    tol = D("1e-38")
    if min(h) < -tol or sum(map(abs, v)) > 1 + tol or abs(sum(v) - gap) > tol:
        raise ArithmeticError("Invalid sign certificate")
    for col in zip(*rows):
        if sum(x * y for x, y in zip(v, col)) > tol:
            raise ArithmeticError("Infeasible dual")
    for row in rows:
        if abs(1 - sum(x * y for x, y in zip(row, h))) > gap + tol:
            raise ArithmeticError("Infeasible primal")
    return [float(x) if x > tol else 0.0 for x in h], float(max(gap, D(0))), v


def sign_rule(n: int, b: int) -> Rule:
    """Minimize worst relative bias while never rewarding a reviewed failure."""
    _validate(n, b)
    return _sign_rule(n, b)


@lru_cache(maxsize=None)
def _sign_rule(n, b):
    original = fit(n, b)
    if min(original.weights) >= 0:
        return original
    with localcontext() as ctx:
        ctx.prec = 80
        h, gap, v = _solve(_design(n, b))
        w = [0.0] + [h[min(t, b - t) - 1] for t in range(1, b)] + [0.0]
        dual = tuple(
            (s, float(z * D(s * (n - s)).sqrt()))
            for s, z in enumerate(v, start=1)
            if abs(z) > D("1e-38")
        )
    return Rule(n, b, True, tuple(w), gap, dual)


def verify_bound(rule: Rule, *, sign=False):
    """Check the supplied certificate without re-solving either optimization."""
    n, b = rule.n, rule.b
    _validate(n, b)
    tol = 1e-10
    if (
        not 0 <= rule.bias <= 1
        or len(rule.weights) != b + 1
        or not all(map(isfinite, rule.weights))
    ):
        raise ValueError("Malformed certificate")
    if sign and (not rule.checked_only or min(rule.weights) < 0):
        raise ValueError("Sign violation")
    # Primal from direct sample outcomes via a hypergeometric count.
    error = max(abs(moments(rule, s)[0] - 1) for s in range(1, n))
    if not abs(error - rule.bias) < tol:
        raise ValueError("Upper bound mismatch")
    if not rule.dual:
        if rule.bias != 0:
            raise ValueError("Missing lower bound")
        return
    if any(not 1 <= s <= n // 2 for s, _ in rule.dual):
        raise ValueError("Dual node outside range")
    v = [(s, w / sqrt(s * (n - s))) for s, w in rule.dual]
    if not (fsum(abs(z) for _, z in v) <= 1 + tol and abs(fsum(z for _, z in v) - rule.bias) < tol):
        raise ValueError("Wrong dual objective")
    if sign:
        # An adversarial signed combination of scales cannot be positive
        # for ANY nonnegative symmetric weights. Test each basis separately.
        for k in range(1, b // 2 + 1):
            basis = tuple(float(min(i, b - i) == k) for i in range(b + 1))
            unit = Rule(n, b, True, basis, 0, ())
            if not fsum(z * moments(unit, s)[0] for s, z in v) < tol:
                raise ValueError("Invalid sign lower bound")
    else:
        terms = b // 2 if rule.checked_only else (b + 1) // 2
        for j in range(terms):
            if not abs(fsum(w * ((n - 2 * s) / n) ** (2 * j) for s, w in rule.dual)) < tol:
                raise ValueError("Invalid polynomial lower bound")

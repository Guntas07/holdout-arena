"""Independent solution for four or five audited rollouts, for larger groups too."""

from __future__ import annotations

from math import sqrt

from .audit_budget import Rule


def split_rule(n: int, b: int, *, preserve_sign: bool = True) -> Rule:
    """Optimal checked-only credit via the two endpoints of the pass-count range.

    This independent O(n) implementation needs neither interpolation nor an LP.
    Unlike the general solver it can be used at the second cutoff (n = 70).
    """
    if type(b) is not int or b not in (4, 5):
        raise ValueError("The split formula needs four or five reviews")
    if type(n) is not int or n < b:
        raise ValueError("Invalid group size")
    if type(preserve_sign) is not bool:
        raise ValueError("preserve_sign must be boolean")
    a, m = n - 1, n * n // 4
    denom = (n - 2) * (n - 3)
    width = (b - 2) * (m - a)
    # Negative iff sqrt(a/m) < 1 - width/denom. Compare exactly.
    negative = denom > width and a * denom**2 < m * (denom - width) ** 2
    clipped = preserve_sign and negative
    ratio = 0.0 if clipped else 1 + (sqrt(a / m) - 1) * denom / width

    def relative(s):
        z = s * (n - s)
        d = (b - 2) * (z - a) / denom
        return sqrt(z / a) * (1 - d + d * ratio)

    peak, pivot = max((relative(s), s) for s in range(1, n // 2 + 1))
    hi = 2 / (1 + peak) * n * (n - 1) / (b * (b - 1) * sqrt(a))
    w = (0.0, hi, *((hi * ratio,) * (b - 3)), hi, 0.0)
    bias = (peak - 1) / (peak + 1)
    if n <= 5:
        return Rule(n, b, True, w, 0.0, ())
    z = pivot * (n - pivot)
    if clipped:
        dual = ((1, peak * sqrt(a) / (peak + 1)), (pivot, -sqrt(z) / (peak + 1)))
    else:
        # Linear interpolation fixes the middle value from the endpoints.
        t = (z - a) / (m - a)
        scale = (1 - t) / sqrt(a) + 1 / sqrt(z) + t / sqrt(m)
        dual = ((1, (1 - t) / scale), (pivot, -1 / scale), (n // 2, t / scale))
    return Rule(n, b, True, w, bias, dual)

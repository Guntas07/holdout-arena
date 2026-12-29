"""Optional cross-check with SciPy HiGHS and a different parameterization.

Run from the repository root with python -m checks.review_lp. No solver is
needed to train, compute weights or verify the stored study.
"""

from math import comb, sqrt

import numpy as np
from scipy.optimize import linprog

from holdout.audit_budget import fit
from holdout.review_cutoff import split_rule
from holdout.review_signs import sign_rule


def independent(n, b, constrained):
    # Allow the gain at each t to be different, even t vs b-t. Enumerate
    # unconditional sampled pass counts. Do not condition on a known pair.
    rows = []
    for s in range(1, n):
        denom = comb(n, b) * sqrt(s * (n - s))
        rows.append([comb(s, t) * comb(n - s, b - t) * t * (b - t) / denom for t in range(1, b)])
    design = np.array(rows)
    a = np.vstack((design, -design))
    target = np.repeat([1.0, -1.0], n - 1)
    result = linprog(
        [0] * (b - 1) + [1],
        A_ub=np.column_stack((a, -np.ones(len(a)))),
        b_ub=target,
        bounds=[(0 if constrained else None, None)] * (b - 1) + [(0, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success:
        raise ArithmeticError((n, b, result.message))
    return result.fun


def main():
    comparisons = []
    for n in (7, 8, 16, 32, 69, 70, 128):
        for b in range(2, n + 1) if n <= 32 else (4, 5):
            for positive in (False, True):
                rule = (
                    (sign_rule if positive else fit)(n, b)
                    if n <= 32
                    else split_rule(n, b, preserve_sign=positive)
                )
                difference = abs(independent(n, b, positive) - rule.bias)
                if not difference < 1e-8:
                    raise AssertionError((n, b, positive, difference))
                comparisons.append(difference)
    print(f"{len(comparisons)} independent LPs, max absolute gap {max(comparisons):.3g}")


if __name__ == "__main__":
    main()

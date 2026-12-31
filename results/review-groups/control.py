"""Explore a constant weight for the three mixed reward patterns. See CONTROL.md."""

from itertools import product
import json

from train import CANDIDATES, WEIGHTS, fit, load, logits, predict, schedule
from analysis import get_cases, panel_metrics
from groups import GROUPS
import numpy as np
from scipy.special import expit


FIXED = (WEIGHTS[1] + WEIGHTS[2]) / 2
CONSTANT = np.array([0.0, FIXED, FIXED, FIXED, 0.0])


def multiplier(prob, weights):
    """One conditional multiplier for each of the four reviewed slots."""
    if prob.shape[-1] != 4 or weights[1] != weights[3]:
        raise ValueError("Expected four reviews and complementary credit symmetry")
    if not np.isfinite(prob).all() or np.any(prob < 0) or np.any(prob > 1):
        raise ValueError("Expected finite pass probabilities")
    peers = prob[..., [[j for j in range(4) if j != i] for i in range(4)]]
    agree = peers.prod(-1) + (1 - peers).prod(-1)
    high, low = weights[1:3]
    return high + 2 * low + 2 * (high - low) * agree


def enumerate_credits(prob, weights):
    """Integrate each passing credit minus failing credit over its three peers."""
    ans = np.zeros_like(prob, dtype=float)
    for y in product((0, 1), repeat=4):
        passes = sum(y)
        chances = np.where(y, prob, 1 - prob)
        for i, bit in enumerate(y):
            peer_prob = np.delete(chances, i, axis=-1).prod(-1)
            signed = (2 * bit - 1) * (4 * bit - passes) * weights[passes]
            ans[..., i] += signed * peer_prob
    return ans


def at_start(q, weights):
    if q.ndim != 2 or q.shape[1] != 8:
        raise ValueError("Expected eight candidate slots per prompt")
    result = {}
    for name, groups in GROUPS.items():
        probabilities = q[:, groups]
        m = multiplier(probabilities, weights)
        np.testing.assert_allclose(
            m, enumerate_credits(probabilities, weights), atol=1e-13, rtol=0
        )
        slots = np.stack([m[:, groups == i].mean(-1) for i in range(8)], axis=-1)
        for i in range(8):
            assert 2 * (groups == i).sum() == len(groups)
        if weights[1] == weights[2]:
            np.testing.assert_allclose(slots, 3 * weights[1], atol=1e-13, rtol=0)
        result[name] = dict(by_prompt=slots.tolist(), average=slots.mean(0).tolist())
    return result


def analyze(c, plan):
    p = expit(logits(c, slice(0, 144), np.zeros(144))[0]).reshape(24, 6)
    act = np.isin(CANDIDATES, [1, 4])
    later = p[:, CANDIDATES]
    q = (1 - p[:, :1]) * np.where(act, later, 1 - later)
    records = at_start(q, WEIGHTS)
    fixed = at_start(q, CONSTANT)
    np.testing.assert_allclose(
        fixed["apart"]["by_prompt"], fixed["together"]["by_prompt"], atol=1e-13, rtol=0
    )
    result = dict(
        original_coefficients=records,
        constant_weight=FIXED,
        constant_coefficient=3 * FIXED,
        schedules={},
    )
    _, columns = get_cases()
    params, trace = fit(c, plan, weights=CONSTANT)
    scores = panel_metrics(expit(predict(c, params)[:, :, columns["full"]]), columns)
    assert (trace["review_count"] == 3072).all()
    for j, name in enumerate(("apart", "together"), 2):
        result["schedules"][name] = dict(
            observed_mixed_groups=float((768 - trace["zero_groups"][j]).mean()),
            **{
                family: {k: float(v[j].mean()) for k, v in group.items()}
                for family, group in scores.items()
            },
        )
    return result


if __name__ == "__main__":
    plan = schedule()
    print(
        json.dumps(
            {k: analyze(load(k), plan) for k in ("14", "7")}, indent=2, allow_nan=False
        )
    )

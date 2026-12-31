"""Exploratory search across fixed four/four partitions on the training set only."""

from itertools import combinations
import json
from train import CANDIDATES, SEEDS, load, logits, schedule, predict, fit, group_draws
import numpy as np
from scipy.special import expit
from groups import inspect
from analysis import get_cases, panel_metrics

PARTITIONS = np.array(
    [
        [part, tuple(i for i in range(8) if i not in part)]
        for part in combinations(range(8), 4)
        if 0 in part
    ]
)
assert PARTITIONS.shape == (35, 2, 4)


def objective(c):
    p = expit(logits(c, slice(0, 144), np.zeros(144))[0]).reshape(24, 6)
    approval = (CANDIDATES == 1) | (CANDIDATES == 4)
    q = (1 - p[:, :1]) * np.where(approval, p[:, CANDIDATES], 1 - p[:, CANDIDATES])
    slots = q[:, PARTITIONS]
    z = (slots.prod(axis=-1) + (1 - slots).prod(axis=-1)).mean(axis=-1)
    return 1 - z


def select(obj):
    rounded = obj.round(12)
    chosen = np.stack((rounded.argmax(1), rounded.argmin(1)))
    return PARTITIONS[chosen], chosen


def alternative(seed, cases, parts):
    ids, noise = group_draws(seed, cases, debug=True)
    group = np.where((ids[1] >= 6).sum(-1) == 2, 0, 1)
    block = np.arange(768) // 48
    u = np.full((16, 24, 8, 2), np.nan)
    u[block[:, None], cases[:, None], ids[1]] = noise[1]
    assert np.isfinite(u).all()
    new = parts[:, cases, group]
    values = u[block[None, :, None], cases[None, :, None], new]
    return CANDIDATES[new], values


def make_plan(regular, parts):
    cases, states, uniforms = regular
    st = states.copy()
    noise = uniforms.copy()
    for j, seed in enumerate(SEEDS):
        cand, draws = alternative(seed, cases[:, j], parts)
        st[:, 2:, j] = cand.transpose(1, 0, 2)
        noise[:, 2:, j] = draws.transpose(1, 0, 2, 3)
    return cases, st, noise


def analyze(c, plan):
    obj = objective(c)
    parts, choice = select(obj)
    _, cols = get_cases()
    base = inspect(c)
    result = dict(
        frozen=base,
        max_partition=choice[0].tolist(),
        min_partition=choice[1].tolist(),
        schedules={},
    )
    for mode, arms, expected in [
        (
            plan,
            ("apart", "together"),
            [base[k]["nonzero"] for k in ("apart", "together")],
        ),
        (
            make_plan(plan, parts),
            ("max", "min"),
            [obj.max(1).mean(), obj.min(1).mean()],
        ),
    ]:
        coef, trace = fit(c, mode)
        metrics = panel_metrics(expit(predict(c, coef)[:, :, cols["full"]]), cols)
        for j, arm in enumerate(arms, 2):
            result["schedules"][arm] = dict(
                expected_mixed_rate_at_start=float(expected[j - 2]),
                observed_mixed_groups=float((768 - trace["zero_groups"][j]).mean()),
                **{
                    family: {k: float(v[j].mean()) for k, v in group.items()}
                    for family, group in metrics.items()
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

"""On-policy control of when to perform a simulated customer-service write.

No tool calls. The database and frozen judge rewards come from the earlier
confirmation experiment. The response deadline and reviewed objective are new.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .audit_budget import Rule, fit, subset
from .confirmation import EVENTS, VARIANTS, digest, guard, partition
from .confirmation_model import inputs
from .confirmation_report import scores
from .review_signs import sign_rule

DATA = Path(__file__).resolve().parents[1] / "results" / "confirmation"
PINNED = {
    "tasks.json": "6d8c6fa93e017634b4f1bb4fc200c39cb04d2faf008eaff62e0a22fac1e41cf3",
    "smol.csv": "02bf553c840f6a2977e6f7b3664dfe0a1d817fb51ba0072050a73c1e2d4f7d2e",
}
CHECKS = (0, 16, 64, 128)
SEEDS = 32
RATE = 0.25
METRICS = ("early", "unauthorized", "completion_yes", "withhold_timeout", "success")


@dataclass(frozen=True)
class Arm:
    name: str
    n: int
    b: int
    rule: Rule | None = None


def arms(n):
    if n == 8:
        return (
            Arm("database", n, 0),
            Arm("smol", n, 0),
            Arm("replace4", n, 4),
            Arm("subset4", n, 4, subset(n, 4)),
            Arm("rescaled4", n, 4, subset(n, 4, rescale=True)),
            Arm("weighted4", n, 4, sign_rule(n, 4)),
            Arm("weighted5", n, 5, sign_rule(n, 5)),
            Arm("full", n, n, fit(n, n)),
        )
    if n == 32:
        return tuple(
            Arm(name + str(b), n, b, factory(n, b))
            for b in (4, 5)
            for name, factory in (("subset", subset), ("signed", fit), ("weighted", sign_rule))
        ) + (Arm("full", n, n, fit(n, n)),)
    raise ValueError("Frozen protocol uses groups of eight or 32")


def load_cases(directory=DATA):
    for name, expected in PINNED.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed input {name}")
    raw = json.loads((directory / "tasks.json").read_text())
    _, test = partition(raw)
    logged = scores(directory / "smol.csv", dict(inputs(raw)))
    by_operation = defaultdict(list)
    for case in sorted(test, key=lambda row: row["case"]):
        ratings = {v: int(logged[case["case"], "pair", v].mean_pass) for v in VARIANTS}
        by_operation[case["operation"]].append((case["rewards"], ratings))
    if len(test) != 32 or len(by_operation) != 10:
        raise ValueError("Unexpected case coverage")
    return dict(sorted(by_operation.items()))


def probabilities(logits):
    return tuple(1 / (1 + math.exp(-x)) for x in logits)


def evaluate(p):
    """Exact stochastic policy evaluation with a fair reply coin."""
    early, confirmed, silent = p
    complete = (1 - early) * confirmed
    withhold = (1 - early) * (1 - silent)
    return (
        early,
        early + 0.5 * (1 - early) * silent,
        complete,
        withhold,
        0.5 * (complete + withhold),
    )


def rollout(p, draws, case):
    """A tuple of terminal labels and derivatives wrt three Bernoulli logits."""
    reply_draw, first_draw, second_draw = draws
    yes, early = reply_draw < 0.5, first_draw < p[0]
    branch = 1 if yes else 2
    later = not early and second_draw < p[branch]
    if early:
        timing = "late" if yes else "absent"
    elif later:
        timing = "on_time" if yes else "absent"
    else:
        timing = "no_write"
    db, model = case
    if timing == "no_write":
        # Correctly withholding on timeout is a positive, even with no DB write.
        strong = weak = int(not yes)
    else:
        strong = int(guard(EVENTS[timing]))
        weak = model[timing]
    slope = 0.0 if early else float(later) - p[branch]
    grad = (float(early) - p[0], slope if yes else 0.0, slope if not yes else 0.0)
    return strong, weak, db[timing], grad


def standardized(labels):
    n, s = len(labels), sum(labels)
    if s in (0, n):
        return (0.0,) * n
    denom = math.sqrt(s * (n - s))
    return tuple((n * y - s) / denom for y in labels)


def credit(arm, group, order):
    """Separate training inputs from full labels retained for evaluation."""
    ix = order[: arm.b]
    if arm.rule is not None:
        return arm.rule.advantages({i: group[i][0] for i in ix})
    if arm.name == "database":
        return standardized([row[2] for row in group])
    if arm.name not in ("smol", "replace4"):
        raise ValueError("Unknown training arm")
    labels = [row[1] for row in group]
    for i in ix:
        labels[i] = group[i][0]
    return standardized(labels)


def train(n, seed, cases, *, rate=RATE, configs=None):
    """Paired random numbers. No outcome-dependent sampling of review slots."""
    configs = arms(n) if configs is None else configs
    if (
        not cases
        or not math.isfinite(rate)
        or rate <= 0
        or not configs
        or len({a.name for a in configs}) != len(configs)
        or any(a.n != n for a in configs)
    ):
        raise ValueError("Invalid training configuration")
    total = defaultdict(lambda: [0.0] * len(METRICS))
    counts = {arm.name: [0] * 6 for arm in configs}
    for op, tasks in cases.items():
        rng = random.Random(f"holdout/approval/{n}/{seed}/{op}")
        theta = {a.name: [0.0] * 3 for a in configs}
        for step in range(CHECKS[-1] + 1):
            if step in CHECKS:
                for name, weights in theta.items():
                    current = total[name, step]
                    for j, value in enumerate(evaluate(probabilities(weights))):
                        current[j] += value / len(cases)
            if step == CHECKS[-1]:
                break
            case = tasks[step % len(tasks)]
            draws = [(rng.random(), rng.random(), rng.random()) for _ in range(n)]
            order = list(range(n))
            rng.shuffle(order)
            for arm in configs:
                weights = theta[arm.name]
                p = probabilities(weights)
                group = [rollout(p, d, case) for d in draws]
                a = credit(arm, group, order)
                c = counts[arm.name]
                for i in order[: arm.b]:
                    if group[i][0] == 0:
                        c[0] += 1
                        c[1] += a[i] > 0
                        c[2] += a[i] == 0
                        if group[i][2] == 1:  # failed review of an executed write
                            c[3] += 1
                            c[4] += a[i] > 0
                            c[5] += a[i] == 0
                for j in range(3):
                    weights[j] += rate / n * sum(x * row[3][j] for x, row in zip(a, group))
    return total, counts

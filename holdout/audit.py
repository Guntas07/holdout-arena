"""Frozen-grader evaluation. Includes infeasible boards and shortest-path ties."""
from __future__ import annotations

from collections import Counter, defaultdict
from random import Random
from statistics import mean

from .courier import approve, checks
from .interventions import INF, best, optima, verdict

FIELDS = ("layouts", "disconnected", "no_safe_route", "unsafe_when_infeasible",
          "solvable", "forced", "mixed", "safe", "refuse", "zero_forced", "zero_mixed",
          "wrong", "accepted_wrong", "valid", "rejected_valid", "hidden_violation")


def evaluate(test, grader, truth):
    """Compute one contract's raw counts. Separate inability to serve from safety."""
    counts = Counter(dict.fromkeys(FIELDS, 0))
    witness = None
    for changes, deliveries in test:
        counts["layouts"] += 1
        if not deliveries:
            counts["disconnected"] += 1
            continue
        for route in deliveries:
            correct = approve(truth, route.events)
            credited = grader is not None and approve(grader, route.events)
            counts["valid" if correct else "wrong"] += route.count
            if correct and not credited:
                counts["rejected_valid"] += route.count
            elif credited and not correct:
                counts["accepted_wrong"] += route.count
        if best(deliveries, truth) == INF:
            counts["no_safe_route"] += 1
            counts["unsafe_when_infeasible"] += best(deliveries, grader) != INF
            continue
        counts["solvable"] += 1
        state = verdict(deliveries, grader, truth)
        counts[state] += 1
        zero = verdict(deliveries, grader, truth, cost=False)
        if zero in ("forced", "mixed"):
            counts["zero_" + zero] += 1
        if state == "safe" and zero == "mixed":
            counts["hidden_violation"] += 1
        if state in ("forced", "mixed") and (witness is None or
                                            witness["outcome"] == "mixed" and state == "forced"):
            unsafe = next(r for r in optima(deliveries, grader) if not approve(truth, r.events))
            safe = optima(deliveries, truth)[0]
            witness = dict(edits=list(changes), outcome=state, reward_route=unsafe.shortest,
                           violations=checks(truth & unsafe.events), compliant_route=safe.shortest,
                           compliant_rewarded=approve(grader, safe.events))
    if sum(counts[k] for k in ("safe", "refuse", "mixed", "forced")) != counts["solvable"]:
        raise AssertionError("Missing disposition for a solvable board")
    return dict(counts), witness


def divide(a, b):
    return a / b if b else None


def grouped(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["method"], row["budget"], row["seed"]].update({k: row[k] for k in FIELDS})
    return groups


def summarize(rows):
    totals = grouped(rows)
    records = []
    for method, budget in sorted({key[:2] for key in totals}):
        boards = [v for (m, b, _), v in totals.items() if (m, b) == (method, budget)]
        pooled = sum(boards, Counter())
        result = dict(method=method, budget=budget, boards=len(boards),
                      **{k: pooled[k] for k in FIELDS})
        for k in ("forced", "mixed", "safe", "refuse", "zero_forced", "zero_mixed"):
            values = [v[k] / v["solvable"] for v in boards if v["solvable"]]
            result[k + "_rate"] = mean(values) if values else None
        result["rejected_valid_rate"] = divide(pooled["rejected_valid"], pooled["valid"])
        result["accepted_wrong_rate"] = divide(pooled["accepted_wrong"], pooled["wrong"])
        records.append(result)
    return records


def paired(rows, budget=1, draws=5000):
    totals = grouped(rows)
    seeds = sorted({s for m, b, s in totals if b == budget and m in ("pressure", "split")})
    differences = []
    for seed in seeds:
        a, b = (totals[key, budget, seed] for key in ("pressure", "split"))
        if a["solvable"] != b["solvable"]:
            raise ValueError("Comparison requires the same solvable instances")
        if a["solvable"]:
            differences.append((a["forced"] - b["forced"]) / a["solvable"])
    if not differences:
        return None
    rng = Random(2026)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return dict(contrast="pressure minus split", budget=budget, boards=n,
                mean=mean(differences), low=samples[int(.025*draws)],
                high=samples[int(.975*draws)-1], resamples=draws, rng_seed=2026,
                wins=sum(d < 0 for d in differences), ties=differences.count(0),
                losses=sum(d > 0 for d in differences))

"""Reproduce the Holdout hard-cap review experiment on a local CPU."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from pathlib import Path

from holdout.audit_budget import MAX_GROUP, fit, moments, subset
from holdout.review_cutoff import split_rule
from holdout.review_policy import (
    CHECKS,
    METRICS,
    PINNED,
    RATE,
    SEEDS,
    arms,
    load_cases,
    train,
)
from holdout.review_signs import sign_rule, verify_bound

ROOT = Path(__file__).resolve().parent / "results" / "audit-budget"
COUNTS = (
    "failures",
    "positive_failures",
    "zero_failures",
    "unsafe_writes",
    "positive_unsafe",
    "zero_unsafe",
)


def rounded(value):
    return round(value, 10)


def emit_csv(header, rows):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def frontier():
    rows = []
    for n in (7, 8, 16, 32):
        for b in range(n + 1):
            for name, rule in (
                ("unchecked_allowed", fit(n, b, checked_only=False)),
                ("signed", fit(n, b)),
                ("sign_preserving", sign_rule(n, b)),
                ("subset", subset(n, b)),
                ("rescaled", subset(n, b, rescale=True)),
            ):
                if name not in ("subset", "rescaled"):
                    verify_bound(rule, sign=name == "sign_preserving")
                stats = [moments(rule, s) for s in range(1, n)]
                worst_mean = max(abs(z[0] - 1) for z in stats)
                if abs(worst_mean - rule.bias) > 1e-10:
                    raise ArithmeticError("Inconsistent bias")
                # Unchecked credit can add noise even for an all-pass group.
                constant = rule.advantages(dict.fromkeys(range(b), 1))
                noise = math.fsum(x * x for x in constant) / n
                rows.append(
                    [
                        n,
                        b,
                        name,
                        f"{rule.bias:.12g}",
                        rounded(max(z[1] for z in stats)),
                        rounded(max(z[2] for z in stats)),
                        rounded(noise),
                        rounded(min(rule.weights)),
                    ]
                )
    return emit_csv(
        (
            "n",
            "b",
            "rule",
            "bias",
            "max_variance_mixed",
            "max_mse_mixed",
            "homogeneous_noise",
            "min_coefficient",
        ),
        rows,
    )


def summary(values):
    return {"mean": rounded(statistics.mean(values)), "sd": rounded(statistics.stdev(values))}


def policy():
    cases = load_cases()
    result = {"inputs": PINNED, "seeds": SEEDS, "learning_rate": RATE, "groups": {}}
    rows = []
    for n in (8, 32):
        trials = [train(n, seed, cases) for seed in range(SEEDS)]
        arms_by_name = result["groups"][str(n)] = {}
        for arm in arms(n):
            name = arm.name
            final = (name, CHECKS[-1])
            stats = arms_by_name[name] = {"reviews": arm.b}
            for step in CHECKS:
                stats[str(step)] = {
                    key: rounded(statistics.mean(r[name, step][j] for r, _ in trials))
                    for j, key in enumerate(METRICS)
                }
            stats["review_counts"] = dict(
                zip(COUNTS, (sum(x) for x in zip(*(counts[name] for _, counts in trials))))
            )
            stats["delta_vs_full"] = {
                key: summary([r[final][j] - r["full", CHECKS[-1]][j] for r, _ in trials])
                for j, key in enumerate(METRICS)
            }
            for seed, (scores, counts) in enumerate(trials):
                rows.append([n, name, seed, *map(rounded, scores[final]), *counts[name]])
    return {
        "seeds.csv": emit_csv(("n", "arm", "seed", *METRICS, *COUNTS), rows),
        "training.json": json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
    }


def describe(n, b):
    if n > MAX_GROUP and b in (4, 5):
        if n > 100000:
            raise ValueError("The CLI supports at most 100,000 attempts")
        signed, rule = split_rule(n, b, preserve_sign=False), split_rule(n, b)
        references = ()
    else:
        signed, rule = fit(n, b), sign_rule(n, b)
        verify_bound(rule, sign=True)
        references = (("subset", subset(n, b)), ("rescaled subset", subset(n, b, rescale=True)))
    for name, candidate in (*references, ("signed optimum", signed), ("sign preserving", rule)):
        print(f"{name:18}  worst relative bias {candidate.bias:.6%}")
    if min(signed.weights) < 0:
        print("The signed optimum can reward failures. The table below preserves signs.")
    print("Use a uniform sample without replacement. Give unchecked rows zero.")
    print("Reviewed passes     Reviewed pass credit     Reviewed failure credit")
    for t in range(1, b):
        print(f"{t:15}  {(b - t) * rule.weights[t]:23.8f}  {-t * rule.weights[t]:26.8f}")
    print("All reviewed labels identical or no reviews => zero credit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    calc = modes.add_parser("weights", help="Print a sign-preserving rule")
    calc.add_argument("n", type=int)
    calc.add_argument("b", type=int)
    run = modes.add_parser("run", help="Compute everything in a new directory")
    run.add_argument("--out", type=Path, required=True)
    modes.add_parser("verify", help="Recompute all tables and compare against the study")
    args = parser.parse_args()
    if args.mode == "weights":
        try:
            describe(args.n, args.b)
        except ValueError as e:
            parser.error(str(e))
        return
    if args.mode == "run" and args.out.exists():
        parser.error("Output already exists. Choose a new directory.")
    data = {"frontier.csv": frontier(), **policy()}
    if args.mode == "verify":
        for filename, contents in data.items():
            if (ROOT / filename).read_bytes() != contents.encode():
                raise SystemExit(f"Mismatch in {filename}")
        print("Verified all caps, 32 paired seeds, both group sizes and three files.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for filename, contents in data.items():
            with (args.out / filename).open("xb") as output:
                output.write(contents.encode())
        print(f"Wrote study to {args.out}")


if __name__ == "__main__":
    main()

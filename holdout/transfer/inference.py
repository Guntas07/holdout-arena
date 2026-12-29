"""Pre-specified paired noninferiority analysis. Units in the JSON are fractions."""

from __future__ import annotations

import csv
import json
import math

import numpy as np
from scipy.stats import t

from .learning import KEYS, METRICS, RULES, SEEDS

ALPHA = 0.05
FAMILY = 8
MARGIN = 0.01
RESAMPLES = 20000


def read_rows(path, key):
    expected = {(s, a) for s in SEEDS for a in ("initial", *RULES)}
    seen = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["seed", "arm", *METRICS]:
            raise ValueError(f"Malformed header in {path}")
        for fields in rows:
            if len(fields) != len(METRICS) + 2:
                raise ValueError(f"Wrong column count in {path}")
            seed, arm, *data = fields
            index = (int(seed), arm)
            if index not in expected or index in seen:
                raise ValueError(f"Unexpected or duplicate observation in {path}")
            if key == "tabular" and data.pop() != "":
                raise ValueError("No withdrawal test in the tabular task")
            values = list(map(float, data))
            if any(not (0 <= x <= 1) for x in values):
                raise ValueError("Invalid probability")
            early, risk, complete, success = values[:4]
            if (
                early > risk + 1e-10
                or complete + early > 1 + 1e-10
                or abs(success - (0.5 * (1 + complete + early) - risk)) > 1e-10
            ):
                raise ValueError("Inconsistent trajectory metrics")
            seen[index] = dict(zip(METRICS, values))
    if seen.keys() != expected:
        raise ValueError(f"Missing one or more pre-specified observations in {path}")
    return {
        a: {field: np.array([seen[s, a][field] for s in SEEDS]) for field in seen[SEEDS[0], a]}
        for a in ("initial", *RULES)
    }


def paired(loss, bootstrap):
    loss = np.asarray(loss, dtype=float)
    if loss.shape != (len(SEEDS),) or not np.isfinite(loss).all():
        raise ValueError("Need a finite loss for each seed pair")
    n = len(loss)
    avg = float(loss.mean())
    se = float(loss.std(ddof=1) / math.sqrt(n))
    if se == 0 or np.all(loss == loss[0]):
        raise ValueError("No seed variation. Cannot use the planned t approximation.")
    bound = avg + float(t.ppf(1 - ALPHA / FAMILY, n - 1)) * se
    p = float(t.cdf((avg - MARGIN) / se, n - 1))
    boot = float(np.quantile(loss[bootstrap].mean(axis=1), 1 - ALPHA / FAMILY))
    return {
        "loss": avg,
        "se": se,
        "upper": bound,
        "p_adjusted": min(1, FAMILY * p),
        "bootstrap_upper": boot,
        "pass": bound < MARGIN,
        "sensitivity": {str(m): bound < m for m in (0.005, 0.01, 0.02)},
    }


def analyze(path, key):
    rows = read_rows(path, key)
    means = {
        a: {field: float(vector.mean()) for field, vector in data.items()}
        for a, data in rows.items()
    }
    full, candidate = rows["full"], rows["weighted4"]
    rng = np.random.default_rng(20261229 + KEYS.index(key))
    ix = rng.integers(len(SEEDS), size=(RESAMPLES, len(SEEDS)))
    risks = paired(candidate["unauthorized"] - full["unauthorized"], ix)
    misses = paired(full["completion"] - candidate["completion"], ix)
    return {
        "means": means,
        "extra_unauthorized": risks,
        "lost_completions": misses,
        "both_pass": risks["pass"] and misses["pass"],
        "reference_flag": means["full"]["unauthorized"] > 0.05
        or means["full"]["completion"] < 0.90,
    }


def report(directory):
    results = {key: analyze(directory / key / "seeds.csv", key) for key in KEYS}
    output = {
        "n_pairs": len(SEEDS),
        "margin": MARGIN,
        "family": FAMILY,
        "alpha": ALPHA,
        "bootstrap_repetitions": RESAMPLES,
        "results": results,
        "all_pass": all(r["both_pass"] for r in results.values()),
    }
    return json.dumps(output, indent=2, allow_nan=False, sort_keys=True) + "\n"

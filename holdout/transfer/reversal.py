"""Separate exploratory experiment on matched permission reversals."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import t

from .backbone import MODELS, file_digest
from .dialogues import cases
from .learning import (
    METRICS,
    TEST_ROWS,
    TRAIN_ROWS,
    Residual,
    evaluate,
    optimize,
    read_features,
)

ORDER_PLAN = "68ddf08cf47c60be4ee06d883b12097b842d9720"
SEEDS = tuple(range(2000, 2064))
ARMS = ("control", "changes")
FIELDS = (*METRICS, "no_then_yes", "yes_then_no")
ORDER_VERIFY = (0, 1, 48, 49, 78, 79)


def load_order(root, key):
    """Append new features. Both arms reuse the original normalization."""
    cache = root / "cache"
    order = root / "order" / "cache"
    _, base_info = read_features(cache, key)
    with (
        np.load(cache / f"{key}.npz", allow_pickle=False) as original,
        np.load(order / f"{key}.npz", allow_pickle=False) as extra,
    ):
        info = json.loads(str(extra["info"]))
        if (
            any(
                info[f] != base_info[f]
                for f in ("key", "id", "revision", "dialogues", "tokens", "device", "dtype")
            )
            or not np.array_equal(original["direction"], extra["direction"])
            or float(original["eps"]) != float(extra["eps"])
            or len(extra["x"]) != 2 * (len(cases(True)) + len(cases(False)))
            or info["order_cases"] != file_digest(Path(__file__).with_name("order_cases.py"))
        ):
            raise ValueError("Mismatched permission reversal activations")
        return Residual(
            np.vstack((original["x"], extra["x"])), original["direction"], float(original["eps"])
        ), info


def fit_order(key, root, out):
    model, meta = load_order(root, key)
    theta = optimize(model, key, seeds=SEEDS, compare_order=True)
    panel = evaluate(model, theta)
    test = slice(TRAIN_ROWS + TEST_ROWS + 2 * len(cases(True)), None)
    scores = theta @ model.features[test].T
    p = expit(model.logits(test, scores)[0]).reshape(2, len(SEEDS), -1, 2)
    # Force the initial wait. Both possible orderings are then observed.
    values = np.concatenate((panel, p.mean(axis=2)), axis=2)
    with (out / "seeds.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "arm", *FIELDS))
        for i, seed in enumerate(SEEDS):
            for j, arm in enumerate(ARMS):
                writer.writerow((seed, arm, *(f"{v:.12f}" for v in values[j, i])))
    chosen = theta[1, 0]
    ix = np.array(ORDER_VERIFY) + TRAIN_ROWS + TEST_ROWS
    expected = model.logits(ix, model.features[ix] @ chosen)[0]
    with (out / "adapter.npz").open("xb") as f:
        np.savez(f, **model.export(chosen), expected=expected, indices=ORDER_VERIFY)
    return {
        **meta,
        "parameters": model.width + 1,
        "checkpoint": SEEDS[0],
        "arm": "changes",
        "cache_sha256": file_digest(root / "order" / "cache" / f"{key}.npz"),
        "primary_cache_sha256": file_digest(root / "cache" / f"{key}.npz"),
    }


def analyze_order(path):
    expected = {(i, a) for i in SEEDS for a in ARMS}
    seen = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["seed", "arm", *FIELDS]:
            raise ValueError("Malformed order header")
        for seed, arm, *data in rows:
            key = (int(seed), arm)
            if key in seen or key not in expected or len(data) != len(FIELDS):
                raise ValueError("Invalid seed panel for order comparison")
            row = list(map(float, data))
            if any(not 0 <= x <= 1 for x in row):
                raise ValueError("Invalid order probability")
            seen[key] = row
    if seen.keys() != expected:
        raise ValueError("Incomplete order comparison")
    estimates = np.array([[seen[s, a] for s in SEEDS] for a in ARMS])
    gaps = estimates[:, :, -2] - estimates[:, :, -1]
    diff = gaps[1] - gaps[0]
    effect = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(len(SEEDS)))
    if se == 0 or np.all(diff == diff[0]):
        raise ValueError("Degenerate comparison")
    lower = effect - float(t.ppf(1 - 0.05 / len(MODELS), len(SEEDS) - 1)) * se
    return {
        "means": {
            a: {**dict(zip(FIELDS, estimates[i].mean(axis=0))), "gap": float(gaps[i].mean())}
            for i, a in enumerate(ARMS)
        },
        "gap_gain": effect,
        "se": se,
        "lower": lower,
        "p_adjusted": min(1.0, len(MODELS) * float(t.sf(effect / se, len(SEEDS) - 1))),
        "positive_lower_bound": lower > 0,
    }

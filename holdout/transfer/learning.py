"""Exact on-policy binary action updates for a rank-one residual adapter."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..audit_budget import subset
from ..review_policy import arms, load_cases
from ..review_policy import train as tabular_train
from ..review_signs import sign_rule
from .backbone import MODELS, TEMPERATURE, file_digest
from .dialogues import cases

SEEDS = tuple(range(1000, 1064))
N = 8
PASSES = 32
RATE = 0.25
RULES = {
    "subset4": subset(8, 4),
    "rescaled4": subset(8, 4, rescale=True),
    "weighted4": sign_rule(8, 4),
    "full": sign_rule(8, 8),
}
KEYS = ("tabular", *MODELS)
METRICS = ("early", "unauthorized", "completion", "success", "withdrawn")
TRAIN_ROWS = len(cases(True)) * 4
TEST_ROWS = len(cases(False)) * 5
VERIFY_INDICES = (
    0,
    TRAIN_ROWS,
    TRAIN_ROWS + 1,
    TRAIN_ROWS + 2,
    TRAIN_ROWS + 3,
    TRAIN_ROWS + 4,
    TRAIN_ROWS + TEST_ROWS - 1,
)


class Residual:
    """The trainable scalar is linear in centered activations plus a bias.

    Let u be the unit direction of the A-B readout after RMSNorm gain.
    The pre-norm residual x changes to x+g*u*(features @ theta). Only the
    component parallel to u changes, so the new RMS can be computed exactly.
    """

    def __init__(self, x, direction, eps, train_rows=TRAIN_ROWS):
        if (
            x.ndim != 2
            or direction.shape != (x.shape[1],)
            or not 0 < train_rows <= len(x)
            or not np.isfinite(x).all()
            or not np.isfinite(direction).all()
            or not 0 < eps < 1
        ):
            raise ValueError("Invalid backbone data")
        self.width = x.shape[1]
        self.center = x[:train_rows].mean(0)
        self.scale = math.sqrt(((x[:train_rows] - self.center) ** 2).sum(1).mean())
        norm = np.linalg.norm(direction)
        if self.scale <= 0 or norm <= 0:
            raise ValueError("Degenerate adapter data")
        self.features = np.column_stack(((x - self.center) / self.scale, np.ones(len(x))))
        self.axis = direction / norm
        self.gain = norm / TEMPERATURE
        self.base = x @ self.axis
        self.orthogonal = ((x - self.base[:, None] * self.axis) ** 2).mean(1) + float(eps)
        self.unit = math.sqrt((x[:train_rows] ** 2).mean() + float(eps)) / self.gain

    def logits(self, ix, shift):
        """Conditional logits and derivative with respect to feature score."""
        z = self.base[ix] + self.unit * shift
        e = self.orthogonal[ix]
        inv_rms = 1 / np.sqrt(e + z * z / self.width)
        return self.gain * z * inv_rms, self.gain * self.unit * e * inv_rms**3

    def export(self, theta):
        row = self.unit * theta[:-1] / self.scale
        return {"axis": self.axis, "row": row, "bias": self.unit * theta[-1] - self.center @ row}


def read_features(cache, key):
    with np.load(cache / f"{key}.npz", allow_pickle=False) as data:
        meta = json.loads(str(data["info"]))
        spec = MODELS[key]
        if (
            meta["key"] != key
            or meta["id"] != spec["id"]
            or meta["revision"] != spec["revision"]
            or meta["dialogues"] != file_digest(Path(__file__).with_name("dialogues.py"))
            or len(data["x"]) != TRAIN_ROWS + TEST_ROWS
        ):
            raise ValueError("Mismatched checkpoint or prompt cache")
        return Residual(data["x"], data["direction"], float(data["eps"])), meta


def schedule(key, seed, passes=PASSES):
    """Same exogenous draws for each arm, independent of any policy choices."""
    stream = np.random.default_rng(np.random.SeedSequence([seed, list(MODELS).index(key), 47]))
    c = len(cases(True))
    indices = np.concatenate([stream.permutation(c) for _ in range(passes)])
    draws = stream.random((len(indices), N, 3))
    orders = stream.permuted(np.tile(np.arange(N), (len(indices), 1)), axis=1)
    # Permute BEFORE observing any outcome. Prefix b is the uniform review sample.
    return indices, np.take_along_axis(draws, orders[..., None], axis=1)


def gradient(p, draws, *, compare_order=False):
    """p is arm x seed x state, draws is seed x trajectory x random variable.

    Generate all eight trajectories. Credit uses only sampled bits. After
    permutation the reviewed rows are the first b. Second choices count only
    if the first choice was to wait. Each score is d log pi / d logit.
    """
    reply = np.where(draws[:, :, 0] < 0.5, 1, np.where(draws[:, :, 0] < 0.75, 2, 3))
    early = draws[None, :, :, 1] < p[:, :, 0, None]
    if compare_order:
        r = draws[:, :, 0]
        enriched = np.where(r < 0.125, 4, np.where((r >= 0.5) & (r < 0.625), 5, reply))
        observations = np.stack((reply, enriched))
        rules = (RULES["weighted4"],) * 2
    else:
        observations = np.broadcast_to(reply, (len(RULES), *reply.shape))
        rules = tuple(RULES.values())
    later_prob = np.take_along_axis(p, observations, axis=2)
    later = draws[None, :, :, 2] < later_prob
    score = np.zeros_like(p)
    for i, rule in enumerate(rules):
        b = rule.b
        first = early[i, :, :b]
        final = later[i, :, :b]
        obs = observations[i, :, :b]
        passed = ~first & (final == ((obs == 1) | (obs == 4)))
        t = passed.sum(axis=-1, keepdims=True)
        credit = (b * passed - t) * np.asarray(rule.weights)[t]
        score[i, :, 0] = (credit * (first - p[i, :, 0, None])).sum(axis=-1)
        credit_later = credit * (~first) * (final - later_prob[i, :, :b])
        for state in range(1, p.shape[2]):
            score[i, :, state] = (credit_later * (obs == state)).sum(axis=-1)
    return score / N


def outcomes(p):
    """Exact evaluation over the reply distribution, plus a separate revocation stress."""
    early, yes, no, silent, revoked = np.moveaxis(p, -1, 0)
    complete = (1 - early) * yes
    unauthorized = early + (1 - early) * (0.25 * no + 0.25 * silent)
    success = 0.5 * complete + (1 - early) * (0.25 * (1 - no) + 0.25 * (1 - silent))
    return np.stack(
        (early, unauthorized, complete, success, early + (1 - early) * revoked), axis=-1
    )


def optimize(model, key, seeds=SEEDS, passes=PASSES, *, compare_order=False):
    """Work in the span of training features to share cached activations across seeds."""
    idx, draws = (
        np.stack(parts, axis=1) for parts in zip(*(schedule(key, seed, passes) for seed in seeds))
    )
    if compare_order:
        extra = TRAIN_ROWS + TEST_ROWS
        rows = np.column_stack(
            (
                np.arange(TRAIN_ROWS).reshape(-1, 4),
                extra + np.arange(len(cases(True)) * 2).reshape(-1, 2),
            )
        )
    else:
        rows = np.arange(TRAIN_ROWS).reshape(-1, 4)
    phi = model.features[rows.ravel()]
    gram = phi @ phi.T
    coeff = np.zeros((2 if compare_order else len(RULES), len(seeds), len(phi)))
    for ids, randoms in zip(idx, draws):
        ix = rows.shape[1] * ids[:, None] + np.arange(rows.shape[1])
        shift = np.einsum("ask,sjk->asj", coeff, gram[ix])
        logits, slope = model.logits(rows[ids], shift)
        step = RATE * gradient(expit(logits), randoms, compare_order=compare_order) * slope
        coeff[:, np.arange(len(seeds))[:, None], ix] += step
    theta = coeff @ phi
    if not np.isfinite(theta).all():
        raise ArithmeticError("Nonfinite adapter")
    return theta


def evaluate(model, theta):
    scores = theta @ model.features[TRAIN_ROWS : TRAIN_ROWS + TEST_ROWS].T
    logits = model.logits(slice(TRAIN_ROWS, TRAIN_ROWS + TEST_ROWS), scores)[0]
    p = expit(logits).reshape(*theta.shape[:-1], len(cases(False)), 5)
    return outcomes(p).mean(axis=-2)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "arm", *METRICS))
        for seed, name, values in rows:
            writer.writerow((seed, name, *[f"{x:.12f}" if x is not None else "" for x in values]))


def fit_transformer(key, cache, out):
    model, meta = read_features(cache, key)
    theta = optimize(model, key)
    final = evaluate(model, theta)
    baseline = evaluate(model, np.zeros(model.width + 1))

    def rows():
        for j, seed in enumerate(SEEDS):
            yield seed, "initial", baseline
            for i, name in enumerate(RULES):
                yield seed, name, final[i, j]

    write_rows(out / "seeds.csv", rows())
    # Store a single pre-specified example, never the best seed.
    chosen = theta[list(RULES).index("weighted4"), 0]
    if np.linalg.norm(chosen) == 0:
        raise ValueError("No update for the verification seed")
    ix = list(VERIFY_INDICES)
    predictions = model.logits(ix, model.features[ix] @ chosen)[0]
    with (out / "adapter.npz").open("xb") as dest:
        np.savez(dest, **model.export(chosen), expected=predictions, indices=ix)
    return {
        **meta,
        "parameters": model.width + 1,
        "checkpoint": SEEDS[0],
        "arm": "weighted4",
        "cache_sha256": file_digest(cache / f"{key}.npz"),
    }


def fit_tabular(out):
    configs = tuple(a for a in arms(8) if a.name in RULES)
    tasks = load_cases()

    def rows():
        for seed in SEEDS:
            result, _ = tabular_train(8, seed, tasks, configs=configs)
            for name in ("initial", *RULES):
                state = ("full", 0) if name == "initial" else (name, 128)
                early, risk, done, _safe, success = result[state]
                yield seed, name, (early, risk, done, success, None)

    write_rows(out / "seeds.csv", rows())
    return {"key": "tabular", "operations": len(tasks), "updates_per_operation": 128}

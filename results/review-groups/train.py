"""On-policy Holdout updates from the inner products of fixed activations."""

from __future__ import annotations
import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(3000, 3064))
ARMS = ("ordinary", "mixed", "apart", "together")
# t is the number of passing trajectories out of the four reviewed
WEIGHTS = np.array(
    [0.0, 1.7099373263030617, 0.7450705003415448, 1.7099373263030617, 0.0]
)
# pending=0, yes=1, no=2, timeout=3, no then yes=4, yes then no=5
CANDIDATES = np.array([1, 1, 1, 2, 3, 3, 4, 5], dtype=np.int8)


def group_draws(seed, case, debug=False):
    """Couple eight reviewed slots across two visits to the same prompt.
    Action draws for the unreviewed complement never enter the gradient.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 47, 813]))
    shape = (16, 24)

    def shuffle(values):
        return rng.permuted(np.broadcast_to(values, (*shape, len(values))), axis=2)

    base = shuffle(np.arange(6))
    a, b = shuffle(np.array([6, 7])).transpose(2, 0, 1)
    grouped = np.concatenate(
        (base[:, :, :3], a[:, :, None], base[:, :, 3:], b[:, :, None]), axis=2
    )
    joint = grouped.copy()
    joint[:, :, [2, 7]] = joint[:, :, [7, 2]]
    slot_ids = np.stack((grouped, joint), axis=0).reshape(2, 16, 24, 2, 4)
    coin = rng.integers(0, 2, size=shape, dtype=np.int8)
    block = np.arange(768) // 48
    visit = (np.arange(768) // 24) % 2
    half = visit ^ coin[block, case]
    chosen = slot_ids[:, block, case, half]
    noise = rng.random((*shape, 8, 2))
    values = noise[block[None, :, None], case[None, :, None], chosen]
    if debug:
        return chosen, values
    return CANDIDATES[chosen], values


def one_seed(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 47]))
    case = np.concatenate([rng.permutation(24) for _ in range(32)])
    draws = rng.random((768, 8, 3))
    slots = rng.permuted(np.tile(np.arange(8), (768, 1)), axis=1)
    sampled = draws[np.arange(768)[:, None], slots[:, :4]]
    r = sampled[:, :, 0]
    ordinary = np.where(r < 0.5, 1, np.where(r < 0.75, 2, 3))
    mixed = np.where(r < 0.125, 4, np.where((r >= 0.5) & (r < 0.625), 5, ordinary))
    extra, noise = group_draws(seed, case)
    typ = np.concatenate((np.stack((ordinary, mixed)), extra)).astype(np.int8)
    u = np.concatenate((np.broadcast_to(sampled[:, :, 1:], (2, 768, 4, 2)), noise))
    return case, typ, u


def schedule(seeds=SEEDS):
    cases, ids, noise = zip(*(one_seed(s) for s in seeds))
    return (
        np.stack(cases, 1),
        np.stack(ids, 2).transpose(1, 0, 2, 3),
        np.stack(noise, 2).transpose(1, 0, 2, 3, 4),
    )


def logits(c, idx, shift):
    z = c["base"][idx] + c["unit"] * shift
    rest = c["orthogonal"][idx]
    inv = 1 / np.sqrt(rest + z * z / c["width"])
    return c["gain"] * z * inv, c["gain"] * c["unit"] * rest * inv**3


def load(size):
    with np.load(HERE / "models" / size / "cache.npz", allow_pickle=False) as f:
        c = dict(f)
    if c["gram"].shape != (546, 144) or not all(
        np.isfinite(x).all() for x in c.values()
    ):
        raise ValueError("invalid numeric cache")
    np.testing.assert_allclose(c["gram"][:144], c["gram"][:144].T, atol=1e-13)
    return c


def fit(c, plan, *, weights=WEIGHTS):
    nseed = plan[0].shape[1]
    arm = np.arange(4)[:, None, None]
    seed = np.arange(nseed)[None, :, None]
    coeff = np.zeros((4, nseed, 144))
    track = {
        k: np.zeros((4, nseed), dtype=int)
        for k in (
            "zero_groups",
            "bad_withdrawals",
            "uncredited_bad_withdrawals",
            "pair_groups",
            "early_count",
            "review_count",
            "all_pass",
            "all_fail",
        )
    }
    for case, state, u in zip(*plan, strict=True):
        ix = 6 * case[:, None] + np.arange(6)
        z, d = logits(c, ix, np.einsum("abk,bik->abi", coeff, c["gram"][ix]))
        p = expit(z)
        early = u[:, :, :, 0] < p[:, :, 0, None]
        later_prob = p[arm, seed, state]
        execute = u[:, :, :, 1] < later_prob
        passed = (~early) & (execute == ((state == 1) | (state == 4)))
        t = passed.sum(-1, keepdims=True)
        credit = (4 * passed - t) * weights[t]
        score = np.zeros_like(p)
        score[:, :, 0] = np.sum(credit * (early - p[:, :, 0, None]), axis=-1)
        np.add.at(score, (arm, seed, state), credit * (~early) * (execute - later_prob))
        coeff[arm, seed, ix] += 0.25 / 8 * score * d
        zero = (t == 0) | (t == 4)
        bad = (state == 5) & (~early) & execute
        track["zero_groups"] += zero[:, :, 0]
        track["all_pass"] += t[:, :, 0] == 4
        track["all_fail"] += t[:, :, 0] == 0
        track["bad_withdrawals"] += bad.sum(-1)
        track["uncredited_bad_withdrawals"] += (bad & zero).sum(-1)
        track["pair_groups"] += (state == 5).any(-1) & (state == 4).any(-1)
        track["early_count"] += early.sum(-1)
        track["review_count"] += state.shape[-1]
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite adapter")
    return coeff, track


def predict(c, coeff):
    return logits(c, slice(None), coeff @ c["gram"].T)[0]

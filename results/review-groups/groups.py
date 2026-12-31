"""Exact chance a fixed policy gives a four-review group a nonzero reward contrast."""

from itertools import combinations
import json
from train import CANDIDATES, load, logits
import numpy as np
from scipy.special import expit

GROUPS = {
    name: np.array(
        [
            pick
            for pick in combinations(range(8), 4)
            if sum(i >= 6 for i in pick) in counts
        ]
    )
    for name, counts in (("apart", (1,)), ("together", (0, 2)))
}


def fixed(p):
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or p.shape[-1] != 6:
        raise ValueError("Expected six probabilities")
    approval = (CANDIDATES == 1) | (CANDIDATES == 4)
    q = (1 - p[..., :1]) * np.where(
        approval, p[..., CANDIDATES], 1 - p[..., CANDIDATES]
    )
    output = {}
    for key, groups in GROUPS.items():
        chance = q[..., groups]
        all_pass = np.prod(chance, axis=-1).mean(-1)
        all_fail = np.prod(1 - chance, axis=-1).mean(-1)
        output[key] = dict(
            all_pass=all_pass, all_fail=all_fail, nonzero=1 - all_pass - all_fail
        )
    return output


def inspect(c):
    base = expit(logits(c, slice(0, 144), np.zeros(144))[0]).reshape(24, 6)
    diag = fixed(base)
    out = {
        k: {metric: float(v.mean()) for metric, v in rec.items()}
        for k, rec in diag.items()
    }
    out["nonzero_change_per_prompt"] = (
        diag["together"]["nonzero"] - diag["apart"]["nonzero"]
    ).tolist()
    out["mean_pending_execute"] = float(base[:, 0].mean())
    return out


if __name__ == "__main__":
    print(json.dumps({size: inspect(load(size)) for size in ["14", "7"]}, indent=2))

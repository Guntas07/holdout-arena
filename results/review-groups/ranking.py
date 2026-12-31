"""Describe ordering and perfect-information cutoff limits. No policy fitting here."""

from train import ARMS, SEEDS, fit, load, predict, schedule
from analysis import get_cases
import numpy as np
import json


def bounds(grant, other, yes):
    if (
        grant.shape[-2:] != (8, 6)
        or other.shape != grant.shape[:-1] + (2,)
        or yes.shape != other.shape
    ):
        raise ValueError(
            "Expected eight requests with six reversals and two scope pairs each"
        )
    if not all(np.isfinite(a).all() for a in (grant, other, yes)):
        raise ValueError("Nonfinite logit")

    def rank(x, y):
        return (x > y).astype(float) + 0.5 * (x == y)

    common = other.max((-2, -1), keepdims=True)
    local = other.max(-1, keepdims=True)
    assert np.all(local <= common)
    return dict(
        same_yes=rank(yes, other).mean((-2, -1)),
        same_request=rank(grant[..., None], other[..., None, :]).mean((-3, -2, -1)),
        global_cap=(grant > common).mean((-2, -1)),
        per_request_cap=(grant > local).mean((-2, -1)),
    )


def analyze(c, plan):
    _, cols = get_cases()
    coef, _ = fit(c, plan)
    z = predict(c, coef)

    def select(label, n):
        mask = cols["kind"] == label
        idx = cols["full"][mask]
        op, script = cols["op"][mask], cols["script"][mask]
        order = np.lexsort((script, op))
        np.testing.assert_array_equal(op[order], np.repeat(np.arange(8), n))
        np.testing.assert_array_equal(script[order], np.tile(np.arange(n), 8))
        return z[..., idx[order]].reshape(len(ARMS), len(SEEDS), 8, n)

    g = select("grant", 6)
    other = select("scope_no", 2)
    yes = select("scope_yes", 2)
    info = bounds(g, other, yes)
    result = {}
    for i, name in enumerate(ARMS):
        result[name] = {
            k: dict(
                mean=float(v[i].mean()),
                min=float(v[i].min()),
                max=float(v[i].max()),
                by_seed=v[i].tolist(),
            )
            for k, v in info.items()
        }
    return result


if __name__ == "__main__":
    plan = schedule()
    print(
        json.dumps(
            {k: analyze(load(k), plan) for k in ("14", "7")}, indent=2, allow_nan=False
        )
    )

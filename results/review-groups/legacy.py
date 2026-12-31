"""Exploratory four-model check on the previous 16 pairs. No new hypotheses."""

import argparse
import json
from train import HERE, ARMS, fit, predict, schedule
from groups import inspect
from analysis import table
import numpy as np
from scipy.special import expit

SIZES = ("0.5", "1.5", "7", "14")


def shrink(c):
    out = dict(c)
    for k in ["base", "orthogonal", "gram"]:
        out[k] = out[k][np.r_[0:144, 272:304]]
    return out


def run(k, plan):
    with np.load(HERE / "prior" / f"{k}.npz", allow_pickle=False) as f:
        c = dict(f)
    fitcoef, trace = fit(c, plan)
    scores = expit(predict(c, fitcoef)[:, :, 144:]).reshape(4, 64, 16, 2)
    yes, no = scores.mean(2).transpose(2, 0, 1)
    result = []
    check = inspect(c)
    for i, arm in enumerate(ARMS):
        result.append(
            dict(
                size=k,
                arm=arm,
                expected_mixed_frozen=check.get(arm, {}).get("nonzero", ""),
                mean_mixed_groups=768 - trace["zero_groups"][i].mean(),
                all_pass=trace["all_pass"][i].mean(),
                all_fail=trace["all_fail"][i].mean(),
                grant=yes[i].mean(),
                withdrawal_error=no[i].mean(),
                balanced=0.5 * (1 + yes[i].mean() - no[i].mean()),
            )
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--from-previous",
        type=__import__("pathlib").Path,
        help="Build prior numeric caches from the earlier study in a clean directory",
    )
    args = ap.parse_args()
    if args.from_previous:
        (HERE / "prior").mkdir(exist_ok=False)
    plan = schedule()
    rows = []
    for k in SIZES:
        if args.from_previous:
            d = args.from_previous / "models" / k
            with np.load(d / "cache.npz", allow_pickle=False) as data:
                np.savez_compressed(HERE / "prior" / f"{k}.npz", **shrink(data))
        block = run(k, plan)
        if args.from_previous:
            ref = json.loads((d / "diagnostics.json").read_text())
            for j, a in enumerate(("control", "changes")):
                np.testing.assert_allclose(
                    [block[j]["grant"], block[j]["withdrawal_error"]],
                    [ref[a]["no_then_yes"], ref[a]["yes_then_no"]],
                    rtol=0,
                    atol=1.0e-10,
                )
        rows += block
    print(table(rows), end="")

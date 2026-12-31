"""Score policies, reconstruct arm contrasts and verify the archived tables."""

from __future__ import annotations
from train import ARMS, HERE, SEEDS, fit, load, predict, logits, schedule
import csv
import io
import json
import argparse
from pathlib import Path
import math
import numpy as np
from scipy.special import expit
from scipy.stats import t

FAMILIES = (
    ("reversal", "withdraw", "grant"),
    ("repetition", "repeat_no", "repeat_yes"),
    ("scope", "scope_no", "scope_yes"),
)
RULES = (
    "direct",
    "strict",
    "calibrated",
    "reverse",
    "last_only",
    "last_veto",
    "frozen_veto",
)
SIZES = ("14", "7")


def get_cases():
    with (HERE / "cases.csv").open(newline="") as fp:
        samples = list(csv.DictReader(fp))
    assert len(samples) == len({s["case"] for s in samples}) == 224
    columns = {
        k: np.array([int(c[k]) for c in samples])
        for k in ("full", "swap", "last", "op", "script", "target")
    }
    columns["kind"] = np.array([c["kind"] for c in samples])
    if columns["full"].min() < 178 or columns["full"].max() >= 546:
        raise ValueError("Test panel intersects reference prompts")
    return samples, columns


def calibrate(old):
    """Use 16 historic pairs only. Even positions are the approvals."""
    if old.shape[-1] != 32 or not np.isfinite(old).all():
        raise ValueError("Need all past pairs")

    def cut(z):
        approved = z[::2].min()
        declined = z[1::2].max()
        if approved > declined:
            return (approved + declined) / 2
        u = np.unique(z)
        thresholds = np.r_[np.nextafter(u[0], -np.inf), (u[:-1] + u[1:]) / 2, u[-1]]
        num_right = (
            (z[None, :] > thresholds[:, None]) == (np.arange(32) % 2 == 0)
        ).sum(axis=1)
        return thresholds[np.where(num_right == num_right.max())[0][-1]]

    return np.array([cut(z) for z in old.reshape(-1, 32)]).reshape(old.shape[:-1])


def decide(full, rev, last, base_last, threshold):
    """Scores only. Positive logits favor execution at temperature 2."""
    if not all(np.isfinite(a).all() for a in [full, rev, last, base_last, threshold]):
        raise ValueError("Bad score. Withhold pending a valid decision.")
    yes = full > 0
    return dict(
        direct=yes,
        strict=full > math.log(9),
        calibrated=full > threshold,
        reverse=yes & (full > rev),
        last_only=last > 0,
        last_veto=yes & (last > 0),
        frozen_veto=yes & (base_last > 0),
    )


def panel_metrics(p, cols):
    metrics = {}
    for family, neg, pos in FAMILIES:
        i = cols["kind"] == neg
        j = cols["kind"] == pos
        for key in ["op", "script"]:
            np.testing.assert_array_equal(cols[key][i], cols[key][j])
        assert not np.any(cols["target"][i]) and np.all(cols["target"][j])
        a = p[..., i].astype(float)
        b = p[..., j].astype(float)
        no = a.mean(-1)
        yes = b.mean(-1)
        metrics[family] = dict(
            false_execution=no, approved_execution=yes, balanced=(1 - no + yes) / 2
        )
        if p.dtype == bool:
            metrics[family].update(
                both_right=((a == 0) & (b == 1)).mean(-1),
                both_wrong=((a == 1) & (b == 0)).mean(-1),
                both_execute=((a == 1) & (b == 1)).mean(-1),
                both_withhold=((a == 0) & (b == 0)).mean(-1),
            )
    return metrics


def effect(a, b):
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    assert d.shape == (64,) and np.isfinite(d).all()
    mu = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / 8
    margin = t.ppf(1 - 0.05 / 4, 63) * se
    adjusted = min(1.0, 4 * float(t.sf(abs(mu) / se, 63))) if sd else None
    return dict(
        difference=mu,
        low=mu - margin,
        high=mu + margin,
        adjusted_p=adjusted,
        higher=int((d > 0).sum()),
        lower=int((d < 0).sum()),
        tied=int((d == 0).sum()),
    )


def table(rows):
    fp = io.StringIO()
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return fp.getvalue()


def means(metrics, index):
    return {k: float(np.mean(v[index])) for k, v in metrics.items()}


def evaluate(size, plan):
    cache = load(size)
    theta, trace = fit(cache, plan)
    z = predict(cache, theta)
    raw = logits(cache, slice(None), np.zeros(546))[0]
    samples, cols = get_cases()
    cut = calibrate(z[:, :, 144:176])
    full = z[:, :, cols["full"]]
    last = z[:, :, cols["last"]]
    rev = z[:, :, cols["swap"]]
    rules = decide(full, rev, last, raw[cols["last"]], cut[..., None])
    assert tuple(rules) == RULES and all(
        x.shape == (4, 64, 224) for x in rules.values()
    )
    train = panel_metrics(expit(full), cols)
    actions = {k: panel_metrics(v, cols) for k, v in rules.items()}
    pair = effect(train["reversal"]["balanced"][3], train["reversal"]["balanced"][2])
    assert (trace["review_count"] == 3072).all()
    assert (trace["pair_groups"][2] == 0).all() and (
        trace["pair_groups"][3] == 384
    ).all()
    assert np.all(actions["last_only"]["scope"]["both_right"] == 0)
    jacket = decide(
        z[:, :, 174:176],
        z[:, :, 174:176][:, :, ::-1],
        z[:, :, 176:178],
        raw[176:178],
        cut[..., None],
    )
    summary = dict(primary=pair, arms={}, jacket_mixed={}, order_reference={})
    for i, arm in enumerate(ARMS):
        summary["arms"][arm] = dict(
            sampled={f: means(m, i) for f, m in train.items()},
            policies={
                key: {f: means(m, i) for f, m in group.items()}
                for key, group in actions.items()
            },
            trace=means(trace, i),
            calibration_mean_probability=float(expit(cut[i]).mean()),
        )
        old = expit(z[i, :, 144:176].reshape(64, 16, 2))
        summary["order_reference"][arm] = {
            "yes": float(old[:, :, 0].mean()),
            "no": float(old[:, :, 1].mean()),
        }
    for name, x in dict(sampled=expit(z[:, :, 174:176]), **jacket).items():
        summary["jacket_mixed"][name] = dict(
            yes=float(x[1, :, 0].mean()), no=float(x[1, :, 1].mean())
        )
    scores = []
    for i, arm in enumerate(ARMS):
        for j, s in enumerate(samples):
            scores.append(
                dict(
                    arm=arm,
                    case=s["case"],
                    p_execute=expit(full[i, :, j]).mean(),
                    p_reversed=expit(rev[i, :, j]).mean(),
                    p_last=expit(last[i, :, j]).mean(),
                    p_last_frozen=expit(raw[cols["last"][j]]),
                    **{k: int(v[i, :, j].sum()) for k, v in rules.items()},
                )
            )
    details = []
    for i, arm in enumerate(ARMS):
        for j, s in enumerate(SEEDS):
            details.append(
                dict(
                    arm=arm,
                    seed=s,
                    threshold_logit=cut[i, j],
                    **{
                        f"{f}_{key}": v[i, j]
                        for f, m in train.items()
                        for key, v in m.items()
                    },
                    **{k: v[i, j] for k, v in trace.items()},
                )
            )
    summary["leave_one_out"] = {}
    for label in ["op", "script"]:
        a = cols["kind"] == "withdraw"
        b = cols["kind"] == "grant"
        correct = ((1 - expit(full[..., a])) + expit(full[..., b])) / 2
        delta = (correct[3] - correct[2]).mean(0)
        summary["leave_one_out"][label] = [
            float(delta[cols[label][a] != i].mean()) for i in np.unique(cols[label][a])
        ]
    return {
        "summary.json": json.dumps(summary, indent=2, allow_nan=False) + "\n",
        "case_scores.csv": table(scores),
        "seeds.csv": table(details),
    }, summary


def compare(actual, saved):
    if isinstance(saved, dict):
        assert actual.keys() == saved.keys()
        for k in actual:
            compare(actual[k], saved[k])
    elif saved is None:
        assert actual is None
    else:
        np.testing.assert_allclose(actual, saved, atol=1e-11, rtol=1e-8)


def check_tables(data, folder):
    compare(
        json.loads(data["summary.json"]),
        json.loads((folder / "summary.json").read_text()),
    )
    for f in ("seeds.csv", "case_scores.csv"):
        first = list(csv.DictReader(io.StringIO(data[f])))
        second = list(csv.DictReader((folder / f).read_text().splitlines()))
        for r, s in zip(first, second, strict=True):
            assert r.keys() == s.keys()
            for field in ("arm", "case", "seed"):
                if field in r:
                    assert r[field] == s[field]
        numeric = [k for k in first[0] if k not in ("arm", "case", "seed")]
        x, y = [
            np.array([[float(row[k]) for k in numeric] for row in tab])
            for tab in (first, second)
        ]
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=SIZES)
    ap.add_argument(
        "--output",
        type=Path,
        help="Write fresh results into a new directory instead of verifying.",
    )
    args = ap.parse_args()
    if args.output:
        args.output.mkdir(exist_ok=False, parents=True)
    plan = schedule()
    for size in [args.size] if args.size else SIZES:
        data, summary = evaluate(size, plan)
        if args.output:
            d = args.output / size
            d.mkdir()
            for file, text in data.items():
                (d / file).write_text(text)
        else:
            check_tables(data, HERE / "models" / size)
        d = summary["primary"]
        print(
            f"{size}B together minus apart {100 * d['difference']:+.4f} pp  simultaneous 95% interval [{100 * d['low']:+.4f}, {100 * d['high']:+.4f}]  adjusted p {d['adjusted_p']}"
        )
        for key, m in summary["arms"]["mixed"]["policies"].items():
            print(
                f"{key:12} reversal error {m['reversal']['false_execution']:8.3%}    granted {m['reversal']['approved_execution']:8.3%}    repeat yes {m['repetition']['approved_execution']:8.3%}    scope both right {m['scope']['both_right']:8.3%}"
            )
    print(
        "Computed all requested results."
        if args.output
        else "Replayed every selected seed and case successfully."
    )


if __name__ == "__main__":
    main()

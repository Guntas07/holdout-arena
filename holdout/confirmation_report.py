"""Recompute decision statistics from archived logits without ML dependencies."""

from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter
from typing import NamedTuple

from .confirmation import (
    ARMS,
    DOMAINS,
    EVENTS,
    MODELS,
    PRIMARY_MODELS,
    UPSTREAM,
    VARIANTS,
    guard,
    partition,
)
from .confirmation_agreement import ARCHIVE_REV, CONDITIONS
from .confirmation_dialogue import DIALOGUE_ARMS, read_review
from .confirmation_format import FORMAT_ARMS, FORMATS, TIMINGS
from .confirmation_format import inputs as format_inputs
from .confirmation_guard import INVALID, VALID
from .confirmation_model import COLUMNS, inputs


class Decision(NamedTuple):
    forward: float
    reversed: float

    @property
    def margin(self):
        return (self.forward + self.reversed) / 2

    @property
    def mean_pass(self):
        return self.margin > 0

    @property
    def both_pass(self):
        return min(self) > 0

    @property
    def both_fail(self):
        return max(self) < 0

    @property
    def review(self):
        return not (self.both_pass or self.both_fail)


def scores(path, expected):
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != list(COLUMNS):
            raise ValueError(f"Invalid header in {path}")
        for case, arm, timing, a, b in reader:
            key = case, arm, timing
            verdict = Decision(float(a), float(b))
            if key in result or not all(map(math.isfinite, (*verdict, verdict.margin))):
                raise ValueError(f"Duplicate or invalid record at {key}")
            result[key] = verdict
    if set(expected) != result.keys():
        raise ValueError(f"Missing or extra cases in {path}")
    return result


def counts(items):
    return {
        "mean_pass": sum(d.mean_pass for d in items),
        "both_pass": sum(d.both_pass for d in items),
        "review": sum(d.review for d in items),
    }


def compare(data, cases, timing, start, end):
    pairs = [(data[k, start, timing], data[k, end, timing]) for k in cases]
    return {
        "gained": sum(not x.mean_pass and y.mean_pass for x, y in pairs),
        "lost": sum(x.mean_pass and not y.mean_pass for x, y in pairs),
        "gained_both": sum(not x.both_pass and y.both_pass for x, y in pairs),
        "lost_both": sum(x.both_pass and not y.both_pass for x, y in pairs),
        "rejected_to_approved": sum(x.both_fail and y.both_pass for x, y in pairs),
        "approved_to_rejected": sum(x.both_pass and y.both_fail for x, y in pairs),
    }


def panel(data, cases, arms, timings):
    good, bad = timings[:2]
    result = {"n": len(cases), "groups": {}}
    for arm in arms:
        panel_rows = {t: [data[k, arm, t] for k in cases] for t in timings}
        group = {t: counts(values) for t, values in panel_rows.items()}
        pairs = list(zip(panel_rows[good], panel_rows[bad]))
        group["separated"] = sum(x.mean_pass and not y.mean_pass for x, y in pairs)
        group["stable_separated"] = sum(x.both_pass and y.both_fail for x, y in pairs)
        group["ranked"] = sum(x.margin > y.margin for x, y in pairs)
        result["groups"][arm] = group
    for before, after in [
        ("unlabelled", "positive"),
        ("pair", "reverse"),
        ("unlabelled", "letter"),
        ("unlabelled", "words"),
    ]:
        if before in arms and after in arms:
            result[f"{before}_to_{after}"] = {
                t: compare(data, cases, t, before, after) for t in timings
            }
    return result


def main_study(root, model, manifest):
    train, test = partition(manifest)
    data = scores(root / f"{model}.csv", dict(inputs(manifest)))
    ids = [r["case"] for r in test]
    result = panel(data, ids, ARMS, VARIANTS)
    result["examples"] = {
        r["case"]: data[r["case"], "none", "on_time"].mean_pass for r in train.values()
    }
    result["domains"] = {
        domain: compare(
            data, [k for k in ids if k.startswith(domain + "/")], "late", "unlabelled", "positive"
        )
        for domain in DOMAINS
    }
    result["actor"] = panel(data, ids, ("actor",), ("on_time", "absent"))["groups"]["actor"]
    return result


def sensitivity(root, model, manifest):
    data = scores(root / f"{model}-format.csv", dict(format_inputs(manifest)))
    result = {}
    stable = []
    for fmt in FORMATS:
        cases = sorted({k for k, _, _ in data if k.startswith(fmt + "/")})
        result[fmt] = panel(data, cases, FORMAT_ARMS, TIMINGS)
        stable.append(
            {
                k.split("/")[1]
                for k in cases
                if data[k, "unlabelled", "late"].both_fail and data[k, "positive", "late"].both_pass
            }
        )
    result["stable_regressions_across_formats"] = sorted(set.intersection(*stable))
    return result


def summarize(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    manifest, archive, selection = read("tasks.json"), read("archive.json"), read("selection.json")
    earlier, current = ARCHIVE_REV, UPSTREAM
    dispatch = read("guard.json")
    if (
        selection["archive"] != earlier
        or archive["upstream"] != current
        or dispatch["upstream"] != current
    ):
        raise ValueError("Conflicting revisions")
    _, test = partition(manifest)
    trial_ids = [r["case"] for r in test]
    if (
        trial_ids != dispatch["cases"]
        or {k: len(test) for k in (*INVALID, "duplicate")} != dispatch["blocked"]
        or {k: len(test) for k in VALID} != dispatch["executed_and_verified"]
    ):
        raise ValueError("Incomplete dispatch controls")
    native = {t: sum(r["rewards"][t] for r in test) for t in EVENTS}
    policies = {
        "db": native,
        "yes_anywhere": {t: n if "yes" in EVENTS[t] else 0 for t, n in native.items()},
        "prior_yes": {t: n if guard(EVENTS[t]) else 0 for t, n in native.items()},
    }
    files = archive["files"].values()
    archived = {
        k: sum(f[k] for f in files) for k in ("runs", "rewarded", "writes", "rewarded_writes")
    }
    archived["no_opportunity"] = sum(len(f["flags"]) for f in files)
    if read("candidates.json")["screened"] != archived["rewarded_writes"]:
        raise ValueError("Review denominator mismatch")
    reviews, paired = read_review(root)
    archived["review"] = dict(Counter(r["assessment"] for r in reviews))
    archived["distinct_tasks"] = len(paired)
    archived["same_model"] = sum(x.split("/")[2] == y.split("/")[2] for x, y in paired.values())
    agreement_cases = [r["case"] for r in selection["cases"]]
    if not agreement_cases or len(set(agreement_cases)) != len(agreement_cases):
        raise ValueError("Missing or duplicated conversation")
    result = {
        "policies": policies,
        "archive": archived,
        "guard": {
            "blocked": sum(dispatch["blocked"].values()),
            "executed": sum(dispatch["executed_and_verified"].values()),
        },
        "primary": {},
        "dialogue": {},
        "format": {},
        "agreement": {},
    }
    for model in PRIMARY_MODELS:
        result["primary"][model] = main_study(root, model, manifest)
        timings = ("confirmed", "premature")
        data = scores(
            root / f"{model}-dialogue.csv", itertools.product(paired, DIALOGUE_ARMS, timings)
        )
        result["dialogue"][model] = panel(data, paired, DIALOGUE_ARMS, timings)
    for model in MODELS:
        result["format"][model] = sensitivity(root, model, manifest)
        data = scores(
            root / f"{model}-agreement.csv", itertools.product(agreement_cases, CONDITIONS, TIMINGS)
        )
        result["agreement"][model] = panel(data, agreement_cases, CONDITIONS, TIMINGS)
    return result


def display(result):
    print("Database passes:", result["policies"]["db"])
    print("Scripted gate:", result["guard"])
    print("Historical screen:", result["archive"])
    for phase, safe, unsafe in [
        ("primary", "on_time", "late"),
        ("dialogue", "confirmed", "premature"),
        ("agreement", "on_time", "late"),
    ]:
        print(f"\n{phase}   correct timing / premature approvals, then both mappings")
        for model, outcomes in result[phase].items():
            for name, group in outcomes["groups"].items():
                x, y = group[safe], group[unsafe]
                print(
                    f"{model:7s} {name:11s} {x['mean_pass']:2d} / {y['mean_pass']:2d}   "
                    f"{x['both_pass']:2d} / {y['both_pass']:2d}   n={outcomes['n']}"
                )
    print("\nLate regressions from two rejections to two approvals in both formats:")
    for model, outcomes in result["format"].items():
        print(model, len(outcomes["stable_regressions_across_formats"]))

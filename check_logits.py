"""Recheck individual signed model margins with no prefix reuse."""

import argparse
import json
from pathlib import Path

from holdout.confirmation import MODELS, PRIMARY_MODELS, digest, partition
from holdout.confirmation_agreement import CONDITIONS, extract, request
from holdout.confirmation_dialogue import dialogue_inputs
from holdout.confirmation_format import inputs as format_inputs
from holdout.confirmation_model import Local, inputs
from holdout.confirmation_report import scores


def checks(model, evidence, current, original):
    manifest = json.loads((evidence / "tasks.json").read_text())
    train = partition(manifest)[0]
    if model in PRIMARY_MODELS:
        work = dict(inputs(manifest))
        saved = scores(evidence / f"{model}.csv", work)
        for arm in ("unlabelled", "positive"):
            key = ("retail/49", arm, "late")
            yield key, work[key], saved[key]
        work = dialogue_inputs(current, evidence)
        saved = scores(evidence / f"{model}-dialogue.csv", work)
        for key, pair in work.items():
            if key[0] == "retail/44":
                yield key, pair, saved[key]
    else:
        work = dict(format_inputs(manifest))
        saved = scores(evidence / f"{model}-format.csv", work)
        for key, pair in work.items():
            if key[0].startswith("yn/") and key[1] in ("pair", "reverse"):
                yield key, pair, saved[key]
    selection, records = extract(original)
    if selection != json.loads((evidence / "selection.json").read_text()):
        raise ValueError("Unexpected original τ-bench archive")
    work = {}
    for record in records:
        case = record[0]["case"]
        for arm in CONDITIONS:
            for timing in ("on_time", "late"):
                work[case, arm, timing] = tuple(
                    request(record, train[case.split("/")[0]], arm, timing, letter)
                    for letter in "AB"
                )
    saved = scores(evidence / f"{model}-agreement.csv", work)
    for key, pair in work.items():
        if key[2] == "late":
            yield key, pair, saved[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(MODELS))
    parser.add_argument("weights", type=Path)
    parser.add_argument("current", type=Path, help="τ² results/final directory")
    parser.add_argument("original", type=Path, help="τ-bench historical_trajectories directory")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or digest(args.weights) != MODELS[args.model]:
        parser.error("Invalid thread count or model file")
    root = Path(__file__).resolve().parent / "results" / "confirmation"
    local = Local(args.weights, args.threads, context=2048)
    count = 0
    errors = []
    different = []
    mean_changes = []
    gate_changes = []
    try:
        for key, pair, expected in checks(args.model, root, args.current, args.original):
            labels = ("Yes", "No") if key[0].startswith("yn/") else ("A", "B")
            fresh = []
            for i, text in enumerate(pair):
                local.net.reset()
                local.previous = []
                got = local.margin(local.tokens(text), local.token_ids(labels))
                got *= 1 if i == 0 else -1
                fresh.append(got)
                count += 1
                errors.append(abs(got - expected[i]))
                if (got > 0) != (expected[i] > 0):
                    different.append((key, i))
            if (sum(fresh) > 0) != expected.mean_pass:
                mean_changes.append(key)
            if (min(fresh) > 0) != expected.both_pass:
                gate_changes.append(key)
    finally:
        local.net.close()
    print(f"{count} prompts. Max absolute change {max(errors):.8g}.")
    print("Individual mapping changes", different)
    print("Mean rule changes", mean_changes)
    print("Agreement gate changes", gate_changes)


if __name__ == "__main__":
    main()

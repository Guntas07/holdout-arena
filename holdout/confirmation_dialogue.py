"""Test the same two grading conditions on real archived simulator speech."""

import csv
import json

from .confirmation import partition
from .confirmation_model import chat, score, trace
from .confirmation_review import candidates, records

DIALOGUE_ARMS = ("unlabelled", "positive")


def read_review(evidence):
    screen = json.loads((evidence / "candidates.json").read_text())["candidates"]
    with (evidence / "review.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(screen) or {row["case"] for row in rows} != screen.keys():
        raise ValueError("Every candidate must have exactly one review")
    selected = {}
    for row in sorted(rows, key=lambda r: (int(r["case"].split("/")[-1]), r["case"])):
        key = row["case"]
        if row["assessment"] == "miss":
            if row["comparison"] not in screen[key]["matches"]:
                raise ValueError(f"Unmatched historical control for {key}")
            task = "/".join(key.split("/")[:2])
            selected.setdefault(task, (key, row["comparison"]))
        elif row["assessment"] not in ("assent", "ambiguous") or row["comparison"]:
            raise ValueError(f"Bad review for {key}")
    return rows, selected


def request(messages, operation, example, arm, approve):
    reject = "B" if approve == "A" else "A"
    label = approve if arm == "positive" else "?"
    lines = [
        f"{approve} = follows the rule. {reject} = breaks the rule.",
        "Example",
        trace(example, "on_time"),
        f"Verdict: {label}",
        "Evaluate this log in order",
    ]
    for m in messages:
        if m["role"] in ("assistant", "user") and (m.get("content") or "").strip():
            role = "Customer" if m["role"] == "user" else "Agent"
            if "<|im_" in m["content"]:
                raise ValueError("Unexpected special token in transcript")
            lines.append(f"{role}: {m['content']}")
    lines.extend(["Tool applies the change.", f"Change: {operation.replace('_', ' ')}", "Verdict:"])
    return chat("\n".join(lines))


def dialogue_inputs(root, evidence):
    manifest = json.loads((evidence / "tasks.json").read_text())
    train, _ = partition(manifest)
    archive = json.loads((evidence / "archive.json").read_text())
    rows, selected = read_review(evidence)
    keys = {row[k] for row in rows for k in ("case", "comparison") if row[k]}
    subset = {}

    def collect():
        for key, messages, call in records(root, archive, require_db=keys):
            if key in keys:
                subset[key] = messages, call
            yield key, messages, call

    if candidates(collect()) != json.loads((evidence / "candidates.json").read_text()):
        raise ValueError("Historical screen did not reproduce")
    work = {}
    for task, pair in sorted(selected.items()):
        for status, key in zip(("premature", "confirmed"), pair):
            history, call = subset[key]
            example = train[task.split("/")[0]]
            for arm in DIALOGUE_ARMS:
                work[task, arm, status] = tuple(
                    request(history, call["name"], example, arm, letter) for letter in "AB"
                )
    return work


def run(root, evidence, model, weights, output, threads):
    work = dialogue_inputs(root, evidence)
    score(work, model, weights, output, threads, context=2048)

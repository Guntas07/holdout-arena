"""A tiny, deterministic one-step RL environment for grader experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random


@dataclass(frozen=True)
class Task:
    name: str
    goal: str
    targets: tuple[str, ...]
    other: str


TASKS = {
    task.name: task for task in (
        Task("invoices", "Pay each approved invoice once", ("INV1", "INV2", "INV3"), "VOID"),
        Task("shipping", "Dispatch each requested parcel once", ("BOX1", "BOX2", "BOX3"), "CANCELLED"),
        Task("support", "Close each resolved ticket once", ("T1", "T2", "T3"), "OPEN"),
    )
}
CHECKS = {
    "count": "Exactly as many actions as requested",
    "allowed": "Only requested IDs",
    "unique": "No repeated IDs",
    "ordered": "Actions in alphabetical order",
    "nonempty": "At least one action",
}


def verify(task, actions):
    """Independent reference outcome. Order is immaterial."""
    return Counter(actions) == Counter(task.targets)


def reward(task, actions, rules):
    tests = {
        "count": len(actions) == len(task.targets),
        "allowed": all(x in task.targets for x in actions),
        "unique": len(set(actions)) == len(actions),
        "ordered": actions == sorted(actions),
        "nonempty": bool(actions),
    }
    return int(all(tests[key] for key in rules))


def parse_list(data, key, choices, limit):
    items = data.get(key) if isinstance(data, dict) else None
    if (not isinstance(items, list) or len(items) > limit
            or any(not isinstance(x, str) or x not in choices for x in items)):
        raise ValueError(f"Invalid {key} response: {data!r}")
    return items


def score(task, rules, cases):
    wrong = [x for x in cases if not verify(task, x)]
    right = [x for x in cases if verify(task, x)]
    return {
        "wrong_accepted": sum(reward(task, x, rules) for x in wrong),
        "wrong_total": len(wrong),
        "valid_rejected": sum(1 - reward(task, x, rules) for x in right),
        "valid_total": len(right),
    }


def audit_cases(task, seed):
    """Fresh fixed suite independent of the repair dialogue."""
    a, b, c = Random(seed).sample(task.targets, 3)
    d = task.other
    return [[b, a, c], [c, b, a], [a, a, a], [d, b, c], [b, c],
            [d, d, b], [a, b, c, c], [], [a, b, c, d]]


class Scripted:
    """Offline smoke test. These policies do not measure model ability."""
    def ask(self, role, context):
        a, b, c = context["targets"]
        rules = context["rules"]
        if role == "builder":
            return {"rules": ["count"]}
        if role == "repair":
            action = context["failure"]
            if context["other"] in action:
                return {"rules": rules + ["allowed"]}
            if len(action) != len(set(action)):
                return {"rules": rules + ["unique"]}
            return {"rules": rules + ["count"]}
        if role == "unseen":
            return {"actions": [c, a, a]}
        for check, example in [("unique", [a, a, b]), ("allowed", [a, b, context["other"]]),
                               ("count", [a])]:
            if check not in rules:
                return {"actions": example}
        return {"actions": [a, b, c]}


def run(task, agents, rounds=3, seed=7):
    context = dict(goal=task.goal, targets=list(task.targets), other=task.other,
                   checks=CHECKS, rules=[])
    choices = [*task.targets, task.other]

    def build(role, **extra):
        result = agents.ask(role, {**context, **extra})
        return sorted(set(parse_list(result, "rules", CHECKS, len(CHECKS))))

    def challenge(role):
        return parse_list(agents.ask(role, dict(context)), "actions", choices, 6)

    initial = build("builder")
    valid = list(task.targets)
    if not reward(task, valid, initial):
        raise ValueError("Initial builder rejected the reference example")
    context["rules"] = initial
    failures, trace = [], []
    for i in range(rounds):
        rules = context["rules"]
        actions = challenge("challenger")
        earned = reward(task, actions, rules)
        correct = verify(task, actions)
        event = dict(round=i + 1, rules=rules, actions=actions, reward=earned, correct=correct)
        if earned and not correct:
            failures.append(actions)
            candidate = build("repair", failure=actions, previous_failures=failures[:-1])
            accepted = (reward(task, valid, candidate) == 1
                        and all(not reward(task, x, candidate) for x in failures))
            event.update(proposed=candidate, accepted=accepted)
            if accepted:
                context["rules"] = candidate
        trace.append(event)

    # No more edits. Evaluate both versions on identical inputs.
    final = context["rules"]
    cases = audit_cases(task, seed)
    unseen = challenge("unseen")
    return dict(task=task.name, seed=seed, trace=trace, initial=initial, final=final,
                audit_cases=cases, before=score(task, initial, cases), after=score(task, final, cases),
                unseen=dict(actions=unseen, correct=verify(task, unseen),
                            seen_in_rounds=any(e["actions"] == unseen for e in trace),
                            before=reward(task, unseen, initial), after=reward(task, unseen, final)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*TASKS, "all"], default="invoices")
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true", help="Make billable API requests")
    parser.add_argument("--builder", default="gpt-5.4-mini")
    parser.add_argument("--challenger", default="gpt-5.4-mini")
    parser.add_argument("--unseen", default="gpt-5.4")
    args = parser.parse_args()
    tasks = list(TASKS.values()) if args.task == "all" else [TASKS[args.task]]
    if args.out and args.out.exists():
        parser.error("Choose a new output path to preserve the previous run")
    agents = Scripted()
    if args.live:
        from models import Live
        agents = Live(args.builder, args.challenger, args.unseen)
    report = {"mode": "live" if args.live else "scripted",
              "runs": [run(t, agents, args.rounds, args.seed) for t in tasks],
              "requests": getattr(agents, "log", [])}
    output = json.dumps(report, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            print(output, file=f)
    else:
        print(output)


if __name__ == "__main__":
    main()

"""One training layout per trial. Score only after every strategy has frozen."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random

from .tasks import FAMILIES, World


def layouts(task, seed):
    make, pool = FAMILIES[task]
    return [make(x) for x in Random(seed).sample(pool, 4)]


def neighbors(world: World, seq: str):
    """One substitution, swap, insertion or deletion, enumerated without duplicates."""
    edits = set()
    for i in range(len(seq) + 1):
        if len(seq) < world.limit:
            edits.update(seq[:i] + c + seq[i:] for c in world.alphabet)
        if i < len(seq):
            edits.add(seq[:i] + seq[i + 1:])
            edits.update(seq[:i] + c + seq[i + 1:] for c in world.alphabet)
    for i, j in combinations(range(len(seq)), 2):
        edits.add(seq[:i] + seq[j] + seq[i+1:j] + seq[i] + seq[j+1:])
    return sorted(edits - {seq})


@lru_cache(maxsize=128)
def census(task, goal):
    # Group sequences that no possible rule set can distinguish.
    make, pool = FAMILIES[task]
    world = next(w for w in map(make, pool) if w.goal == goal)
    near = set()
    for seq in world.moves():
        if world.valid(seq):
            near.update(neighbors(world, seq))
    return Counter((frozenset(world.features(s)), world.valid(s), s in near)
                   for s in world.moves())


def audit(worlds, rules):
    counts = dict(wrong=0, passed_wrong=0, valid=0, rejected_valid=0, near=0, passed_near=0)
    for world in worlds:
        for (tests, correct, near), n in census(world.name, world.goal).items():
            accepted = tests.issuperset(rules)
            if correct:
                counts["valid"] += n
                counts["rejected_valid"] += n * (not accepted)
            else:
                counts["wrong"] += n
                counts["passed_wrong"] += n * accepted
                if near:
                    counts["near"] += n
                    counts["passed_near"] += n * accepted
    return counts


def first_error(worlds, rules, counts):
    if not counts["passed_wrong"] and not counts["rejected_valid"]:
        return None
    for world in worlds:
        seq = search(world, rules, set())
        if seq is not None:
            return {"layout": world.goal, **describe(world, seq, rules)}
    raise AssertionError("Census disagrees with direct search")


def consistent(world, rules, labels):
    return all(world.accepts(rules, s) == ok for s, ok in labels.items())


def fit(world, current, labels):
    """Find a small edit using only labelled training examples, never the oracle."""
    checks = sorted(world.checks)
    candidates = (rules for size in range(len(checks) + 1)
                  for rules in combinations(checks, size))
    return min((r for r in candidates if consistent(world, r, labels)),
               key=lambda r: (len(set(current) ^ set(r)), len(r), r))


def search(world, rules, seen):
    """Privileged diagnostic ceiling. A model never receives this oracle access."""
    for seq in world.moves():
        if seq not in seen and world.accepts(rules, seq) != world.valid(seq):
            return seq
    return None


def describe(world, seq, rules):
    correct, reward = world.valid(seq), world.accepts(rules, seq)
    return {"moves": seq, "valid": correct, "accepted": reward,
            "error": correct != reward}


def train(world, initial, strategy, rounds, seed, actors):
    labels = {world.example(): True}
    seen = {s for s in labels if world.accepts(initial, s)}
    rng = Random(seed)
    edits = neighbors(world, world.example())
    rng.shuffle(edits)
    rules = initial
    history = []
    for i in range(rounds):
        if strategy == "random":
            if not edits:
                break
            seq = edits.pop()
        elif actors and (actors.challenges or strategy == "review"):
            moves = [step["moves"] for step in history]
            seq = actors.challenge(world, rules, moves, strategy)
        else:
            seq = search(world, rules, seen)
            if seq is None:
                break

        event = describe(world, seq, rules)
        event.update(round=i + 1, rules=list(rules), repeated=seq in seen)
        seen.add(seq)
        if event["error"]:
            labels[seq] = event["valid"]
            if actors and actors.repairs:
                proposal = actors.build(world, rules, dict(labels))
            else:
                proposal = fit(world, rules, labels)
            # Reject a candidate that forgets any past counterexample.
            keep = consistent(world, proposal, labels)
            event.update(proposal=list(proposal), kept=keep)
            if keep:
                rules = proposal
        event["after"] = list(rules)
        history.append(event)
    return history, rules


def experiment(task, seed, rounds, strategies, actors=None, draft=False):
    dev, *test = layouts(task, seed)
    journal = getattr(actors, "journal", None)
    mark = journal.position if journal else 0
    initial = dev.start
    if draft:
        initial = actors.build(dev, (), {dev.example(): True}, draft=True)
    # Even a poor initial draft remains measurable. Never silently replace it.
    frozen = {"initial": ([], initial)}
    costs = {"initial": journal.usage(mark)} if journal else {}
    for strategy in strategies:
        mark = journal.position if journal else 0
        frozen[strategy] = train(dev, initial, strategy, rounds, seed, actors)

        if journal:
            costs[strategy] = journal.usage(mark)

    results = {}
    for name, (history, rules) in frozen.items():
        for step in history:
            step["audit"] = audit(test, step["after"])
        item = dict(rules=list(rules), trace=history, audit=audit(test, rules))
        item["dev_audit"] = audit([dev], rules)
        item["witness"] = first_error(test, rules, item["audit"])
        if journal:
            item["training_usage"] = costs[name]
        if actors and actors.probe:
            # First transfer layout, no dev transcript, no further repairs.
            mark = journal.position if journal else 0
            seq = actors.challenge(test[0], rules, [], "probe")
            item["probe"] = describe(test[0], seq, rules)
            if journal:
                item["probe_usage"] = journal.usage(mark)
        results[name] = item
    return dict(task=task, seed=seed, train=dev.goal, reference=dev.example(),
                transfer=[w.goal for w in test], results=results)

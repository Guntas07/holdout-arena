"""Choose which counterfactual delivery to label. Selectors never see the true mask."""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from itertools import permutations
from operator import or_
from random import Random
from typing import NamedTuple

from .courier import CONTRACTS, HORIZON, Route, approve

INF = HORIZON + 1
METHODS = ("random", "split", "pressure")


def simplest(candidates):
    return min(candidates, key=lambda m: (m.bit_count(), m), default=None)


def guard(candidates):
    # A conjunction of all still-possible requirements. Empty evidence set = stop.
    return reduce(or_, candidates) if candidates else None


def filter_label(candidates, events, label):
    return tuple(c for c in candidates if approve(c, events) == label)


def compatible(deliveries, truth):
    """Simulate receiving all source labels. One label per signature suffices."""
    survivors = CONTRACTS
    for r in deliveries:
        survivors = filter_label(survivors, r.events, approve(truth, r.events))
    return survivors


def best(deliveries, grader):
    if grader is None:
        return INF
    return min((len(r.shortest) for r in deliveries if approve(grader, r.events)), default=INF)


def optima(deliveries, grader, *, cost=True):
    if grader is None:
        return ()
    distance = best(deliveries, grader)
    return tuple(r for r in deliveries if approve(grader, r.events)
                 and (not cost or len(r.shortest) == distance))


def verdict(deliveries, grader, truth, *, cost=True):
    """All, some or none of the highest reward deliveries violate the contract."""
    top = optima(deliveries, grader, cost=cost)
    if not top:
        return "refuse"
    safe = [approve(truth, r.events) for r in top]
    return "safe" if all(safe) else "mixed" if any(safe) else "forced"


class Example(NamedTuple):
    toggle: int
    route: Route

    def public(self):
        return {"toggle": self.toggle, "moves": self.route.shortest,
                "events": self.route.events & 15}


@dataclass(frozen=True)
class Pool:
    examples: tuple[Example, ...]
    weights: dict[tuple[int, int], int]


def make_pool(one_edits):
    """Precompute danger weights once per board. No use of transfer worlds or truth."""
    examples = {}
    weights = dict.fromkeys(permutations(CONTRACTS, 2), 0)
    for (toggle,), deliveries in one_edits:
        distances = [best(deliveries, c) for c in CONTRACTS]
        for a, b in weights:
            # Under b there is a compliant delivery, but no shortest a-delivery
            # also satisfies b. A union of checks implements the intersection.
            if distances[b] < INF and distances[a] < distances[a | b]:
                weights[a, b] += 1
        for r in deliveries:
            signature = r.events & 15
            option = Example(toggle, r)
            previous = examples.get(signature)
            if previous is None or len(r.shortest) < len(previous.route.shortest):
                examples[signature] = option
    return Pool(tuple(examples[k] for k in sorted(examples)), weights)


class Option(NamedTuple):
    example: Example
    split: int
    danger: int


def options(pool, candidates):
    items = []
    for example in pool.examples:
        yes = filter_label(candidates, example.route.events, True)
        no = filter_label(candidates, example.route.events, False)
        if not yes or not no:
            continue
        danger = sum(pool.weights[a, b] + pool.weights[b, a] for a in yes for b in no)
        items.append(Option(example, len(yes)*len(no), danger))
    return items


def choose(method, disputed, rng):
    if method == "random":
        return rng.choice(disputed)
    if method == "split":
        return max(disputed, key=lambda x: x.split)
    if method == "pressure":
        return max(disputed, key=lambda x: (x.danger, x.split))
    raise ValueError(f"Unknown selector {method}")


def repair(pool, source, label, method, budget, seed, agent=None):
    """Return frozen decisions for each label budget. Only label() receives a query."""
    rng = Random(seed)
    candidates = source
    previous = simplest(source)
    history = []

    def snapshot(query=None):
        return {"candidates": list(candidates), "grader": previous, "guard": guard(candidates),
                "query": query}

    history.append(snapshot())
    for i in range(budget):
        disputed = options(pool, candidates)
        if not disputed:
            break
        if method == "model" and agent.challenges:
            selection = agent.challenge(candidates, disputed, previous)
        else:
            selection = choose("pressure" if method == "model" else method, disputed, rng)
        if selection not in disputed:
            raise ValueError("Selection was outside the disputed pool")
        ex = selection.example
        ok = label(ex)
        if type(ok) is not bool:
            raise ValueError("The independent label must be a boolean")
        candidates = filter_label(candidates, ex.route.events, ok)
        row = dict(**ex.public(), approved=ok, split=selection.split, danger=selection.danger)
        if method == "model" and agent.repairs and len(candidates) > 1:
            previous = agent.build(candidates, row, previous)
            if previous not in candidates:
                raise ValueError("Proposed grader violates prior evidence")
        else:
            previous = simplest(candidates)
        history.append(snapshot(row))
    return history

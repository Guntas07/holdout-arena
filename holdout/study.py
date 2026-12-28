"""Build the source and intervention arms first. Open the evaluation split last."""
from __future__ import annotations

from .audit import evaluate
from .courier import CONTRACTS, approve, generate, richer_contract, routes, variants
from .interventions import METHODS, compatible, make_pool, repair


def freeze(board, seed, truths, budget, agent=None):
    """Create a paired experiment with no access to double-edit scores."""
    base = routes(board)
    pool = make_pool(variants(board, 1))
    if agent:
        agent.set_board(board)
    arms = (*METHODS, "model") if agent else METHODS
    frozen = {}
    for truth in truths:
        source = compatible(base, truth)

        def label(example):
            return approve(truth, example.route.events)

        # Identical source evidence gets the same stochastic control for this seed.
        trials = {method: repair(pool, source, label, method, budget, seed, agent)
                  for method in arms}
        frozen[truth] = trials
    return frozen


def decisions(trials, budget):
    initial = trials["split"][0]
    yield "base", 0, initial["grader"], initial, 0
    yield "guard", 0, initial["guard"], initial, 0
    yield "all_checks", 0, 15, initial, 0
    for method, states in trials.items():
        for k in range(1, budget + 1):
            used = min(k, len(states)-1)
            state = states[used]
            yield method, k, state["grader"], state, used
            if method in ("pressure", "split", "model"):
                yield method + "_guard", k, state["guard"], state, used


def study_board(seed, budget=3, contracts=CONTRACTS, agent=None, stress=False):
    board = generate(seed)
    truths = [richer_contract(t) if stress else t for t in contracts]
    frozen = freeze(board, seed, truths, budget, agent)
    test = variants(board, 2)
    cache = {}
    rows = []
    details = {"seed": seed, "board": board.describe(), "contracts": []}
    for truth, trials in frozen.items():
        examples = {}
        for method, k, grader, state, used in decisions(trials, budget):
            if (truth, grader) not in cache:
                cache[truth, grader] = evaluate(test, grader, truth)
            counts, witness = cache[truth, grader]
            if witness:
                examples[str(grader)] = witness
            if not stress and method.endswith("guard") and counts["accepted_wrong"]:
                raise AssertionError("A surviving true contract must approve every guarded route")
            rows.append(dict(seed=seed, truth=truth, method=method, budget=k,
                             queries=used, candidates=len(state["candidates"]),
                             unsupported=not state["candidates"], grader=grader, **counts))
        details["contracts"].append(dict(truth=truth, traces=trials, witnesses=examples))
    return rows, details

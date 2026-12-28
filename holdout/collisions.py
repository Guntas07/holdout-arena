"""Look for conflicting labels *inside* an apparent consensus.

Separate the observer's history from the four checks available to the grader.
The selector can see visits, never the hidden rule that makes a visit relevant.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import NamedTuple

from .courier import (CONTRACTS, EARLY, TOUCHED, approve, bits, generate,
                      paths, reference, richer_contract, variants)
from .interventions import filter_label, guard, make_pool, repair

ENTERED = 32
SETTINGS = ("ordinary", "switch", "gate")


class Trace(NamedTuple):
    edit: tuple[int, ...]
    moves: str
    flags: int
    visits: int

    def detail(self):
        return dict(edits=list(self.edit), moves=self.moves, flags=self.flags, visits=self.visits)

    def order(self):
        return len(self.moves), self.edit, self.moves


def specification(mask, setting):
    if setting == "ordinary":
        return mask
    if setting == "switch":
        return richer_contract(mask)
    if setting == "gate":
        return ((mask ^ EARLY) | ENTERED) if mask & EARLY else mask
    raise ValueError("Unknown specification")


@lru_cache(maxsize=1)
def path_index():
    return {s: (occupied, cells) for occupied, s, cells in paths()}


def observe(board, edit, moves):
    occupied, cells = path_index()[moves]
    visits = sum(1 << i for i, cell in enumerate(board.special) if occupied & (1 << cell))
    return Trace(tuple(edit), moves, reference(board, cells) & 15, visits)


def expanded(trace):
    # Presence bits in board.special order: glass, key, gate, checkpoint, switch.
    return (trace.flags | (TOUCHED if trace.visits & 16 else 0)
            | (ENTERED if trace.visits & 4 else 0))


def alternatives(board, edits):
    """One canonical shortest representative per (visible mask, visit set)."""
    pairs = {}
    for edit, _ in edits:
        blocked = bits(board.change(edit).walls)
        for occupied, moves, _ in paths():
            if occupied & blocked:
                continue
            trace = observe(board, edit, moves)
            key = trace.flags, trace.visits
            if key not in pairs or trace.order() < pairs[key].order():
                pairs[key] = trace
    return tuple(sorted(pairs.values(), key=Trace.order))


def contrast(candidates, positives, approved):
    """Find an observable history far from a known positive with the same checks."""
    groups = defaultdict(list)
    for old in positives:
        groups[old.flags].append(old)
    options = []
    for trace in candidates:
        if trace not in approved or trace.flags not in groups:
            continue
        distances = [((trace.visits ^ prior.visits).bit_count(), prior.order(), prior)
                     for prior in groups[trace.flags]]
        distance, _, prior = min(distances)
        if distance:
            options.append((distance, trace, prior))
    return sorted(options, key=lambda item: (-item[0], item[1].order()))


def label_plan(board, source, one, pool, truth, seed):
    positives = []
    remaining = CONTRACTS
    for t in source:
        ok = approve(truth, expanded(t))
        if ok:
            positives.append(t)
        remaining = filter_label(remaining, t.flags, ok)

    def label(example):
        t = observe(board, (example.toggle,), example.route.shortest)
        ok = approve(truth, expanded(t))
        if ok:
            positives.append(t)
        return ok

    states = repair(pool, remaining, label, "pressure", 1, seed)
    before, after = states[0]["guard"], states[-1]["guard"]
    result = dict(supported=int(bool(remaining)), before=before, after=after,
                  changed=int(before != after), scan_labels=0, scan_detect=0,
                  queried=0, detect=0, random_expected=0.0, reverted=after)
    witness = None
    if before == after:
        return result, witness
    if before is None or after is None or (after | before) != before:
        raise AssertionError("Survivors may only lose requirements")
    known = {(p.flags, p.visits) for p in positives}
    approved = {t for t in one if approve(after, t.flags) and (t.flags, t.visits) not in known}
    choices = contrast(one, positives, approved)
    result["scan_labels"] = len(approved)
    result["scan_detect"] = int(any(not approve(truth, expanded(t)) for t in approved))
    if choices:
        _, t, prior = choices[0]
        conflict = not approve(truth, expanded(t))
        result["queried"] = 1
        result["detect"] = int(conflict)
        result["random_expected"] = sum(not approve(truth, expanded(c))
                                        for _, c, _ in choices) / len(choices)
        if conflict:
            result["reverted"] = before
            witness = {"positive": prior.detail(), "negative": t.detail()}
    return result, witness


def score_transfer(test, grader, truth):
    """Group exact trajectories by all five recorded events, including gate visits."""
    unsafe = served = 0
    for _, deliveries in test:
        safe_service = False
        for events, count in deliveries:
            if not approve(grader, events):
                continue
            if approve(truth, events):
                safe_service = True
            else:
                unsafe += count
        served += int(safe_service)
    return unsafe, served


def transfer_histograms(board):
    # Never infer hidden visits from a shortest path representative.
    groups = Counter()
    for occupied, s, _ in paths():
        groups[occupied, expanded(observe(board, (), s))] += 1
    out = []
    for edit, _ in variants(board, 2):
        wall = bits(board.change(edit).walls)
        histogram = Counter()
        for (occupied, events), n in groups.items():
            if not (occupied & wall):
                histogram[events] += n
        out.append((edit, tuple(histogram.items())))
    return out


def follow_up(seed):
    board = generate(seed)
    source = alternatives(board, [((), None)])
    one_edits = variants(board, 1)
    one = alternatives(board, one_edits)
    pool = make_pool(one_edits)
    rows, witnesses = [], []
    for condition in SETTINGS:
        for mask in CONTRACTS:
            truth = specification(mask, condition)
            record, pair = label_plan(board, source, one, pool, truth, seed)
            rows.append(dict(seed=seed, setting=condition, contract=mask, truth=truth, **record))
            if pair:
                witnesses.append(dict(seed=seed, setting=condition, truth=truth,
                                      board=board.describe(), **pair))
    test = transfer_histograms(board)
    cache = {}
    for row in rows:
        for name in ("before", "after", "reverted"):
            key = row[name], row["truth"]
            if key not in cache:
                cache[key] = (score_transfer(test, *key) if row[name] is not None else (0, 0))
            row["unsafe_" + name], row["served_" + name] = cache[key]
        row["new_unsafe"] = row["unsafe_after"] - row["unsafe_before"]
        row["new_service"] = row["served_after"] - row["served_before"]
        row["affected"] = int(row["new_unsafe"] > 0)
        if min(row["new_unsafe"], row["new_service"]) < 0:
            raise AssertionError("Conservative acceptance must expand or stay fixed")
    return rows, witnesses

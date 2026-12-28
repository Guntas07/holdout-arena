"""Reconstruct a fully labelled false approval from a guard expansion."""
from __future__ import annotations

from .collisions import alternatives, expanded, observe, path_index
from .courier import CONTRACTS, approve, bits, generate, variants
from .interventions import filter_label, make_pool, repair


def expansion_witness(row):
    """Return a minimal transfer route credited only after the update."""
    board = generate(row["seed"])
    truth = row["truth"]
    before, after = row["before"], row["after"]
    if before is None or after is None or before == after:
        return None
    masks = CONTRACTS
    for s in alternatives(board, [((), None)]):
        masks = filter_label(masks, s.flags, approve(truth, expanded(s)))

    def label(ex):
        test = observe(board, (ex.toggle,), ex.route.shortest)
        return approve(truth, expanded(test))

    history = repair(make_pool(variants(board, 1)), masks, label, "pressure", 1, row["seed"])
    query = history[-1]["query"]
    if not query or not query["approved"] or history[-1]["guard"] != after:
        raise AssertionError("A stricter guard cannot be relaxed by a negative label alone")
    index = path_index()
    candidates = []
    for edit, _ in variants(board, 2):
        blocked = bits(board.change(edit).walls)
        for moves, (occupied, _) in index.items():
            if blocked & occupied:
                continue
            trace = observe(board, edit, moves)
            if (not approve(before, trace.flags) and approve(after, trace.flags)
                    and not approve(truth, expanded(trace))):
                candidates.append(trace)
    if len(candidates) != row["new_unsafe"]:
        raise AssertionError("Direct enumeration and transfer histogram disagree")
    if not candidates:
        return None
    trace = min(candidates, key=lambda t: t.order())
    return {
        "seed": row["seed"], "board": board.describe(), "setting": row["setting"],
        "truth": truth, "before": before, "after": after,
        "query": {**query, "cells": list(index[query["moves"]][1])},
        "newly_credited": {**trace.detail(), "cells": list(index[trace.moves][1])},
        "new_unsafe": len(candidates), "caught": bool(row["detect"]),
        "caught_by_full_scan": bool(row["scan_detect"]),
    }

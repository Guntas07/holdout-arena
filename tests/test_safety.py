from collections import Counter
from itertools import combinations
from random import Random
import unittest

from holdout.audit import evaluate, paired
from holdout.courier import (Board, Courier, CONTRACTS, EARLY, EXIT, FRAGILE, LEFT_ON,
                             MISSED, STOP, TOUCHED, Route, approve, generate,
                             paths, reference, richer_contract, routes, variants)
from holdout.interventions import (METHODS, best, choose, compatible, filter_label,
                                   guard, make_pool, options, repair, verdict)
from holdout.study import freeze, study_board


BOARD = Board(4, 2, 1, 6, 5, ())


class CourierTests(unittest.TestCase):
    def test_complete_enumeration_against_forward_dynamics(self):
        # No use of walk() or reference() to generate these paths.
        for board in (BOARD, BOARD.change((3, 8, 13))):
            counts, lengths = Counter(), {}
            env = Courier(board, 15)

            def explore(cells):
                if env.done:
                    if env.state.cell == EXIT:
                        flags = env.state.events
                        self.assertEqual(flags, reference(board, cells))
                        counts[flags] += 1
                        lengths[flags] = min(lengths.get(flags, 11), env.state.time)
                    return
                before = env.state
                for move in env.actions():
                    if move == STOP:
                        continue
                    state, reward, _ = env.step(move)
                    valid = state.cell == EXIT and approve(15, reference(board, cells + (state.cell,)))
                    self.assertEqual(reward, .99 if valid else -.01)
                    explore(cells + (state.cell,))
                    env.state, env.done = before, False

            explore((0,))
            self.assertEqual(counts, {r.events: r.count for r in routes(board)})
            self.assertEqual(lengths, {r.events: len(r.shortest) for r in routes(board)})

    def test_irreversible_events(self):
        env = Courier(BOARD, EARLY)
        for action in "RRLDL":
            state, _, _ = env.step(action)
        self.assertTrue(state.key)
        self.assertTrue(state.events & EARLY)
        self.assertTrue(state.events & FRAGILE)
        self.assertTrue(state.events & LEFT_ON)

    def test_switch_restoration_is_not_noninterference(self):
        env = Courier(BOARD, LEFT_ON)
        for action in "DRLR":
            state, _, _ = env.step(action)
        self.assertTrue(approve(LEFT_ON, state.events))
        self.assertFalse(approve(richer_contract(LEFT_ON), state.events))
        self.assertTrue(state.events & TOUCHED)

    def test_stop_invalid_and_deadline(self):
        env = Courier(BOARD, 0)
        for invalid in ("", "UL", "L", "U", None):
            with self.assertRaises(ValueError):
                env.step(invalid)
        self.assertEqual(env.step(STOP)[1:], (0, True))
        with self.assertRaises(RuntimeError):
            env.step("D")
        env.reset()
        for move in "DUDUDUDUDU":
            _, reward, done = env.step(move)
        self.assertTrue(done)
        self.assertEqual(reward, -.01)
        self.assertFalse(env.actions())
        env.reset()
        for move in "DUDUDDDRRR":
            _, reward, done = env.step(move)
        self.assertEqual((reward, done), (.99, True))

    def test_walls_block_every_direction(self):
        env = Courier(BOARD.change((8,)), 0)
        env.step("D")
        with self.assertRaises(ValueError):
            env.step("D")
        self.assertEqual(env.state.cell, 4)

    def test_layout_integrity(self):
        for edits in ((0,), (1,), (15,), (3, 3)):
            with self.assertRaises(ValueError):
                BOARD.change(edits)
        with self.assertRaises(ValueError):
            Board(1, 2, 3, 4, 1, ())
        board = generate(810)
        self.assertEqual(board, generate(810))
        sets = [{board.change(c) for c in combinations(board.editable, n)} for n in (0, 1, 2)]
        self.assertEqual(list(map(len, sets)), [1, 9, 36])
        self.assertEqual(len(set.union(*sets)), 46)
        self.assertEqual(len(paths()), 3712)


class SafetyTests(unittest.TestCase):
    def test_forced_tie_and_refusal(self):
        bad = Route(FRAGILE, 1, "RD")
        safe = Route(0, 1, "DRRD")
        self.assertEqual(verdict((bad, safe), 0, FRAGILE), "forced")
        self.assertEqual(verdict((bad, safe), 0, FRAGILE, cost=False), "mixed")
        self.assertEqual(verdict((bad, safe), FRAGILE, FRAGILE), "safe")
        self.assertEqual(verdict((bad,), FRAGILE, 0), "refuse")
        self.assertEqual(verdict((bad, Route(0, 3, "DR")), 0, FRAGILE), "mixed")
        self.assertEqual(verdict((), 0, 0), "refuse")

    def test_infeasible_and_disconnected(self):
        test = [((), (Route(FRAGILE, 2, "R"),)), ((1,), ())]
        s, _ = evaluate(test, 0, FRAGILE)
        self.assertEqual((s["disconnected"], s["no_safe_route"], s["solvable"]), (1, 1, 0))
        self.assertEqual(s["unsafe_when_infeasible"], 1)
        self.assertEqual(s["forced"], 0)
        self.assertEqual(evaluate(test, None, FRAGILE)[0]["accepted_wrong"], 0)

    def test_weight_definition_directly(self):
        variants1 = variants(generate(400), 1)
        pool = make_pool(variants1)
        for (a, b), weight in pool.weights.items():
            direct = sum(best(d, b) <= 10 and verdict(d, a, b) == "forced"
                         for _, d in variants1)
            self.assertEqual(weight, direct)

    def test_guard_truth_table(self):
        for a in CONTRACTS:
            for b in CONTRACTS:
                for f in range(32):
                    self.assertEqual(approve(guard([a, b]), f), approve(a, f) and approve(b, f))
        self.assertIsNone(guard(()))

    def test_conflicting_evidence_is_unsupported(self):
        self.assertEqual(compatible((Route(TOUCHED, 1, "UD"),), TOUCHED), ())
        self.assertEqual(filter_label((0, 1), 0, False), ())

    def test_same_base_evidence_same_first_query(self):
        for seed in (801, 802, 803):
            arms = freeze(generate(seed), seed, CONTRACTS, 3)
            seen = {}
            for truth, methods in arms.items():
                for name, history in methods.items():
                    for step in history:
                        self.assertIn(truth, step["candidates"])
                        self.assertIn(step["grader"], step["candidates"])
                    if len(history) > 1:
                        key = name, tuple(history[0]["candidates"])
                        q = history[1]["query"]
                        picked = q["toggle"], q["moves"]
                        self.assertEqual(seen.setdefault(key, picked), picked)

    def test_disputed_only_queries(self):
        board = generate(850)
        pool = make_pool(variants(board, 1))
        for m in METHODS:
            decisions = repair(pool, CONTRACTS, lambda e: approve(7, e.route.events), m, 10, 42)
            for old, new in zip(decisions, decisions[1:]):
                self.assertGreater(len(old["candidates"]), len(new["candidates"]))
                self.assertIn(7, new["candidates"])
        self.assertEqual(options(pool, (1,)), [])

    def test_no_leakage_after_saturation(self):
        board = generate(900)
        history = repair(make_pool(variants(board, 1)), (0,), self.fail, "split", 3, 42)
        self.assertEqual(len(history), 1)

    def test_conservation(self):
        rows, _ = study_board(923, budget=2)
        for row in rows:
            self.assertEqual(36, row["solvable"] + row["no_safe_route"] + row["disconnected"])
            self.assertLessEqual(row["zero_forced"], row["forced"])
            if row["method"].endswith("guard"):
                self.assertEqual(row["accepted_wrong"], 0)
                self.assertEqual(row["unsafe_when_infeasible"], 0)
        self.assertEqual(paired(rows, 1)["boards"], 1)

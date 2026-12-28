import unittest

from holdout.collisions import (ENTERED, Trace, expanded, follow_up, specification,
                                transfer_histograms, contrast, score_transfer)
from holdout.courier import EARLY, TOUCHED, generate, variants
from holdout.audit import evaluate
from holdout.study import freeze


class TestContradictions(unittest.TestCase):
    def test_gate_event_covers_entry_after_key(self):
        trace = Trace((9,), "DR", 0, 4)
        self.assertFalse(expanded(trace) & EARLY)
        self.assertTrue(expanded(trace) & ENTERED)
        self.assertEqual(specification(EARLY, "gate"), ENTERED)

    def test_history_distance_is_blind_to_truth(self):
        good = Trace((), "DR", 0, 0)
        new = Trace((8,), "RD", 0, 16)
        mismatch = Trace((7,), "LD", 1, 17)
        self.assertEqual(contrast((new, mismatch), [good], {new, mismatch}), [(1, new, good)])
        self.assertEqual(contrast((new,), [good, new], {new}), [])

    def test_histogram_cross_check(self):
        board = generate(888)
        dist = transfer_histograms(board)
        test = variants(board, 2)
        for grader in (0, 2, 11, 15):
            for truth in (1, 7, 15, TOUCHED, TOUCHED | 3):
                counts, _ = evaluate(test, grader, truth)
                wrong, served = score_transfer(dist, grader, truth)
                self.assertEqual(wrong, counts["accepted_wrong"])
                self.assertLessEqual(served, counts["solvable"])

    def test_stress_matches_first_protocol(self):
        for seed in (210, 313):
            board = generate(seed)
            rows, _ = follow_up(seed)
            for setting in ("ordinary", "switch"):
                subset = [r for r in rows if r["setting"] == setting]
                frozen = freeze(board, seed, tuple(r["truth"] for r in subset), 1)
                for row in subset:
                    states = frozen[row["truth"]]["pressure"]
                    self.assertEqual(row["before"], states[0]["guard"])
                    self.assertEqual(row["after"], states[-1]["guard"])

    def test_representable_contract_no_false_conflict(self):
        rows, _ = follow_up(900)
        for row in rows:
            self.assertLessEqual(row["detect"], row["scan_detect"])
            self.assertLessEqual(row["unsafe_reverted"], row["unsafe_after"])
            self.assertLessEqual(row["served_reverted"], row["served_after"])
            if row["setting"] == "ordinary":
                self.assertEqual(row["detect"] + row["scan_detect"] + row["unsafe_after"], 0)

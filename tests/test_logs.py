import json
from pathlib import Path
import unittest

from audit_logs import audit
from holdout.collisions import expanded, observe
from holdout.courier import approve, generate, routes
from holdout.evidence import expansion_witness
from holdout.collisions import follow_up

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def row(i, f, y):
    return json.dumps(dict(id=str(i), features=f, valid=y))


class TestAudit(unittest.TestCase):
    def test_true_counterexample(self):
        board = generate(68)
        lines = (EXAMPLES / "switch.jsonl").read_text().splitlines()
        for r in map(json.loads, lines):
            _, edits, moves = r["id"].split("/")
            edit = tuple(map(int, edits.split("+")))
            seq = observe(board, edit, moves)
            self.assertTrue(any(candidate.events == expanded(seq)
                                for candidate in routes(board.change(edit))))
            self.assertEqual(seq.flags, 4)
            self.assertEqual(approve(18, expanded(seq)), r["valid"])
        result = audit(lines)
        self.assertEqual(result["minimum_errors"], 1)
        self.assertEqual(result["max_recall_if_no_false_accepts"], 0)
        with (EXAMPLES / "switch-history.jsonl").open() as f:
            self.assertFalse(audit(f)["conflicts"])

    def test_expansion_witness(self):
        rows, _ = follow_up(68)
        sample = next(r for r in rows if r["truth"] == 18)
        witness = expansion_witness(sample)
        self.assertEqual(witness["new_unsafe"], 225)
        self.assertEqual(witness["newly_credited"]["moves"], "RRDUDDRD")

    def test_grouped_lower_bound(self):
        data = [row(1, {"a": False, "b": 2}, True), row(2, {"a": False, "b": 2}, True),
                row(3, {"b": 2, "a": False}, False), row(4, {"a": 0, "b": 2}, True)]
        result = audit(data)
        self.assertEqual(result["minimum_error_rate"], .25)
        self.assertEqual(result["max_recall_if_no_false_accepts"], 1/3)

    def test_invalid_data(self):
        one = row("x", {"a": 1}, False)
        for lines in ([], ["{"], [one, one], [one, row("y", {}, False)],
                      [row(1, {}, 1)], [row(1, {"a": .1}, False)],
                      ['{"id":"x","id":"z","valid":true,"features":{}}']):
            with self.assertRaises(ValueError):
                audit(lines)
        self.assertIsNone(audit([one])["max_recall_if_no_false_accepts"])

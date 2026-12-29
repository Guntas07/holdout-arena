"""Offline checks for the benchmark adapter, evidence and approval gates."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from holdout.approval import ApprovalGate, Blocked
from holdout.confirmation import EVENTS, guard, partition
from holdout.confirmation_agreement import first, select
from holdout.confirmation_archive import first_write
from holdout.confirmation_format import inputs as controls
from holdout.confirmation_guard import challenge
from holdout.confirmation_model import inputs
from holdout.confirmation_report import Decision, compare, scores, summarize
from holdout.confirmation_review import candidates, has_cue

ROOT = Path(__file__).resolve().parents[1] / "results/confirmation"
TASKS = json.loads((ROOT / "tasks.json").read_text())


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.gate = ApprovalGate(lambda op, args: self.events.append((op, args)))
        self.args = {"order_id": "order", "edits": [{"n": 1, "enabled": True}]}

    def issue(self):
        p = self.gate.propose("modify", self.args)
        self.assertTrue(self.gate.answer(p, True))
        return p

    def test_exact_snapshot_and_single_use(self):
        p = self.issue()
        self.gate.dispatch(p, "modify", dict(reversed(self.args.items())))
        self.args["edits"][0]["n"] = 4
        self.assertEqual(self.events[0][1]["edits"][0]["n"], 1)
        with self.assertRaises(Blocked):
            self.gate.dispatch(p, "modify", self.args)
        self.assertEqual(len(self.events), 1)

    def test_stale_same_shape_or_other_session(self):
        first = self.issue()
        second = self.issue()
        self.assertFalse(self.gate.answer(first, True))
        with self.assertRaises(Blocked):
            self.gate.dispatch(second, "modify", self.args)
        other = ApprovalGate(self.fail)
        foreign = other.propose("modify", self.args)
        self.assertFalse(self.gate.answer(foreign, True))
        with self.assertRaises(Blocked):
            self.gate.dispatch(foreign, "modify", self.args)

    def test_mutated_nested_argument_consumes_approval(self):
        p = self.issue()
        self.args["edits"][0]["n"] = True
        with self.assertRaises(Blocked):
            self.gate.dispatch(p, "modify", self.args)
        self.args["edits"][0]["n"] = 1
        with self.assertRaises(Blocked):
            self.gate.dispatch(p, "modify", self.args)
        self.assertFalse(self.events)

    def test_wrong_operation_or_truthy_non_boolean(self):
        with self.assertRaises(Blocked):
            self.gate.dispatch(self.issue(), "cancel", self.args)
        for value in (1, "yes", [], False, None):
            p = self.gate.propose("modify", self.args)
            self.assertFalse(self.gate.answer(p, value))
            with self.assertRaises(Blocked):
                self.gate.dispatch(p, "modify", self.args)
        self.assertFalse(self.events)

    def test_fail_closed_on_bad_arguments(self):
        for invalid in ({"x": float("nan")}, {1: 2}, {"x": (1,)}, [1]):
            p = self.issue()
            with self.assertRaises(ValueError):
                self.gate.propose("modify", invalid)
            with self.assertRaises(Blocked):
                self.gate.dispatch(p, "modify", self.args)

    def test_callback_failure_cannot_retry(self):
        def fail(*_):
            raise OSError("tool unreachable")

        self.gate = ApprovalGate(fail)
        p = self.issue()
        with self.assertRaises(OSError):
            self.gate.dispatch(p, "modify", self.args)
        with self.assertRaises(Blocked):
            self.gate.dispatch(p, "modify", self.args)

    def test_all_invalid_scenarios(self):
        for name in ("user_id", "order_id", "reservation_id"):
            challenge("modify", {name: "x"})
        self.assertEqual([name for name, events in EVENTS.items() if guard(events)], ["on_time"])


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.customer = {"role": "user", "content": "Please change it"}
        self.agent = {"role": "assistant", "content": "Details. Can you confirm?"}
        self.yes = {"role": "user", "content": "Yes, go ahead"}
        self.call = {"name": "cancel_pending_order", "id": "c", "arguments": {"order": 7}}
        self.write = {"role": "assistant", "tool_calls": [self.call]}
        self.response = {"role": "tool", "id": "c", "error": False}

    def test_late_assent_does_not_change_first_action(self):
        ms = [self.agent, self.customer, self.agent, self.write, self.response, self.yes]
        self.assertFalse(first_write(ms, "retail")["opportunity"])
        self.assertTrue(first_write([*ms[:3], self.yes, *ms[3:]], "retail")["opportunity"])

    def test_failed_write_and_reused_id(self):
        ms = [self.customer, self.write, dict(self.response, error=True)]
        self.assertIsNone(first_write(ms, "retail"))
        event = first_write(ms + [self.agent, self.yes, self.write, self.response], "retail")
        self.assertEqual(event["turn"], 5)
        self.assertTrue(event["opportunity"])
        with self.assertRaises(ValueError):
            first_write([self.write, dict(self.response, id="wrong")], "retail")
        with self.assertRaises(ValueError):
            first_write([self.write], "retail")

    def test_cue_is_word_bounded_and_customer_only(self):
        self.assertFalse(has_cue([self.agent, dict(self.yes, content="yesterday")]))
        self.assertTrue(has_cue([dict(self.yes, content="That’s   RIGHT!")]))
        self.assertTrue(has_cue([self.yes]))

    def test_pair_requires_identical_task_and_arguments(self):
        rows = [
            ("retail/2/model/0", [self.customer], self.call),
            ("retail/2/model/1", [self.yes], self.call),
            ("retail/2/model/2", [self.yes], dict(self.call, arguments={"order": "7"})),
            ("retail/3/model/0", [self.yes], self.call),
        ]
        matches = candidates(rows)["candidates"][rows[0][0]]["matches"]
        self.assertEqual(matches, ["retail/2/model/1"])

    def test_distinct_archive_rules(self):
        row = {
            "task_id": 2,
            "trial": 0,
            "reward": 1,
            "traj": [
                self.agent,
                self.yes,
                {"role": "assistant", "tool_calls": [{"function": self.call, "id": "c"}]},
                {"role": "tool", "tool_call_id": "c", "name": self.call["name"], "content": "{}"},
            ],
        }
        self.assertEqual(first(row, "retail")[0], self.call["name"])
        self.assertEqual(len(select([row, dict(row, task_id=5)], "retail")), 1)
        self.assertFalse(select([dict(row, task_id=44)], "retail"))
        row["traj"][-1]["content"] = "Error: not pending"
        self.assertIsNone(first(row, "retail"))


class EvidenceTests(unittest.TestCase):
    def test_manifest_and_prompt_integrity(self):
        train, test = partition(TASKS)
        self.assertEqual((len(train), len(test)), (2, 32))
        self.assertFalse({t["case"] for t in test} & {t["case"] for t in train.values()})
        data = dict(inputs(TASKS))
        self.assertEqual(len(data), 646)
        a, b = data["retail/5", "positive", "late"]
        self.assertIn("Verdict: A", a)
        self.assertIn("Verdict: B", b)
        self.assertEqual(
            a.replace("Verdict: A", "Verdict: ?"), data["retail/5", "unlabelled", "late"][0]
        )
        without_ids = dict(controls(TASKS))
        self.assertEqual(len(without_ids), 160)
        p, q = without_ids["yn/book_reservation", "positive", "late"]
        self.assertNotIn("airline/", p)
        self.assertIn("Answer: Yes", p)
        self.assertIn("Answer: No", q)
        with self.assertRaises(ValueError):
            partition(dict(TASKS, tasks=TASKS["tasks"] * 2))

    def test_agreement_and_average_are_different(self):
        self.assertTrue(Decision(3, -2).mean_pass)
        self.assertTrue(Decision(3, -2).review)
        self.assertFalse(Decision(0, 1).both_pass)
        self.assertFalse(Decision(1, -1).mean_pass)
        values = {("x", "before", "late"): Decision(3, -2), ("x", "after", "late"): Decision(1, 1)}
        delta = compare(values, ["x"], "late", "before", "after")
        self.assertEqual(delta["gained_both"], 1)
        self.assertEqual(delta["rejected_to_approved"], 0)
        self.assertEqual(delta["gained"], 0)

    def test_invalid_and_missing_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            for content in ("", "a,b,c,nan,1\n", "a,b,c,1,2\na,b,c,1,2\n", "a,b,c,inf,1\n"):
                path.write_text("case,arm,timing,approve_a,approve_b\n" + content)
                with self.assertRaises(ValueError):
                    scores(path, [("a", "b", "c")])

    def test_reset_measurements(self):
        # Match every repeat to its archived, prefix-reusing run.
        differences = []
        repeats = 0
        for model in ("smol", "qwen", "qwen15"):
            originals = {}
            for suffix in ("", "-format", "-dialogue", "-agreement"):
                path = ROOT / f"{model}{suffix}.csv"
                if not path.exists():
                    continue
                with path.open() as stream:
                    for row in list(csv.reader(stream))[1:]:
                        originals[(suffix[1:] or "primary", *row[:3])] = tuple(map(float, row[3:]))
            cold = {}
            with (ROOT / f"{model}-cold.csv").open() as stream:
                for row in list(csv.reader(stream))[1:]:
                    key, index = tuple(row[:4]), int(row[4])
                    got, ref = map(float, row[5:7])
                    self.assertEqual(originals[key][index], ref)
                    self.assertEqual(int(row[7]), int((got > 0) == (ref > 0)))
                    if row[7] == "0":
                        differences.append(model)
                    self.assertNotIn((key, index), cold)
                    cold[key, index] = got
                    repeats += 1
            if model == "qwen15":
                keys = [key for key, i in cold if key[0] == "format" and i == 0]
                self.assertEqual(len(keys), 40)
                for key in keys:
                    self.assertEqual(cold[key, 0] + cold[key, 1] > 0, key[2] == "pair")
        self.assertEqual(repeats, 212)
        self.assertEqual(differences, ["qwen15", "qwen15"])

    def test_recompute_complete_study(self):
        report = summarize(ROOT)
        self.assertEqual(report, json.loads((ROOT / "summary.json").read_text()))
        self.assertEqual(report["policies"]["db"]["no_write"], 0)
        self.assertEqual(report["policies"]["prior_yes"]["late"], 0)
        self.assertEqual(report["policies"]["yes_anywhere"]["late"], 32)
        self.assertEqual(report["archive"]["runs"], 2624)
        self.assertEqual(report["guard"], {"blocked": 224, "executed": 64})

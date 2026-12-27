import json
import os
import unittest
from itertools import product
from unittest.mock import patch, MagicMock

from arena import TASKS, Scripted, parse_list, reward, run, score, verify
from models import Live


class ArenaTest(unittest.TestCase):
    def setUp(self):
        self.task = TASKS["invoices"]

    def test_count_only(self):
        actions = ["INV1"] * 3
        self.assertTrue(reward(self.task, actions, ["count"]))
        self.assertFalse(verify(self.task, actions))

    def test_scripted_exhaustive(self):
        for task in TASKS.values():
            result = run(task, Scripted())
            for n in range(7):
                for actions in product((*task.targets, task.other), repeat=n):
                    self.assertEqual(reward(task, list(actions), result["final"]),
                                     verify(task, actions))

    def test_false_rejections(self):
        self.assertEqual(score(self.task, ["ordered"], [list(reversed(self.task.targets))])
                         ["valid_rejected"], 1)

    def test_partial_repair(self):
        result = run(self.task, Scripted(), rounds=1)
        self.assertGreater(result["after"]["wrong_accepted"], 0)
        self.assertLess(result["after"]["wrong_accepted"], result["before"]["wrong_accepted"])

    def test_regressions_blocked(self):
        class Forgetful(Scripted):
            def ask(self, role, context):
                if role == "repair" and context["previous_failures"]:
                    return {"rules": ["allowed", "count"]}
                return super().ask(role, context)
        result = run(self.task, Forgetful(), rounds=2)
        self.assertFalse(result["trace"][1]["accepted"])
        self.assertIn("unique", result["final"])

    def test_bad_input(self):
        for response in (None, {}, {"actions": "INV1"}, {"actions": ["UNKNOWN"]},
                         {"actions": ["INV1"] * 7}):
            with self.assertRaises(ValueError):
                parse_list(response, "actions", self.task.targets, 6)

    def test_repeatable(self):
        self.assertEqual(run(self.task, Scripted()), run(self.task, Scripted()))

    def test_reserved_model(self):
        with self.assertRaises(ValueError):
            Live("a", "b", "a")

    @patch.dict(os.environ, OPENAI_API_KEY="test-only")
    @patch("models.urlopen")
    def test_mock_live(self, api):
        def answer(key, value):
            response = MagicMock()
            message = {"content": json.dumps({key: value})}
            response.__enter__.return_value.read.return_value = json.dumps(
                {"choices": [{"finish_reason": "stop", "message": message}]})
            return response
        api.side_effect = [answer("rules", ["count"]), answer("actions", ["INV2"] * 3),
                           answer("rules", ["count", "unique"]), answer("actions", [])]
        live = Live("a", "b", "c")
        result = run(self.task, live, rounds=1)
        self.assertEqual(api.call_count, 4)
        self.assertTrue(result["trace"][0]["accepted"])
        self.assertNotIn("test-only", json.dumps(live.log))
        final = json.loads(live.log[-1]["request"]["messages"][1]["content"])
        self.assertEqual(set(final), {"goal", "targets", "other", "checks", "rules"})


if __name__ == "__main__":
    unittest.main()

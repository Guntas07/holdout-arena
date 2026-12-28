import unittest

from holdout.game import audit, experiment, fit, layouts, neighbors, train
from holdout.tasks import FAMILIES, brackets, counter, maze, tiles


EXACT = {
    "tiles": ("three", "palette", "distinct", "precedence"),
    "maze": ("finish", "inside", "clear", "light"),
    "brackets": ("length", "nested", "quota", "opening"),
    "counter": ("target", "bounded", "once"),
}


class TestPuzzles(unittest.TestCase):
    def test_every_sequence_on_every_layout(self):
        # A separately implemented exact grader must agree on the complete space.
        for task, (make, pool) in FAMILIES.items():
            for item in pool:
                world = make(item)
                with self.subTest(task=task, item=item):
                    total = valid = 0
                    for seq in world.moves():
                        total += 1
                        valid += world.valid(seq)
                        if world.accepts(EXACT[task], seq) != world.valid(seq):
                            self.fail(f"Mismatch on {seq!r} for {world.goal}")
                    self.assertGreater(valid, 1)
                    self.assertEqual(total, sum(len(world.alphabet) ** i
                                                for i in range(world.limit + 1)))

    def test_layout_goals_unique(self):
        for task, (make, pool) in FAMILIES.items():
            self.assertEqual(len(set(make(x).goal for x in pool)), len(pool))
            self.assertEqual(len(set(w.goal for w in layouts(task, 7))), 4)

    def test_position_and_order(self):
        w = tiles(tuple("BDAC"))
        for s in ("BAD", "ABD", "BDA"):
            self.assertTrue(w.valid(s))
        for s in ("ADB", "BBC", "AAA", "", "BADB"):
            self.assertFalse(w.valid(s))

    def test_maze_revisit(self):
        w = maze((0, 8, 1, 3))
        self.assertTrue(w.valid("RLRRDD"))
        self.assertFalse(w.valid("DDRR"))
        self.assertFalse(w.valid("URRDDD"))
        self.assertTrue(w.accepts(w.start, "URRDDD"))

    def test_crossed_brackets(self):
        w = brackets((1, "("))
        self.assertTrue(w.accepts(w.start, "([)]()"))
        self.assertFalse(w.valid("([)]()"))
        self.assertTrue(w.valid("([])()"))

    def test_transient_counter_overflow(self):
        w = counter((2, 4, 4))
        self.assertTrue(w.valid("D"))
        self.assertFalse(w.valid("D+-"))
        self.assertTrue(w.accepts(w.start, "D+-"))

    def test_neighbors(self):
        w = tiles(tuple("ABCD"))
        n = neighbors(w, "ABC")
        self.assertTrue({"ACB", "ABD", "AB", "DABC", "CBA"} <= set(n))
        self.assertEqual(len(n), len(set(n)))
        self.assertNotIn("ABC", n)
        self.assertNotIn("ABCDA", neighbors(w, "ABCD"))

    def test_grouped_counts_match_direct_evaluation(self):
        for task in FAMILIES:
            world = layouts(task, 42)[0]
            rules = tuple(world.checks)[::2]
            counts = audit([world], rules)
            wrong = {s for s in world.moves() if not world.valid(s)}
            good = set(world.moves()) - wrong
            passed = {s for s in world.moves() if world.accepts(rules, s)}
            near = {s for g in good for s in neighbors(world, g)} & wrong
            self.assertEqual(counts, dict(valid=len(good), wrong=len(wrong),
                                         passed_wrong=len(wrong & passed),
                                         rejected_valid=len(good - passed),
                                         near=len(near), passed_near=len(near & passed)))


class TestRounds(unittest.TestCase):
    def test_brief_numbers(self):
        result = experiment("tiles", 7, 6, ["duel", "random"])["results"]
        for method, a, b in (("initial", 183, 0), ("random", 18, 3), ("duel", 0, 0)):
            row = result[method]["audit"]
            self.assertEqual((row["passed_wrong"], row["wrong"]), (a, 1014))
            self.assertEqual((row["rejected_valid"], row["valid"]), (b, 9))

    def test_later_edits_preserve_prior_mistakes(self):
        for name in FAMILIES:
            world = layouts(name, 12)[0]
            steps, rules = train(world, world.start, "duel", 8, 12, None)
            for event in steps:
                self.assertEqual(world.accepts(rules, event["moves"]), event["valid"])
            self.assertTrue(world.accepts(rules, world.example()))

    def test_detects_false_negatives(self):
        world = tiles(tuple("BDAC"))
        fixed = fit(world, ("adjacent", "three"), {"ABD": True, "BAD": True, "AAA": False})
        self.assertNotIn("adjacent", fixed)

    def test_reject_regression(self):
        class BadBuilder:
            challenges = repairs = True

            def challenge(self, world, rules, history, strategy):
                return ["AAA", "ADC"][len(history)]

            def build(self, world, rules, labels):
                return ("distinct",) if len(labels) == 2 else ("palette",)

        world = tiles(tuple("BDAC"))
        steps, rules = train(world, world.start, "duel", 2, 7, BadBuilder())
        self.assertTrue(steps[0]["kept"])
        self.assertFalse(steps[1]["kept"])
        self.assertEqual(rules, ("distinct",))

    def test_no_feedback_from_transfer(self):
        class Spy:
            repairs = challenges = probe = True

            def __init__(self):
                self.calls = []

            def challenge(self, world, rules, history, strategy):
                self.calls.append((strategy, world.goal, list(history)))
                return ""

        spy = Spy()
        trial = experiment("maze", 4, 2, ["duel", "review"], spy)
        for name, goal, history in spy.calls:
            if name == "probe":
                self.assertEqual(goal, trial["transfer"][0])
                self.assertFalse(history)
            else:
                self.assertEqual(goal, trial["train"])
                self.assertTrue(all(isinstance(s, str) for s in history))

    def test_repeatability(self):
        self.assertEqual(experiment("maze", 7, 6, ["random"]),
                         experiment("maze", 7, 6, ["random"]))

    def test_perfect_training_can_hide_missing_beacon(self):
        result = experiment("maze", 9, 6, ["duel"])["results"]["duel"]
        self.assertEqual(result["dev_audit"]["passed_wrong"], 0)
        self.assertEqual(result["dev_audit"]["rejected_valid"], 0)
        self.assertEqual(result["audit"]["passed_wrong"], 14)
        self.assertEqual(result["witness"]["moves"], "LDLD")
        self.assertFalse(result["witness"]["valid"])

    def test_invalid_reference_in_model_draft_is_repairable(self):
        world = tiles(tuple("BDAC"))
        self.assertFalse(world.accepts(("starts_first",), world.example()))
        steps, final = train(world, EXACT["tiles"] + ("starts_first",), "duel", 6, 1, None)
        self.assertTrue(any(e["moves"] == world.example() for e in steps))
        self.assertTrue(world.accepts(final, world.example()))

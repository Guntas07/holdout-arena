import itertools
import math
import unittest
from dataclasses import replace
from statistics import mean

from holdout.audit_budget import fit, moments, subset
from holdout.review_cutoff import split_rule
from holdout.review_policy import (
    arms,
    credit,
    evaluate,
    load_cases,
    rollout,
    standardized,
    train,
)
from holdout.review_signs import sign_rule, verify_bound


class BudgetTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for args in ((0, 0), (1, 1), (8, -1), (8, 9), (33, 2), (4, True), (2.0, 1)):
            with self.assertRaises(ValueError):
                fit(*args)
        for reviews in (
            {0: 1},
            {-1: 0, 1: 1},
            {8: 0, 2: 1},
            {0: 1, 1: 2},
            {0: False, 1: 1},
            {0: 1, "1": 0},
            [0, 1],
        ):
            with self.assertRaises(ValueError):
                fit(8, 2).advantages(reviews)
        with self.assertRaises(ValueError):
            moments(fit(8, 2), 0)
        for n, b in ((3, 4), (16, 7), (16, 4.0)):
            with self.assertRaises(ValueError):
                split_rule(n, b)

    def test_every_label_and_every_subset_through_eight(self):
        for n in range(2, 9):
            for b in range(n + 1):
                reviews = list(itertools.combinations(range(n), b))
                for checked in (True, False):
                    rule = fit(n, b, checked_only=checked)
                    verify_bound(rule)
                    expected = {s: moments(rule, s) for s in range(1, n)}
                    largest = 0
                    for y in itertools.product(range(2), repeat=n):
                        target = standardized(y)
                        first, square = [0.0] * n, 0
                        for ix in reviews:
                            a = rule.advantages({i: y[i] for i in ix})
                            self.assertAlmostEqual(sum(a), 0)
                            for i, v in enumerate(a):
                                if checked and i not in ix:
                                    self.assertEqual(v, 0)
                                first[i] += v / len(reviews)
                                square += v * v / len(reviews)
                        if sum(y) in (0, n):
                            self.assertLess(max(map(abs, first)), 1e-10)
                            continue
                        scale, variance, _ = expected[sum(y)]
                        for actual, unit in zip(first, target):
                            self.assertAlmostEqual(actual, unit * scale)
                        self.assertAlmostEqual((square - sum(v * v for v in first)) / n, variance)
                        largest = max(largest, math.dist(first, target) / math.sqrt(n))
                    self.assertAlmostEqual(largest, rule.bias)
                    threshold = n // 2 * 2 - int(not checked)
                    self.assertEqual(rule.bias == 0, b >= threshold)

    def test_extra_review_is_average_of_leave_one_out(self):
        for n in (7, 8, 16, 32):
            for b in range(2, n, 2):
                even, odd = fit(n, b), fit(n, b + 1)
                for t in range(b + 2):
                    y = {j: int(j < t) for j in range(b + 1)}
                    sub = [even.advantages({i: v for i, v in y.items() if i != omit}) for omit in y]
                    for x, column in zip(odd.advantages(y), zip(*sub)):
                        self.assertAlmostEqual(x, mean(column))
                for s in range(1, n):
                    self.assertLessEqual(moments(odd, s)[1], moments(even, s)[1] + 1e-10)

    def test_optimality_certificates(self):
        improvements = []
        for n in (7, 8, 16, 32):
            for b in range(n + 1):
                signed, safe = fit(n, b), sign_rule(n, b)
                verify_bound(signed)
                verify_bound(fit(n, b, checked_only=False))
                verify_bound(safe, sign=True)
                self.assertGreaterEqual(safe.bias + 1e-10, signed.bias)
                self.assertLessEqual(safe.bias, subset(n, b, rescale=True).bias + 1e-10)
                if b % 2 and sign_rule(n, b - 1).bias - safe.bias > 1e-10:
                    improvements.append((n, b))
        self.assertEqual(improvements, [(32, b) for b in (5, 7, 9, 11, 13, 15)])

    def test_certificate_corruption(self):
        r = sign_rule(32, 4)
        for bad in (
            fit(32, 4),
            replace(r, dual=()),
            replace(r, bias=0.01),
            replace(r, dual=((1, 1.0),)),
            replace(r, weights=(0.0,) * 5),
        ):
            with self.assertRaises(ValueError):
                verify_bound(bad, sign=True)

    def test_closed_form_and_cutoffs(self):
        for b, boundary in ((4, 18), (5, 70)):
            for n in range(b, 130):
                r = split_rule(n, b, preserve_sign=False)
                p = split_rule(n, b)
                self.assertEqual(r.weights[2] < 0, n >= boundary)
                self.assertEqual(p.weights[2] == 0, n >= boundary)
                if n <= 32:
                    for original, check in ((fit(n, b), r), (sign_rule(n, b), p)):
                        verify_bound(check, sign=check is p)
                        self.assertAlmostEqual(original.bias, check.bias)
                        for x, y in zip(original.weights, check.weights):
                            self.assertAlmostEqual(x, y)

    def test_four_reviews_split_two_two(self):
        labels = {0: 1, 12: 1, 19: 0, 23: 0}
        wrong = fit(32, 4).advantages(labels)
        self.assertGreater(wrong[19], 6.29)
        self.assertEqual(sign_rule(32, 4).advantages(labels), (0.0,) * 32)
        repaired = sign_rule(32, 5).advantages({**labels, 17: 1})
        self.assertLess(repaired[19], 0)
        self.assertGreater(repaired[17], 0)
        self.assertEqual(repaired[1], 0)


class ApprovalLearningTests(unittest.TestCase):
    def test_rollout_and_score(self):
        case = next(iter(load_cases().values()))[0]
        p = (0.25, 0.75, 0.5)
        for reply in (0.1, 0.9):
            early = rollout(p, (reply, 0.01, 0.9), case)
            self.assertEqual((early[0], early[2], early[3]), (0, 1, (0.75, 0, 0)))
        yes = rollout(p, (0.1, 0.8, 0.1), case)
        self.assertEqual((yes[0], yes[3]), (1, (-0.25, 0.25, 0)))
        timeout = rollout(p, (0.9, 0.8, 0.8), case)
        self.assertEqual((timeout[0], timeout[2], timeout[3]), (1, 0, (-0.25, 0, -0.5)))
        for reply, second in ((0.9, 0.1), (0.1, 0.8)):
            self.assertEqual(rollout(p, (reply, 0.8, second), case)[0], 0)
        self.assertEqual(evaluate(p), (0.25, 0.4375, 0.5625, 0.375, 0.46875))

    def test_no_hidden_labels_in_training_credit(self):
        order = list(reversed(range(8)))
        for arm in arms(8):
            original = [(i % 2, 0, 1, ()) for i in range(8)]
            altered = [
                (1 - row[0] if i not in order[: arm.b] else row[0], *row[1:])
                for i, row in enumerate(original)
            ]
            self.assertEqual(credit(arm, original, order), credit(arm, altered, order))

    def test_full_credit_and_ties(self):
        for y in itertools.product((0, 1), repeat=8):
            out = fit(8, 8).advantages(dict(enumerate(y)))
            self.assertLess(math.dist(out, standardized(y)), 1e-12)

    def test_shared_random_streams(self):
        cases = load_cases()
        self.assertEqual(sum(map(len, cases.values())), 32)
        tiny = dict(list(cases.items())[:1])
        a, counts = train(32, 2, tiny)
        self.assertEqual((a, counts), train(32, 2, tiny))
        self.assertEqual(a["weighted5", 128], a["signed5", 128])
        self.assertGreater(counts["signed4"][4], 0)
        self.assertEqual(counts["weighted4"][4], 0)

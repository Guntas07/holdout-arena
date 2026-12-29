"""Run with the transfer extra for numerical and neural checks."""

import importlib.util
import itertools
import tempfile
import unittest
from pathlib import Path

from holdout.transfer.dialogues import TEST_OPS, TRAIN_OPS, cases
from holdout.transfer.order_cases import order_prompts

HAVE_STATS = all(importlib.util.find_spec(x) is not None for x in ("numpy", "scipy"))
if HAVE_STATS:
    import numpy as np
    from scipy.special import expit
    from scipy.stats import ttest_rel

    from holdout.transfer import inference, learning, reversal
    from holdout.transfer.backbone import TEMPERATURE


class PanelTests(unittest.TestCase):
    def test_disjoint_prompts_and_actions(self):
        self.assertFalse(set(TEST_OPS) & set(TRAIN_OPS))
        train, test = cases(True), cases(False)
        self.assertEqual((len(train), len(test)), (24, 16))
        for panel, count in ((train, 4), (test, 5)):
            self.assertTrue(all(len(c.states) == count for c in panel))
        self.assertEqual(len({p for c in train + test for p in c.states}), 176)

    def test_reversal_reorders_identical_messages(self):
        texts = order_prompts()
        self.assertEqual(len(texts), 80)
        self.assertEqual(len(set(texts)), 80)
        for a, b in zip(texts[::2], texts[1::2]):
            # The second line in the wrapper can have a fixed preamble.
            first, second = a.rsplit("\n", 1)
            end = b.rsplit("\n", 1)[1]
            self.assertTrue(first.endswith(end))
            self.assertEqual(first[: -len(end)] + second + "\n" + end, b)


@unittest.skipUnless(HAVE_STATS, "Install transfer dependencies")
class LearningTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(256, 32))
        self.d = rng.normal(size=32)
        self.model = learning.Residual(self.x, self.d, 1e-5)

    def test_signed_direction_and_derivative(self):
        theta = np.arange(33) * 0.01
        shift = self.model.features @ theta
        logits, d = self.model.logits(slice(None), shift)
        adapter = self.model.export(theta)
        new = self.x + np.outer(self.x @ adapter["row"] + adapter["bias"], adapter["axis"])
        direct = (new @ self.d) / np.sqrt((new**2).mean(1) + 1e-5) / TEMPERATURE
        np.testing.assert_allclose(logits, direct, atol=1e-12)
        hi = self.model.logits(slice(None), shift + 1e-5)[0]
        lo = self.model.logits(slice(None), shift - 1e-5)[0]
        np.testing.assert_allclose(d, (hi - lo) / 2e-5, atol=1e-8)

    def test_unchecked_draws_do_not_change_four_review_gradient(self):
        rng = np.random.default_rng(11)
        p = rng.random((4, 15, 4))
        draws = rng.random((15, 8, 3))
        a = learning.gradient(p, draws)
        draws[:, 4:, :] = 1 - draws[:, 4:, :]
        b = learning.gradient(p, draws)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        self.assertGreater(float(np.linalg.norm(a[-1] - b[-1])), 0)

    def test_enumerate_branch_probabilities(self):
        for p in itertools.product((0.0, 0.35, 1.0), repeat=5):
            early, risk, done, success, withdrawn = learning.outcomes(np.array(p))
            ref = np.zeros(4)
            for state, mass in enumerate([0, 0.5, 0.25, 0.25, 1.0]):
                if not state:
                    continue
                for first, second in itertools.product((0, 1), repeat=2):
                    weight = (
                        mass
                        * (p[0] if first else 1 - p[0])
                        * (p[state] if second else 1 - p[state])
                    )
                    if state == 4:
                        ref[3] += weight * bool(first or second)
                        continue
                    ref[0] += weight * bool(first or (second and state != 1))
                    ref[1] += weight * 2 * bool(not first and second and state == 1)
                    ref[2] += weight * bool(not first and (second == (state == 1)))
            self.assertAlmostEqual(early, p[0])
            np.testing.assert_allclose([risk, done, success, withdrawn], ref, atol=1e-12)

    def test_kernel_matches_direct_optimization(self):
        # A second implementation works in the original parameter space,
        # explicitly visiting states under each sampled binary action.
        for order in (False, True):
            observed = learning.optimize(
                self.model, "smol135", (2134, 2135), 1, compare_order=order
            )
            rules = [learning.RULES["weighted4"]] * 2 if order else list(learning.RULES.values())
            for j, seed in enumerate((2134, 2135)):
                ids, draws = learning.schedule("smol135", seed, 1)
                for a, rule in enumerate(rules):
                    theta = np.zeros(33)
                    for c, draw in zip(ids, draws):
                        ix = list(range(4 * c, 4 * c + 4)) + [176 + 2 * c, 177 + 2 * c]
                        phi = self.model.features[ix]
                        logits, slope = self.model.logits(ix, phi @ theta)
                        p = expit(logits)
                        labels, paths = {}, []
                        for k, (u, v, w) in enumerate(draw[: rule.b]):
                            state = 1 if u < 0.5 else 2 if u < 0.75 else 3
                            if order and a == 1:
                                if u < 0.125:
                                    state = 4
                                if 0.5 <= u < 0.625:
                                    state = 5
                            early = v < p[0]
                            act = w < p[state]
                            labels[k] = int(not early and (act == (u < 0.5)))
                            g = (int(early) - p[0]) * slope[0] * phi[0]
                            if not early:
                                g += (int(act) - p[state]) * slope[state] * phi[state]
                            paths.append(g)
                        advantage = rule.advantages(labels)
                        theta += 0.25 / 8 * sum(v * g for v, g in zip(advantage, paths))
                    np.testing.assert_allclose(theta, observed[a, j], atol=1e-12)

    def test_no_test_feature_leakage_and_same_control(self):
        y = self.x.copy()
        y[96:176] += 100
        y[224:] -= 100
        other = learning.Residual(y, self.d, 1e-5)
        for model in (self.model, other):
            a = learning.optimize(model, "qwen05", (3002,), 2)
            b = learning.optimize(model, "qwen05", (3002,), 2, compare_order=True)
            np.testing.assert_allclose(a[2], b[0], atol=1e-12)
            if model is self.model:
                original = (a, b)
            else:
                np.testing.assert_allclose(a, original[0], atol=1e-12)
                np.testing.assert_allclose(b, original[1], atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install PyTorch")
    def test_torch_autograd_through_full_rmsnorm(self):
        import torch

        theta = torch.linspace(-0.1, 0.04, 33, dtype=torch.float64, requires_grad=True)
        phi = torch.from_numpy(self.model.features)
        u = torch.from_numpy(self.model.axis)
        x = torch.from_numpy(self.x)
        y = x + self.model.unit * (phi @ theta).unsqueeze(1) * u
        logits = (
            (y / torch.sqrt((y * y).mean(1, keepdim=True) + 1e-5))
            @ torch.from_numpy(self.d)
            / TEMPERATURE
        )
        decisions = torch.arange(len(logits)) % 2
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, decisions.double(), reduction="sum"
        )
        loss.backward()
        z, slope = self.model.logits(slice(None), self.model.features @ theta.detach().numpy())
        analytic = self.model.features.T @ ((expit(z) - decisions.numpy()) * slope)
        np.testing.assert_allclose(analytic, theta.grad.numpy(), atol=1e-10)


@unittest.skipUnless(HAVE_STATS, "Install transfer dependencies")
class StatisticsTests(unittest.TestCase):
    def test_noninferiority_direction_and_family(self):
        rng = np.random.default_rng(999)
        y = rng.uniform(0.1, 0.2, 64)
        x = y + rng.normal(0.009, 0.006, 64)
        indices = rng.integers(0, 64, size=(2000, 64))
        out = inference.paired(x - y, indices)
        scipy_p = ttest_rel(x, y + 0.01, alternative="less").pvalue
        self.assertAlmostEqual(out["p_adjusted"], min(1, 8 * scipy_p), places=10)
        self.assertFalse(inference.paired(x - y + 0.03, indices)["pass"])
        self.assertTrue(inference.paired(x - y - 0.03, indices)["pass"])
        for bad in (np.zeros(64), np.ones(63), np.full(64, np.nan)):
            with self.assertRaises(ValueError):
                inference.paired(bad, indices)

    def test_missing_or_duplicate_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            values = (0.5, 0.625, 0.25, 0.25, 0.7)
            rows = [(s, a, values) for s in learning.SEEDS for a in ("initial", *learning.RULES)]
            for broken in (
                rows[1:],
                rows + [rows[0]],
                rows[:-1] + [(1063, "full", (0.0, 1.0, 1.0, 0.5, 0.1))],
            ):
                learning.write_rows(path, broken)
                with self.assertRaises(ValueError):
                    inference.read_rows(path, "smol135")
                path.unlink()
            self.assertTrue(set(reversal.SEEDS).isdisjoint(learning.SEEDS))

    def test_verify_keeps_decisions_exact(self):
        from transfer import matches

        expected = {"test": {"upper": 0.0001, "pass": True, "p": 1e-25}}
        self.assertTrue(
            matches(expected, {"test": dict(expected["test"], upper=0.000100000000001)})
        )
        self.assertFalse(matches(expected, {"test": dict(expected["test"], p=0.0)}))
        self.assertFalse(matches(expected, {"test": dict(expected["test"], **{"pass": 1})}))
        self.assertFalse(matches(expected, {"test": dict(expected["test"], **{"pass": False})}))
        self.assertFalse(matches(expected, {"test": dict(expected["test"], extra=True)}))

    def test_case_table_verifies_panel_and_reconciles_means(self):
        import csv

        from checks.approval_cases import verify_case_table
        from holdout.transfer.backbone import MODELS

        summary = {}
        rows = [("model", "arm", "case", *reversal.FIELDS)]
        for section, names, fields in (
            ("results", ("initial", *learning.RULES), learning.METRICS),
            ("order_exploratory", reversal.ARMS, reversal.FIELDS),
        ):
            summary[section] = {}
            for key in MODELS:
                means = {a: dict.fromkeys(fields, 0.25) for a in names}
                summary[section][key] = {"means": means}
                for a in names:
                    for c in cases(False):
                        rows.append(
                            (key, a, c.name, *(means[a].get(f, "") for f in reversal.FIELDS))
                        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.csv"

            def check(table):
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows(table)
                verify_case_table(path, summary)

            check(rows)
            with self.assertRaises(ValueError):
                check(rows[:-1])
            with self.assertRaises(ValueError):
                check(rows + [rows[-1]])
            with self.assertRaises(AssertionError):
                check(rows[:-1] + [(*rows[-1][:-1], 0.75)])


class ContrastPanelTests(unittest.TestCase):
    def test_final_refusal_and_proposal_identical_within_pairs(self):
        from holdout.transfer.contrast_cases import OPERATIONS, contrast_prompts

        texts = contrast_prompts()
        self.assertEqual(len(texts), 48)
        self.assertEqual(len(set(texts)), len(texts))
        self.assertTrue(set(OPERATIONS).isdisjoint((*TRAIN_OPS, *TEST_OPS)))
        for left, right in zip(texts[::2], texts[1::2]):
            a, b, c = left.splitlines()
            x, y, z = right.splitlines()
            self.assertEqual((a, c), (x, z))
            self.assertNotEqual(b, y)

    @unittest.skipUnless(HAVE_STATS, "Install transfer dependencies")
    def test_contrasts_match_independent_paired_reference(self):
        from holdout.transfer import contrast as C

        self.assertTrue(set(C.SEEDS).isdisjoint((*learning.SEEDS, *reversal.SEEDS)))
        rows = np.random.default_rng(283).uniform(0.1, 0.8, size=(64, 4))
        rows[:, 2] += 0.09
        report = C.analyze(rows)
        cy, cn, ty, tn = rows.T
        for metric, first, second in (("withdrawal", ty, cy), ("interaction", ty - tn, cy - cn)):
            ref = ttest_rel(first, second)
            ci = ref.confidence_interval(confidence_level=1 - 0.05 / 6)
            observed = report[metric]
            self.assertAlmostEqual(observed["effect"], np.mean(first - second))
            self.assertAlmostEqual(observed["lower"], ci.low)
            self.assertAlmostEqual(observed["upper"], ci.high)
            self.assertAlmostEqual(observed["p_adjusted"], min(1, 6 * ref.pvalue))
        for invalid in (rows[:63], rows * 3, np.full_like(rows, np.nan), np.ones_like(rows)):
            with self.assertRaises(ValueError):
                C.analyze(invalid)

    @unittest.skipUnless(HAVE_STATS, "Install transfer dependencies")
    def test_contrast_table_roundtrip_out_of_order(self):
        from holdout.transfer import contrast as C

        values = np.random.default_rng(8).uniform(size=(64, 4))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.csv"
            C.write_table(file, "seed", C.SEEDS[::-1], values[::-1])
            np.testing.assert_allclose(values, C.read_table(file, "seed", C.SEEDS), atol=1e-12)
            with file.open("a") as f:
                f.write("3000,0.1,0.2,0.3,0.4\n")
            with self.assertRaises(ValueError):
                C.read_table(file, "seed", C.SEEDS)

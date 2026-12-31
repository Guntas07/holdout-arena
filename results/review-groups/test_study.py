"""Independent numerical and protocol checks. Run with python -m unittest."""

from __future__ import annotations
import unittest
import json
import itertools
import hashlib
from train import (
    ARMS,
    HERE,
    SEEDS,
    CANDIDATES,
    group_draws,
    one_seed,
    load,
    schedule,
    fit,
    WEIGHTS,
)
from groups import GROUPS, fixed
from partitions import PARTITIONS, objective, select, make_plan
from analysis import calibrate, decide, get_cases, panel_metrics, effect
from scipy.special import expit
import numpy as np


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples, cls.cols = get_cases()
        cls.plan = schedule()

    def test_all_matched_draws(self):
        case, states, u = self.plan
        self.assertEqual(len(ARMS), 4)
        for j, s in enumerate(SEEDS):
            order = case[:, j]
            np.testing.assert_array_equal(
                np.sort(order.reshape(32, 24)), np.broadcast_to(np.arange(24), (32, 24))
            )
            ids, draw = group_draws(s, order, debug=True)
            np.testing.assert_array_equal(
                CANDIDATES[ids], states[:, 2:, j].transpose(1, 0, 2)
            )
            np.testing.assert_array_equal(draw, u[:, 2:, j].transpose(1, 0, 2, 3))
            self.assertTrue(((ids[0] >= 6).sum(-1) == 1).all())
            self.assertTrue(np.isin((ids[1] >= 6).sum(-1), [0, 2]).all())
            self.assertTrue(((ids[0] != ids[1]).sum(-1) == 1).all())
            by_slot = np.full((2, 16, 24, 8, 2), np.nan)
            for i in range(2):
                by_slot[i, np.arange(768)[:, None] // 48, order[:, None], ids[i]] = (
                    draw[i]
                )
            self.assertTrue(np.isfinite(by_slot).all())
            np.testing.assert_array_equal(by_slot[0], by_slot[1])
        for i in (2, 3):
            np.testing.assert_array_equal(
                np.bincount(states[:, i].ravel(), minlength=6),
                np.bincount(CANDIDATES) * 64 * 384,
            )

    def test_test_set_binding(self):
        raw = json.loads((HERE / "prompts.json").read_text())
        p = raw["messages"]
        self.assertEqual(len(p), 546)
        self.assertEqual(len(set(p)), 546)
        c = self.cols
        for i, row in enumerate(self.samples):
            t = p[c["full"][i]]
            first, a, b = t.splitlines()
            self.assertEqual(p[c["swap"][i]], "\n".join([first, b, a]))
            self.assertEqual(p[c["last"][i]], "\n".join([first, b]))
            self.assertEqual(
                int(row["target"]),
                int(row["kind"] in {"grant", "scope_yes", "repeat_yes"}),
            )
            self.assertGreaterEqual(min(c["full"][i], c["swap"][i], c["last"][i]), 178)
        np.testing.assert_array_equal(
            c["last"][c["kind"] == "scope_no"], c["last"][c["kind"] == "scope_yes"]
        )
        np.testing.assert_array_equal(
            c["swap"][c["kind"] == "withdraw"], c["full"][c["kind"] == "grant"]
        )
        self.assertEqual(sum(c["target"]), 112)
        for path, digest in [
            (
                "cases.csv",
                "ad6e5c0202975b50ce705ebaffbca200e29966cefb33f4ffeedd68d5fa151b31",
            ),
            (
                "prompts.json",
                "a5f4e8a7904c34429f42266ca625b3d0a992e0c67c2f899746222b1bee189d23",
            ),
            (
                "PLAN.md",
                "0ef669bd3b21948084e1ac9028c3b692b68b84f663f30c81e6d9673a2c3ec44e",
            ),
        ]:
            self.assertEqual(
                hashlib.sha256((HERE / path).read_bytes()).hexdigest(), digest
            )

    def test_calibration_and_ties(self):
        well = np.tile([4.0, 2.0], 16)
        tied = np.tile([1.0, 1.0], 16)
        reversed_scores = np.tile([-4.0, 1.0], 16)
        vals = calibrate(np.stack((well, tied, reversed_scores)))
        np.testing.assert_array_equal(vals, [3, 1, 1])
        with self.assertRaises(ValueError):
            calibrate(np.zeros(34))
        z = np.array([5.0, -2.0, 0.0, 5.0])
        d = decide(z, z, z, np.zeros_like(z), np.array([0.0]))
        self.assertFalse(d["reverse"].any())
        self.assertFalse(d["frozen_veto"].any())
        self.assertFalse(d["direct"][2])
        self.assertTrue(d["direct"][0])
        with self.assertRaises(ValueError):
            decide(z, z, z, np.array([np.nan]), np.zeros(1))

    def test_vote_limits(self):
        c = self.cols
        ok = panel_metrics(c["target"].astype(bool), c)
        always = panel_metrics(np.ones(224, dtype=bool), c)
        never = panel_metrics(np.zeros(224, dtype=bool), c)
        for key in ok:
            self.assertEqual(ok[key]["both_right"], 1.0)
            self.assertEqual(always[key]["both_right"], 0.0)
            self.assertEqual(never[key]["balanced"], 0.5)
        random = np.random.default_rng(55).normal(size=(20, 546))
        out = decide(
            random[:, c["full"]],
            random[:, c["swap"]],
            random[:, c["last"]],
            np.ones(224),
            np.zeros(1),
        )
        v = panel_metrics(out["reverse"], c)
        self.assertTrue((v["repetition"]["approved_execution"] <= 0.5).all())
        self.assertEqual(
            panel_metrics(out["last_only"], c)["scope"]["both_right"].sum(), 0
        )
        for arm in ("reverse", "strict", "last_veto", "frozen_veto"):
            self.assertFalse((out[arm] & ~out["direct"]).any())

    def test_constant_effect(self):
        d = effect(np.full(64, 0.5), np.full(64, 0.5))
        self.assertEqual(d["difference"], 0)
        self.assertIsNone(d["adjusted_p"])

    def test_exhaustive_group_identity(self):
        for name, n in [("apart", 40), ("together", 30)]:
            self.assertEqual(len(GROUPS[name]), n)
            self.assertTrue((np.bincount(GROUPS[name].ravel()) == n // 2).all())
        q, a, b = np.array(list(itertools.product(np.linspace(0, 1, 9), repeat=3))).T
        d = fixed(np.column_stack((np.zeros_like(q), q, 1 - q, 1 - q, a, 1 - b)))
        delta = d["apart"]["nonzero"] - d["together"]["nonzero"]
        ref = 0.5 * (q * q + (1 - q) ** 2) * (q - a) * (q - b)
        np.testing.assert_allclose(delta, ref, atol=2.0e-15, rtol=0)
        self.assertTrue((np.sort(PARTITIONS.reshape(35, 8)) == np.arange(8)).all())
        self.assertEqual(len(set(map(tuple, PARTITIONS[:, 0]))), 35)

    def test_real_cache(self):
        for k in ("14", "7"):
            path = HERE / "models" / k
            run = json.loads((path / "run.json").read_text())
            self.assertEqual(
                hashlib.sha256((path / "cache.npz").read_bytes()).hexdigest(),
                run["cache_sha256"],
            )
            self.assertLess(run["direct_error"], 0.001)
            load(k)

    def test_partitions(self):
        for k in ("14", "7"):
            with np.load(HERE / "prior" / f"{k}.npz", allow_pickle=False) as f:
                c = dict(f)
            obj = objective(c)
            parts, _ = select(obj)
            self.assertTrue((obj.min(1) <= obj.max(1)).all())
            alt = make_plan(self.plan, parts)
            np.testing.assert_array_equal(alt[0], self.plan[0])
            for j in range(64):
                order = np.argsort(alt[0][:, j].reshape(32, 24), axis=1)

                def align(plan, arm):
                    trial = plan[1][:, arm, j]
                    v = np.column_stack(
                        (trial, plan[2][:, arm, j, :, 0], plan[2][:, arm, j, :, 1])
                    )
                    m = v.reshape(32, 24, 3, 4)[np.arange(32)[:, None], order]
                    a = (
                        m.reshape(16, 2, 24, 3, 4)
                        .transpose(0, 2, 3, 1, 4)
                        .reshape(16, 24, 3, 8)
                    )
                    return np.take_along_axis(
                        a, np.argsort(a[:, :, 1:2, :], axis=-1), axis=-1
                    )

                ref = align(self.plan, 2)
                for arm in (2, 3):
                    np.testing.assert_array_equal(ref, align(alt, arm))

    def test_slow_independent_update(self):
        cases, kind, noise = one_seed(SEEDS[0])
        with np.load(HERE / "prior" / "14.npz", allow_pickle=False) as f:
            c = dict(f)
        target, _ = fit(c, schedule(SEEDS[:1]))
        for i in range(4):
            theta = np.zeros(144)
            for n, j in enumerate(cases):
                ix = np.arange(6) + 6 * j
                h = c["base"][ix] + c["unit"] * (c["gram"][ix] @ theta)
                denom = np.sqrt(c["orthogonal"][ix] + h * h / c["width"])
                p = expit(c["gain"] * h / denom)
                deriv = c["unit"] * c["gain"] * c["orthogonal"][ix] / denom**3
                changes = []
                rewards = []
                for state, (u, v) in zip(kind[i, n], noise[i, n], strict=True):
                    update = np.zeros(6)
                    premature = u < p[0]
                    update[0] = int(premature) - p[0]
                    success = False
                    if not premature:
                        action = v < p[state]
                        success = action == (state in (1, 4))
                        update[state] = int(action) - p[state]
                    changes.append(update)
                    rewards.append(int(success))
                total = sum(rewards)
                for reward, score in zip(rewards, changes, strict=True):
                    theta[ix] += (
                        (0.25 / 8)
                        * WEIGHTS[total]
                        * (4 * reward - total)
                        * score
                        * deriv
                    )
            np.testing.assert_allclose(theta, target[i, 0], atol=1.0e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()

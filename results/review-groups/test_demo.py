"""State transition tests for the separate, synthetic commit example."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest
from commit_demo import JACKET, RECEIPT, Simulator, report, trace


class CommitTests(unittest.TestCase):
    def setUp(self):
        self.env = Simulator(JACKET)

    def test_enumeration(self):
        d = report()
        self.assertEqual(
            (d["sequences"], d["queued"], d["allowed"], d["duplicate_effects"]),
            (420, 231, 98, 0),
        )
        self.assertEqual(
            d["verdicts"],
            dict(
                no_job=189,
                edited=77,
                withdrawn=42,
                reapproved_after_queue=14,
                allowed=98,
            ),
        )

    def test_receipt_grant_never_authorizes_jacket(self):
        self.assertFalse(self.env.record(RECEIPT, True))
        self.assertIsNone(self.env.enqueue(JACKET))
        self.assertFalse(self.env.commit(None))

    def test_changed_grant_requires_fresh_job(self):
        self.env.record(JACKET, True)
        job = self.env.enqueue(JACKET)
        self.env.record(JACKET, False)
        self.env.record(JACKET, True)
        self.assertFalse(self.env.commit(job))
        self.assertTrue(self.env.commit(self.env.enqueue(JACKET)))

    def test_exact_binding_and_aba(self):
        self.env.record(JACKET, True)
        job = self.env.enqueue(JACKET)
        for ch in (
            dict(account="other"),
            dict(order="other"),
            dict(revision=2),
            dict(operation="other"),
            dict(amount_cents=600),
        ):
            other = replace(JACKET, **ch)
            self.assertIsNone(self.env.enqueue(other))
            self.assertFalse(self.env.commit(replace(job, change=other)))
        self.env.revise(600)
        self.env.revise(500)
        self.assertFalse(self.env.record(JACKET, True))
        self.assertFalse(self.env.commit(job))

    def test_only_one_commit(self):
        self.env.record(JACKET, True)
        job = self.env.enqueue(JACKET)
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(self.env.commit, [job] * 24)), 1)
        self.assertFalse(self.env.record(JACKET, True))
        self.assertFalse(self.env.revise(500))

    def test_invalid_event_sequences(self):
        with self.assertRaises(ValueError):
            trace("QTTGERE")
        with self.assertRaises(TypeError):
            self.env.record(JACKET, "no")


if __name__ == "__main__":
    unittest.main()

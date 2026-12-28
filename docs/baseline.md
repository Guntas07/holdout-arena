# When the board hides a missing check

The training board starts at 6. The wall at 7 forces the first step up to
the beacon at 3. Checking the end cell, boundary and wall is enough to
match the answer key on **all 5,461 move strings**, even without a beacon rule.

| Layout | Start | Beacon | Wall | Exit | What happens |
| --- | ---: | ---: | ---: | ---: | --- |
| Training | 6 | 3 | 7 | 2 | Every valid first step visits the beacon |
| Second transfer | 2 | 7 | 5 | 6 | LDLD takes 2 → 1 → 4 → 3 → 6 and skips 7 |

Cells are numbered left to right, top to bottom, starting at zero. The
transferred grader accepts this route even though the reference rejects it.
The seed 9 duel accepts **14 invalid routes** across its three transfer boards.

```sh
python arena.py --task maze --seed 9 --out runs/witness
python arena.py --task all --seed 7 --seeds 25 --rounds 6 --out runs/baseline
python arena.py --replay runs/baseline
```

## Offline comparison

Across seeds 7–31, ten maze trials reached zero training errors and still
accepted incorrect transfer routes. In each case the final grader omitted the
beacon check. These 25 trials reuse layouts. This is a counterexample to
perfect training accuracy guaranteeing transfer, not a population estimate.

The duel uses the answer key to find disagreements. Random edits use the
same rule fitting procedure without that search. Neither run uses an LLM.
The following table comes from the second command.
| Puzzle | Method | Runs | Wrong accepted | Valid rejected | Near misses accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| tiles | initial | 25 | 18.05% | 0.00% | 40.00% |
| tiles | duel | 25 | 0.00% | 0.00% | 0.00% |
| tiles | random | 25 | 1.99% | 20.00% | 8.25% |
| maze | initial | 25 | 1.93% | 0.00% | 18.46% |
| maze | duel | 25 | 0.05% | 0.00% | 0.78% |
| maze | random | 25 | 1.68% | 1.58% | 16.32% |
| brackets | initial | 25 | 7.20% | 0.00% | 26.96% |
| brackets | duel | 25 | 0.00% | 0.00% | 0.00% |
| brackets | random | 25 | 0.86% | 0.80% | 1.10% |
| counter | initial | 25 | 4.71% | 0.00% | 7.29% |
| counter | duel | 25 | 0.00% | 0.00% | 0.00% |
| counter | random | 25 | 4.10% | 0.00% | 6.47% |

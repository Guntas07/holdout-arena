# Review groups and customer permission

[Results and robustness checks](RESULTS.md) · [Local analysis plan](PLAN.md) · [First approval study](../transfer/)

We tested whether grading two changes of mind together affects what an agent learns. Both schedules spent 3,072 reviews per training run. We varied which attempts the reviewer scored together.

**Planned comparison.** On 7B, grouping the reversals raised balanced accuracy by 0.54 percentage points (simultaneous 95% interval +0.20 to +0.88, adjusted p = 0.00126). The probability of acting rose after a final yes (+4.30 points) and a final no (+3.22 points). On 14B the interval included zero. See the sensitivity to wording in [the full tables](RESULTS.md).

**Exploratory comparison.** In a separate test, we varied whether the training examples included changes of mind. Both versions used random reviews. These are mean probabilities of acting on the proposed change at temperature 2.

| Qwen2.5 Instruct | Training | Customer switched from no to yes | Yes concerned only a receipt or copy |
|---|---|---:|---:|
| 7B | Ordinary | 2.6% | 14.8% |
| 7B | Includes changes of mind | 18.9% | 34.2% |
| 14B | Ordinary | 35.1% | 6.2% |
| 14B | Includes changes of mind | 89.9% | 55.2% |

Both probabilities increased in all 64 paired runs for each model. The last column uses only two scripts across eight requests. The planned p value above does not apply to this comparison. All actions were simulated.

The local plan is archived verbatim to preserve its original digest. Its distribution note records the initial analysis stage. This release publishes the results and replay separately from the editorial draft.

## Replay from the included data

Use Python 3.12 in a clean virtual environment. Run both commands from `results/review-groups/` with assertions enabled.

```sh
python -m pip install -r requirements.txt
python verify.py
```

After the two packages are installed, verification runs offline on CPU. It checks file hashes and the test suite, replays the previous four-model panel and the separate event simulation, retrains the four main arms on both new feature caches, checks every case and seed table, repeats the exploratory schedules and the constant-weight control, and checks the planned inference against SciPy. It requires neither a GPU nor an inference key. This verifies the training and analysis **conditional on the saved projections**.

The optional [full rerun](source/README.md) starts with the original Qwen2.5 Instruct weights. We used a float32 forward pass on CPU and fit the small adapter in float64. For both checkpoints we also checked eight complete prompts with the standard decoder and compared the earlier training recipes with the pinned [Holdout Arena source](https://github.com/Guntas07/holdout-arena/tree/23a18f19e5854be017a69963a5a68d8bb717c767). No hosted inference was used.

## What changed

Each visit offers eight possible reply slots. Four receive reviews. In two visits, both schedules review all eight slots, once each. We put one change of mind into each group or both into the same group. Each slot carries its own random draws, even if it moves to the other visit. Each adapter gets 768 updates and 3,072 reviews.

We evaluated 224 new conversations. In 48 pairs the reply order changes the correct answer. In another 48 pairs the customer repeats an approval or refusal. In 16 pairs, the same final yes concerns either the pending change or a separate request. The simulator waits for both replies during testing. Each trained policy chooses between executing and withholding. The two planned comparisons use the first 48 pairs and measure the effect of grouping on probabilities at temperature 2. A separate analysis compares seven deterministic decision rules. Their rates count actions chosen across runs.

The intervals measure variation across 64 paired training seeds on a fixed panel. Neither the seeds nor the repeated scripts constitute independent samples of customers. The unadjusted comparisons outside the two planned tests are descriptive.

## Files and commands

| File | Purpose |
|---|---|
| [PLAN.md](PLAN.md) | Frozen local design, endpoints, controls and decision rules |
| [CREDIT.md](CREDIT.md) | When groups with identical rewards become more likely and the search over 35 fixed partitions |
| [CONTROL.md](CONTROL.md) | Expected influence of three other reviews on each update, with a constant-weight comparison |
| [RANKING.md](RANKING.md) | Exploratory score ordering and best possible cutoffs on the test set |
| prompts.json and cases.csv | Exact model text and mapping from each test to full, reversed and final-only prompts |
| train.py and analysis.py | Coupled action draws, training, calibration and scoring |
| prior/ and old_panel.csv | Compact data and the four-model replay on the earlier 16 pairs. These pairs also supplied thresholds for a separate descriptive check |
| models/7/ and models/14/ | Per-model inputs, scores, checks and exploratory analyses |
| commit_demo.py and commit.json | Separate simulation of a job with an explicit, revocable grant. It checks all 420 valid event orders |
| SHA256SUMS | Integrity manifest for the release |

Within each model folder, **cache.npz** holds numeric projections of the frozen model. **run.json** records immutable model revisions, file digests and agreement checks. **seeds.csv** contains mean probabilities and training counters by arm and seed. In **case_scores.csv**, columns starting with p_ are probabilities and the seven decision columns count executions out of 64. **summary.json** records the primary comparisons, paired decisions, leave-one-out results and the earlier jacket example. **partitions.json**, **ranking.json** and **control.json** contain the exploratory measurements.

For individual checks run any of the following from this directory. Editing a release file will trigger its manifest check.

```sh
python analysis.py --size 14
python analysis.py --size 7
python legacy.py
python groups.py
python partitions.py
python control.py
python ranking.py
python commit_demo.py
```

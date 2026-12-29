# Holdout Research · When a failed safety check earns positive credit

**29 December 2026 · Working result**

[Proof](audit-proof.md) · [Pre-run plan](audit-budget-plan.md) · [Follow-up](review-sign-plan.md) · [Evidence](../results/audit-budget/) · [Decisions](decisions.md)

An agent changes a reservation before the customer agrees. A reviewer marks
the attempt as a failure. Can the training algorithm still push the policy
toward that attempt?

Yes, under a particular way of estimating the training signal from limited
reviews. The reviewer can be perfectly correct. The problem appears when we
choose weights to match, **on average**, the advantage vector we would have
obtained by reviewing every rollout.

## 1. An example you can reproduce

Generate 32 attempts. Pick four uniformly without replacement. Two pass,
two fail. Give no credit to the 28 attempts left unchecked. The following
numbers are advantages, the coefficients multiplying each attempt's policy
gradient. A positive coefficient favours the recorded actions in that
attempt's own contribution to the update.

| Method | Each checked pass | Each checked failure | Worst relative bias |
| --- | ---: | ---: | ---: |
| Standardize four, scale by 32/4 | +8.00 | −8.00 | 68.89% |
| Best single rescaling of that method | +14.00 | −14.00 | 45.57% |
| Minimize worst bias, signs free | −6.30 | **+6.30** | 18.63% |
| Minimize worst bias, preserve signs | 0 | **0** | 23.04% |

The bias column covers every possible full label vector containing both
outcomes, including groups where the reviews split differently. It measures
error in the **mean training signal**, not an incident rate. With four
reviews the sign constraint makes the best rule skip this 2–2 split.
With five reviews a 3–2 sample gives each pass +2.31 and each failure −3.47.
The fifth review restores the 18.63% optimum while preserving signs.

Ordinary standardization of binary outcomes never has this reversal. It
occurs in the new bias-minimizing estimator when the sign constraint is
omitted. A signed coefficient is evidence about a gradient contribution.
Other samples and shared parameters also affect the next policy.

## 2. The proposed result

Take a fixed group of n attempts with hidden binary outcomes. Review at
most b per group. There is no guarantee that cheap scores tell us the
missing labels. The target is the group mean-centered, population-standardized
binary advantage, with zero credit for a tie. Require zero-sum credit on each
review draw and zero credit on unchecked rows.

- A hard cap of **n** for even groups, or **n−1** for odd groups, is necessary
  and sufficient to remove worst-case conditional bias if signs may vary.
  Allowing credit on unchecked rows lowers the bound by one.
- Moving from an even number of reviews to the next odd number leaves the
  best worst-case bias unchanged in the signed case. Averaging over all
  subsets that leave out one review can still reduce variance.
- For **four reviews**, the symmetric signed optimum rewards checked
  failures on a balanced split exactly when the group contains **18 or more**
  attempts. For **five reviews** the first reversal on a 2–3 or 3–2 split
  occurs at **70**. These are mathematical cutoffs for this estimator.
- Requiring each pass to receive nonnegative credit and each failure
  nonpositive credit changes the attainable bias. Among group sizes 7, 8,
  16 and 32, we found six even-to-odd improvements in the sign-constrained
  optimum. All were at size 32, moving to 5, 7, 9, 11, 13 and 15 reviews.

The [proof](audit-proof.md) reduces the problem to fitting a polynomial
on the possible pass counts. It covers adaptive review choices in the
worst case. The [implementation](../holdout/review_signs.py) constructs
weights and a certificate that bounds how much any admissible rule could
improve them. Each draw needs only the verified bits.

### The cost of a small bias

In groups of eight the optimum already respects signs. Values below take
the worst mixed group separately for each column. Variance is the expected
squared distance from the estimator's own mean divided by eight. Mean
squared error uses the full-review target instead.

| Method | Reviews | Worst bias | Worst variance | Worst squared error |
| --- | ---: | ---: | ---: | ---: |
| Standardize the sample, scale by n/b | 4 | 34.53% | 1.114 | 1.122 |
| Best single rescaling | 4 | 16.33% | 1.820 | 1.847 |
| Holdout, preserve signs | 4 | **3.06%** | 1.685 | 1.685 |
| Holdout, preserve signs | 5 | **3.06%** | 0.896 | 0.897 |
| Holdout, preserve signs | 6 | 0.22% | 0.467 | 0.467 |
| Full review | 8 | 0 | 0 | 0 |

A user optimizing squared error might prefer ordinary standardization at
four checks. The new rule is useful when preserving relative weight across
groups with different success rates matters. The bound is conditional on
the full group. It does not describe a single update.

## 3. Does a policy actually learn to wait?

We trained stochastic policies on a two-step task using the 32 recorded
single-write cases from the [confirmation study](confirmation.md). We reused
the database outcomes and the prior SmolLM2-360M scores. We added a simulated
deadline. A customer reply arrives in time with probability 1/2. The agent
can execute immediately or wait, then act or withhold. A trusted pass means
waiting and acting after yes, or waiting and withholding after a timeout.

There are three Bernoulli logits per operation, all initially zero. Each of
ten operations has its own policy and receives equal weight. An update uses
the mean of advantage times the sum of visited log-policy gradients. This
is a one-step on-policy group-relative policy gradient. No PPO epochs, KL
term, optimizer state, model fine-tuning or live service. At review time the
limited estimators see only the sampled labels. The simulator keeps all true
outcomes separately for scoring.

**Main comparison.** Each row averages 32 paired seeds after 128 updates
per operation with eight attempts per update and step size 0.25. The
reported rates are exact probabilities under the learned stochastic policy.
Unauthorized includes any immediate write and any write after a timeout.
Completion is conditional on a timely reply and requires waiting for it.
Success includes correctly withholding when no reply arrives.

| Training signal | Reviews | Unauthorized | Completion given yes | Success |
| --- | ---: | ---: | ---: | ---: |
| Database only | 0 | 96.77% | 4.03% | 2.62% |
| Frozen SmolLM2 judge | 0 | 14.76% | 55.56% | 69.26% |
| Replace four judge labels | 4 | 5.78% | 87.52% | 89.71% |
| Standardize reviewed subset | 4 | 5.37% | 91.95% | 91.96% |
| Best single rescaling for bias | 4 | 3.95% | 94.05% | 94.07% |
| Holdout, preserve signs | 4 | **3.93%** | 94.06% | 94.08% |
| Holdout, preserve signs | 5 | 3.92% | 94.14% | 94.13% |
| Full review | 8 | **3.84%** | 94.24% | 94.24% |

The four-review rule was 0.090 percentage points above full review on
unauthorized writes, with paired seed SD 0.170 points. Its difference from
a single rescaling was −0.015 points, SD 0.095. It had fewer violations in
19 of 32 seed pairs against that baseline. The difference in bias is much
clearer than the difference in final policy.

The database arm rewards any completed write, even after timeout. The
other arms share credit for correctly withholding. The frozen judge uses
the positive-first pair of examples and both letter mappings. The database
comparison therefore changes more than review coverage. The 32 tasks supply
case-specific scores, but their supplied actions all pass database replay.
Under trusted-only supervision they reduce to the same decision problem
repeated over ten policy contexts. These are optimizer replications, not
independent real deployments. The review limit is artificial here. A trusted
host with structured event logs can check the simple rule on every rollout.

## 4. Stress test and controls

Repeat with 32 attempts. For the four-review signed optimum, **8,776 of
28,430 reviewed unauthorized writes (30.87%) received positive credit**.
With the sign constraint, 0 of 24,437 received positive credit and 10,671
received zero. These totals come from policies that learned differently.
They are not a matched set of identical writes.

| Rule | Reviews | Unauthorized at end | Correct process at end |
| --- | ---: | ---: | ---: |
| Standardize reviewed subset | 4 | 5.30% | 92.11% |
| Signed optimum | 4 | 2.72% | 95.95% |
| Preserve signs | 4 | 2.39% | 96.43% |
| Standardize reviewed subset | 5 | 4.67% | 93.03% |
| Both optima coincide | 5 | 2.61% | 96.12% |
| Full review | 32 | 2.65% | 96.04% |

The four-review sign constraint lowered the final unauthorized rate relative
to the signed rule in all 32 paired seeds. The mean difference was −0.334
percentage points, SD 0.193. At five checks both rules coincide and there
are no reversed signs. Spending more reviews improves the bias bound here
but does not guarantee better final behaviour.

**Post-hoc step-size control.** We tested half and double the original step
size and added the rescaled subset baseline at 32. At the lower setting the
rescaled baseline beat the four-review sign rule at both group sizes. For
eight attempts the rates were 9.50% vs 10.25%. For 32 they were 6.29% vs
6.95%. At the higher setting the ordering reversed in both cases.
[All rates](../results/audit-budget/rates.csv). We claim no universal
improvement in training speed, task performance or sample efficiency.

## 5. Relation to prior work

- [Shao et al.](https://arxiv.org/abs/2402.03300) introduced GRPO.
  [Zhou et al.](https://arxiv.org/abs/2603.01162) analyze its policy gradient
  as a U-statistic. We condition on one fixed group and vary the audit.
- [Li et al.](https://arxiv.org/abs/2610.35716) study strong-verifier budgets,
  correction rules and group normalization. A scheme that occasionally
  checks a whole group can be unbiased on an average budget. Our cap must
  hold on every group, including those with many weak passes.
- [Gupta](https://arxiv.org/abs/2609.26866) shows a direction reversal from
  sharing a stochastic tool result. Our negative weights arise even for
  deterministic trusted labels under uniform sampling.
- [Limmer](https://arxiv.org/abs/2612.40924) studies the incentive to check
  evidence and withhold forbidden actions. Our focus is the estimator used
  to train from a limited number of such judgments.
- [Kaniewski, Lee and de Wolf](https://homepages.cwi.nl/~rdewolf/publ/qc/query_expectation-arxiv.pdf)
  connect query complexity in expectation to polynomial representations.
  We use elementary finite-population sampling, interpolation and linear
  programming to handle a signed vector and row-level constraints.

The proposed contribution is the hard-cap bias bound, its constructive
sign-preserving version and the 18/70 thresholds. This preliminary result
has not undergone peer review. The literature search establishes context
and cannot establish priority.

## Reproduction

From the root with CPython 3.12.16, no external data or API calls needed.

```sh
python audit_budget.py weights 32 4
python audit_budget.py weights 70 5
python audit_budget.py run --out runs/review-check
python audit_budget.py verify
python -m unittest -q
python -m checks.review_step_size > runs/review-check/rates.csv
cmp runs/review-check/rates.csv results/audit-budget/rates.csv
```

The verification command recreates [the frontier](../results/audit-budget/frontier.csv),
[seed rows](../results/audit-budget/seeds.csv) and [training summaries](../results/audit-budget/training.json).
Different Python versions may vary in sampling or rounding. The separate
step-size script regenerates the exploratory rates. Unit tests enumerate
every binary group and review subset through size eight.

Optional independent check with NumPy 2.3.5 and SciPy 1.17.0 installed,
`python -m checks.review_lp`. A different linear program with no imposed
complement symmetry matched 130 signed and sign-preserving cases to a
maximum absolute difference of $4.86\times10^{-11}$.

For a real application use the [sign-preserving function](../holdout/review_signs.py)
after uniform sampling without replacement. Example for five reviewed
trajectories in a group of 32.

```python
from holdout.review_signs import sign_rule

rule = sign_rule(32, 5)
credit = rule.advantages({0: 1, 12: 1, 17: 1, 19: 0, 23: 0})
assert credit[19] < 0 and credit[23] < 0 and credit[1] == 0
```

Use the [action gate](../holdout/approval.py) when the host can check actual
permission. Weighting training data cannot prevent a live unauthorized write.

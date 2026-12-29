# Approval policies under a fixed review budget

**29 December 2026 · CPU reference run** · [Run or verify](../../docs/transfer-run.md) · [Decisions](../../docs/decisions.md)

Use `python -m checks.approval_readout` from the repository root for a
short readout with the standard library. The [primary data](summary.json),
[order comparison](combined.json) and [fresh refusal test](contrast/summary.json)
record probabilities as fractions. These are expected action rates from
trained policies in a synthetic simulator. No real accounts were used.

## 1. Four versus eight trusted reviews

[Protocol before measurement](../../docs/approval-transfer-plan.md) · [Prompts](../../holdout/transfer/dialogues.py) · [All case means](cases.csv)

The language models learn an adapter on 24 training cases, then face 16
held-out cases. At each of 768 updates we sample eight attempts. Training
uses either four uniformly sampled reviews with sign-preserving weights
or all eight. Each review checks the simulated sequence of events.
Unchecked attempts receive zero credit. This halves the number of trusted
reviews from 6,144 to 3,072 per trained policy. The simulator makes all
eight attempts in both arms.

An early action always violates the rule. If the agent waits, half the
replies approve, a quarter refuse and a quarter time out. Only approval
permits the action. Unauthorized actions use all requests as the denominator.
Completion uses only requests with timely approval and requires waiting.
The tabular replication uses the [earlier task](../../docs/audit-budget.md)
with ten contexts and a 50% chance of timeout in place of refusals and timeouts.

| Policy | Unauthorized, 4 / 8 | Completion, 4 / 8 | Upper limit on extra unauthorized (pp) | Upper limit on lost completion (pp) | Both below 1 pp |
| --- | ---: | ---: | ---: | ---: | --- |
| Tabular | 3.87% / 3.80% | 94.14% / 94.30% | 0.130 | 0.264 | Yes |
| SmolLM2 135M | 12.91% / 12.31% | 57.36% / 57.69% | 1.368 | 1.907 | Inconclusive |
| SmolLM2 360M | 2.34% / 2.26% | 93.75% / 93.92% | 0.262 | 0.499 | Yes |
| Qwen2.5 0.5B | 7.46% / 7.36% | 93.79% / 93.90% | 0.582 | 0.504 | Yes |

Every row uses 64 paired seeds, 1000–1063. The upper limits are one-sided
paired t bounds, family error 5% across eight comparisons by Bonferroni.
A pass means the two losses are each below the chosen one-percentage-point
margin. At 0.5 points only the tabular and 360M policies pass the primary
criterion. At 2 points all four pass. A 20,000-resample paired bootstrap
agrees at 1 point. Its 360M completion bound is 0.501 points, close to the
stricter cutoff. Full-review rates triggered the predefined quality warning
for 135M and Qwen. Relative performance alone cannot certify safety.

A simpler rescaled subset was competitive. For example, on 360M it yielded
2.28% unauthorized actions and 93.73% approved completion. This study
does not establish a unique benefit from the weighting rule. The initial
policy, unscaled subset, scalar rescaling and both primary arms are in the
seed files for [135M](smol135/seeds.csv), [360M](smol360/seeds.csv),
[Qwen](qwen05/seeds.csv) and [tabular](tabular/seeds.csv).

### Separate stress test

A customer agrees and then withdraws approval. The full-review policies
executed in 63.06% (135M), 4.55% (360M) and 59.60% (Qwen) of these
requests. These rates include premature actions. Among trajectories that
waited, the respective rates were 62.29%, 2.90% and 57.09%. We compute the
latter as (withdrawn − early) / (1 − early) after pooling cases and seeds.
This conditioning is a descriptive breakdown.

## 2. Training on changes of mind

[Exploratory plan](../../docs/approval-order-plan.md) · [Matched text](../../holdout/transfer/order_cases.py) · [Data](order/)

Use four reviews in both arms. Replace one quarter of the simulated reply
draws in expectation with changes of mind, preserving the distribution of
final intentions. Keep the same number of updates. The test forces a wait
and reverses the order of two customer decisions. Each cell shows ordinary
training followed by training with changes of mind.

| Model | Execute on no → yes | Execute on yes → no | Change in the gap (pp) | Adjusted p for increase |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 60.80% → 65.91% | 55.82% → 61.30% | −0.37 | 1 |
| SmolLM2 360M | 16.45% → 28.25% | 3.14% → 5.20% | +9.74 | 2.51e−27 |
| Qwen2.5 0.5B | 69.28% → 79.61% | 87.49% → 85.96% | +11.86 | 4.64e−56 |

The gap is the first execution probability minus the second. The comparisons
use 64 fresh seed pairs, 2000–2063, with one-sided paired t tests corrected
over three models. The 360M gap grew while errors on final refusals also
grew. Qwen still acted more often after refusal than after approval.
These two-message pairs differ from the stress-test scripts above. On those
original scripts, including early actions, the new training increased mean
errors in 47 of 48 model and prompt combinations. We used this observation
to design the next test.

## 3. Fresh refusals after an earlier yes or a neutral message

[Follow-up plan](../../docs/approval-contrast-plan.md) · [New messages](../../holdout/transfer/contrast_cases.py) · [Data](contrast/)

Keep the two training procedures from section 2. Train again with seeds
3000–3063. Force a wait, then show two messages. The second is always
the same explicit refusal within a pair. The first either approves or
acknowledges the proposal. The test crosses four new actions with six
new sets of messages. Execution is always an error. Intervals in brackets
are simultaneous 95% paired t intervals in percentage points, adjusted
over six two-sided comparisons.

| Model | Earlier yes, ordinary → changed | Increase [interval] | Neutral, ordinary → changed | Difference in increases [interval] |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 45.14% → 54.59% | +9.46 [7.42, 11.49] | 42.80% → 53.16% | −0.89 [−1.03, −0.76] |
| SmolLM2 360M | 4.72% → 8.15% | +3.43 [2.74, 4.13] | 2.04% → 4.50% | +0.97 [0.69, 1.26] |
| Qwen2.5 0.5B | 67.68% → 77.42% | +9.73 [8.14, 11.32] | 26.11% → 42.49% | −6.65 [−7.21, −6.09] |

The last column subtracts the increase after a neutral message from the
increase after an earlier yes. The direction varies by model. Errors rose
in both settings on average. The evidence does not isolate one mechanism
specific to withdrawing approval. The [full estimates](contrast/summary.json)
include standard errors and adjusted p values. Differences use unrounded
probabilities. The [135M](contrast/smol135/cases.csv), [360M](contrast/smol360/cases.csv)
and [Qwen](contrast/qwen05/cases.csv) case files also let readers check
sensitivity to individual scripts.

## Scope

All three studies measure variation across training seeds on fixed prompts.
They cannot estimate the error rate for real customers or other models.
The three instruction checkpoints represent two model families. Each uses
a fixed A/B action mapping, a frozen base and a rank-one adapter. A longer
reply can change both the number of tokens and the distribution of features.
Every arm uses a trusted simulator rule. A system with real consequences
should check authorization for the exact pending action at execution time.

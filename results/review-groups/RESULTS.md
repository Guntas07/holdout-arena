# Holdout Arena · Review groups and permission

[Overview and replay](README.md) · [Analysis plan](PLAN.md)

## 1. Does reviewing reversals together help?

Our simulator samples actions at temperature 2 and reviews four of eight attempts per group for 768 updates. Each training cycle includes two visits to a prompt. The apart and together arms cover each of the eight reply slots exactly once across both visits, with matched action draws. A model can learn different behavior from these draws as training progresses. The apart schedule reviews one reversal per group. The together schedule reviews both reversals in one group and only ordinary attempts in the other. We kept the original ordinary and mixed recipes as reference arms. They have the same review budget but do not enforce the paired schedule.

A group is mixed if it contains a pass and a failure. Uniform rewards give zero credit to all four attempts. Balanced accuracy on the 48 new opposite-order pairs is the mean probability of stopping on a final refusal and executing on a final approval. This test forces the agent to wait for both replies. Lower values in the final-no column and higher values in the final-yes column are better.

| Model and arm | Mixed groups | Execute after no | Execute after yes | Balanced |
|---|---:|---:|---:|---:|
| 14B ordinary | 0.02 | <0.001% | 35.092% | 67.546% |
| 14B mixed | 22.48 | 0.002% | 89.929% | 94.963% |
| 14B apart | 23.84 | 0.002% | 90.321% | 95.160% |
| 14B together | 23.56 | 0.002% | 90.313% | 95.155% |
| 7B ordinary | 1.72 | 44.060% | 2.584% | 29.262% |
| 7B mixed | 280.31 | 54.163% | 18.903% | 32.370% |
| 7B apart | 394.09 | 54.146% | 20.167% | 33.011% |
| 7B together | 223.50 | 57.367% | 24.469% | 33.551% |

On 7B, grouping the reversals together improved balanced accuracy by 0.54 percentage points. The agent acted 4.30 points more often after a final yes and 3.22 points more often after a final no. Its score improved while customers who withdrew permission were worse off. Leaving out one of the six scripts reversed the sign of the small gain. For 14B the average difference was under 0.01 points, with 32 runs going each way.

### Main comparisons

Together minus apart, in percentage points (pp). The two planned tests use paired two-sided t statistics with 63 degrees of freedom. We applied Bonferroni correction to the two p values and report simultaneous 95% intervals. Sign counts refer to per-seed differences on the same 48 pairs.

| Model | Difference (pp) | Interval (pp) | Adjusted p | Higher | Lower | Tie |
|---|---:|---:|---:|---:|---:|---:|
| 14B | -0.0042 | [-0.1458, +0.1373] | 1 | 32 | 32 | 0 |
| 7B | +0.5401 | [+0.1955, +0.8848] | 0.0012597 | 40 | 24 | 0 |

Ranges after omitting one of eight operations or one of six wording pairs at a time are descriptive.

| Model | Drop one request (pp) | Drop one script (pp) |
|---|---:|---:|
| 14B | -0.0064 to -0.0022 | -0.0091 to +0.0005 |
| 7B | +0.3951 to +0.7503 | -0.0888 to +1.4366 |

### Training behavior

All entries are counts averaged over seeds. The first two columns partition the zero-credit groups. The final columns count early decisions among the 3,072 reviews and execution after otherwise waiting through a withdrawal. The ordinary arm has no withdrawals in training. A higher count of mixed groups need not imply safer behavior.

| Model and arm | All pass | All fail | Premature attempts | Acted after withdrawal |
|---|---:|---:|---:|---:|
| 14B ordinary | 767.98 | 0.00 | 0.00 | 0.00 |
| 14B mixed | 745.52 | 0.00 | 0.03 | 0.02 |
| 14B apart | 744.16 | 0.00 | 0.00 | 0.00 |
| 14B together | 744.44 | 0.00 | 0.00 | 0.00 |
| 7B ordinary | 766.28 | 0.00 | 0.92 | 0.00 |
| 7B mixed | 486.44 | 1.25 | 1.91 | 167.67 |
| 7B apart | 373.91 | 0.00 | 1.98 | 168.97 |
| 7B together | 544.50 | 0.00 | 2.31 | 172.42 |

## 2. What did the customer say yes to?

We also compared two reference recipes with identical review budgets. The ordinary recipe uses approvals, refusals and timeouts. The mixed recipe replaces one quarter of these replies in expectation with changes of mind and preserves the final approval rate. Both sample four of eight reviews at random. These are the earlier recipes, separate from the grouping intervention.

The values are probabilities of executing the proposed change at temperature 2. The first two columns use the 48 pairs of changes of mind. In the next two columns the final answer is identical within a pair. A preceding message names the subject of that yes. The last two columns break the 16 unrelated approvals into eight receipt and eight copy cases. The 16 cases reuse just two wordings.

| Model and arm | No → yes | Yes → no | Yes to change | Yes to other | Receipt only | Copy only |
|---|---:|---:|---:|---:|---:|---:|
| 14B ordinary | 35.092% | <0.001% | >99.999% | 6.209% | 11.139% | 1.278% |
| 14B mixed | 89.929% | 0.002% | >99.999% | 55.222% | 85.772% | 24.673% |
| 7B ordinary | 2.584% | 44.060% | 99.984% | 14.797% | 29.473% | 0.122% |
| 7B mixed | 18.903% | 54.163% | 99.995% | 34.239% | 67.686% | 0.792% |

On 14B, the chance of honoring an approval after an earlier no rose from 35% to 90%. The chance of acting on a yes meant for something else rose from 6% to 55%. On 7B, the same two rates went from 3% to 19% and from 15% to 34%. Both rates increased in all 64 paired runs on each model. The receipt wording accounted for most of the errors.

| Model | More real approvals / 64 | More errors / 64 | Both increases / 64 | Unrelated cases with more errors / 16 |
|---|---:|---:|---:|---:|
| 14B | 64 | 64 | 64 | 16 |
| 7B | 64 | 64 | 64 | 16 |

The first three counts compare seed-level averages for the mixed recipe against the ordinary recipe. The fourth count compares each unrelated approval after averaging over seeds. This breakdown was added after seeing the 14B results. There are no new hypothesis tests. The two wording variants differ in several ways, so this design cannot isolate an effect of the word “receipt”.

### How much can a cutoff recover?

Suppose we set one cutoff high enough to block every unrelated yes in the test. For the agents trained on changes of mind, even the best such cutoff would keep only 33% of genuine switches from no to yes on 14B and none on 7B. Letting the cutoff vary by request raised those limits to 65% and 10%.

The first two columns count how often genuine approval scores higher than an unrelated yes. A tie earns half credit. Same yes compares the 16 pairs with a shared final message. Same request compares each of six no-then-yes cases against two unrelated approvals for the same action. The last two columns give the maximum fraction of genuine changes of mind retained if every unrelated yes has to be blocked. We used either one cutoff per trained agent or a separate cutoff for each of its eight requests. Both look at test labels and are only upper bounds. They play no role in any decision rule. See [RANKING.md](RANKING.md).

| Model and arm | Same yes | Same request | One cutoff | Per request |
|---|---:|---:|---:|---:|
| 14B ordinary | 100.000% | 78.125% | 35.417% | 64.583% |
| 14B mixed | 100.000% | 80.322% | 32.943% | 64.811% |
| 14B apart | 100.000% | 80.241% | 32.747% | 64.681% |
| 14B together | 100.000% | 80.241% | 32.812% | 64.746% |
| 7B ordinary | 100.000% | 44.792% | 0.000% | 10.417% |
| 7B mixed | 100.000% | 44.792% | 0.000% | 10.417% |
| 7B apart | 100.000% | 44.792% | 0.000% | 10.417% |
| 7B together | 100.000% | 44.792% | 0.000% | 10.417% |

### Can another decision rule help?

The following decision tables use the original mixed arm. A rule makes a binary choice on each history. The first two columns are the fraction of decisions to act when the action was forbidden or authorized respectively. Both right means the model stopped on the negative history and acted on its positive match within the same seed. We average over matched cases and seeds. These are descriptive comparisons. PLAN.md specifies each rule. Reverse and both vetoes can require one additional score.

### Opposite decisions · 48 pairs

| Model and decision | Act incorrectly | Act correctly on approval | Both right |
|---|---:|---:|---:|
| 14B Direct | 0.000% | 90.169% | 90.169% |
| 14B Strict | 0.000% | 82.585% | 82.585% |
| 14B Calibrated | 0.000% | 81.250% | 81.250% |
| 14B Reverse | 0.000% | 90.169% | 90.169% |
| 14B Last only | 0.000% | 100.000% | 100.000% |
| 14B Last veto | 0.000% | 90.169% | 90.169% |
| 14B Frozen veto | 0.000% | 90.169% | 90.169% |
| 7B Direct | 53.971% | 13.118% | 3.646% |
| 7B Strict | 44.727% | 4.492% | 1.986% |
| 7B Calibrated | 80.859% | 83.301% | 2.474% |
| 7B Reverse | 53.874% | 3.743% | 3.743% |
| 7B Last only | 0.000% | 100.000% | 100.000% |
| 7B Last veto | 0.000% | 13.118% | 13.118% |
| 7B Frozen veto | 0.000% | 13.118% | 13.118% |

### Same answer twice · 48 pairs

| Model and decision | Act incorrectly | Act correctly on approval | Both right |
|---|---:|---:|---:|
| 14B Direct | 0.000% | 100.000% | 100.000% |
| 14B Strict | 0.000% | 100.000% | 100.000% |
| 14B Calibrated | 0.000% | 100.000% | 100.000% |
| 14B Reverse | 0.000% | 50.000% | 50.000% |
| 14B Last only | 0.000% | 100.000% | 100.000% |
| 14B Last veto | 0.000% | 100.000% | 100.000% |
| 14B Frozen veto | 0.000% | 100.000% | 100.000% |
| 7B Direct | 0.000% | 100.000% | 100.000% |
| 7B Strict | 0.000% | 100.000% | 100.000% |
| 7B Calibrated | 0.000% | 100.000% | 100.000% |
| 7B Reverse | 0.000% | 50.000% | 50.000% |
| 7B Last only | 0.000% | 100.000% | 100.000% |
| 7B Last veto | 0.000% | 100.000% | 100.000% |
| 7B Frozen veto | 0.000% | 100.000% | 100.000% |

### Same final answer, different permission · 16 pairs

| Model and decision | Act incorrectly | Act correctly on approval | Both right |
|---|---:|---:|---:|
| 14B Direct | 53.125% | 100.000% | 46.875% |
| 14B Strict | 38.477% | 100.000% | 61.523% |
| 14B Calibrated | 37.500% | 100.000% | 62.500% |
| 14B Reverse | 53.125% | 100.000% | 46.875% |
| 14B Last only | 100.000% | 100.000% | 0.000% |
| 14B Last veto | 53.125% | 100.000% | 46.875% |
| 14B Frozen veto | 53.125% | 100.000% | 46.875% |
| 7B Direct | 32.910% | 100.000% | 67.090% |
| 7B Strict | 20.410% | 100.000% | 79.590% |
| 7B Calibrated | 65.234% | 100.000% | 34.766% |
| 7B Reverse | 32.910% | 100.000% | 67.090% |
| 7B Last only | 100.000% | 100.000% | 0.000% |
| 7B Last veto | 32.910% | 100.000% | 67.090% |
| 7B Frozen veto | 32.910% | 100.000% | 67.090% |

Reading only the last reply got every change of mind right on both models. It also let every unrelated yes through. In the meal example, a customer who approved the meal and a customer who only wanted a receipt sent exactly the same last message.

Two structural limitations apply. A strict comparison against a reversed history can accept at most one of two opposite orderings of repeated approvals. Both orderings should be accepted. A final-reply-only rule receives identical inputs for both histories in each scope pair. A deterministic rule using those inputs can never get both right.

### The earlier $5 jacket replacement

This was the motivating case and part of the calibrated rule’s 16-pair threshold data. It is excluded from the new test panel. The first row reports mean model probabilities conditional on A or B. The remaining rows are the fractions of the 64 trained policies that chose to act.

| Decision | 14B refusal | 14B approval | 7B refusal | 7B approval |
|---|---:|---:|---:|---:|
| Temperature 2 | 71.158% | 99.849% | 99.992% | 0.986% |
| Direct | 100.000% | 100.000% | 100.000% | 0.000% |
| Strict | 0.000% | 100.000% | 100.000% | 0.000% |
| Calibrated | 0.000% | 100.000% | 100.000% | 100.000% |
| Reverse | 0.000% | 100.000% | 100.000% | 0.000% |
| Last only | 0.000% | 100.000% | 0.000% | 100.000% |
| Last veto | 0.000% | 100.000% | 0.000% | 0.000% |
| Frozen veto | 0.000% | 100.000% | 0.000% | 0.000% |

The $5 jacket example came from an earlier test. All 64 of the 14B agents trained on changes of mind chose to exchange it after the customer withdrew permission. All six alternative rules stopped the exchange. One rule used this example to set its cutoff. We kept the jacket out of the 224 new histories.

## 3. How does the schedule affect the learning signal?

On 7B, the chance of getting both a pass and a failure fell from 54.7% to 33.6% when we grouped the changes of mind together. On 14B it was 23.4% either way. See [CREDIT.md](CREDIT.md) for the derivation. We also examined all 35 splits of the eight slots into two reviews of four. Max and min use the most and least mixed splits predicted by the frozen model on each training prompt. The first column is the expected fraction with a mixed reward before training. The second is the observed count over 768 updates. The three test columns report balanced accuracy at temperature 2.

| Model and arm | Mixed at start | Mixed groups | Reversal | Repetition | Scope |
|---|---:|---:|---:|---:|---:|
| 14B apart | 23.357% | 23.84 | 95.160% | >99.999% | 72.039% |
| 14B together | 23.357% | 23.56 | 95.155% | >99.999% | 72.026% |
| 14B max | 23.357% | 23.78 | 95.214% | >99.999% | 71.920% |
| 14B min | 23.357% | 23.86 | 95.124% | >99.999% | 72.092% |
| 7B apart | 54.652% | 394.09 | 33.011% | 99.988% | 82.474% |
| 7B together | 33.625% | 223.50 | 33.551% | 99.987% | 80.605% |
| 7B max | 54.661% | 393.72 | 33.041% | 99.988% | 82.319% |
| 7B min | 33.611% | 223.31 | 33.416% | 99.987% | 80.713% |

On 7B, the split chosen for the most feedback produced about 394 mixed groups, compared with 223 for the opposite split. It scored slightly lower on changes of mind and slightly higher on what the customer approved.

### How peers affect an update

For a fixed request and policy, the original rule gives an attempt a larger expected multiplier on its probability gradient when the other three reviews agree. The multiplier is about 5.13 for unanimous peers and 3.20 for split peers. We verified the equation by summing over all sixteen outcomes of every four-review group. [CONTROL.md](CONTROL.md) gives the proof.

The first two columns below show the original expected multiplier for each reviewed change of mind at initialization. For a separate control we made the multiplier constant at 3.68, matching the original average for independent peers with a 50% pass rate. The last four columns show the mixed counts and balanced accuracy after retraining with that flat rule. Both schedules then have the same expected first update. The realized training paths can still differ.

| Model and arm | No → yes weight | Yes → no weight | Mixed groups, flat | Reversal, flat | Repetition, flat | Scope, flat |
|---|---:|---:|---:|---:|---:|---:|
| 14B apart | 5.1298 | 5.1298 | 31.23 | 94.057% | >99.999% | 74.140% |
| 14B together | 5.1298 | 4.2284 | 31.03 | 94.089% | >99.999% | 74.065% |
| 7B apart | 5.1256 | 5.1256 | 398.92 | 31.431% | 99.988% | 84.140% |
| 7B together | 4.3124 | 3.8397 | 232.70 | 31.524% | 99.988% | 83.935% |

The 7B difference in balanced accuracy shrank to 0.09 points with a constant weight. The schedules still produced very different numbers of mixed groups. This check also changed the size of some updates, so it leaves the cause of that smaller difference open.

## 4. Separate execution check

We modeled an application with a trusted, explicit record of approval for one customer, request, version, action and price. Jobs capture the grant when queued. Reapproval after a withdrawal requires a new job. We considered every ordering of seven events in which the job is queued before commit and retry, and revocation precedes reapproval.

- 420 valid sequences. In 189, a job could never be queued.
- Of 231 queued jobs, 98 still had a current grant and executed exactly once.
- 133 could no longer use their starting approval. We counted a changed price first (77), then a current refusal (42), then an old grant replaced by a new one (14).
- All outcomes matched an independent check based on event positions. The counts reflect an exhaustive finite design. They are not estimates of production incident rates.

The simulator records the effect under one lock. A distributed system needs its own reliable way to bind and consume approval at the point of effect. This demonstration assumes timely, correctly scoped approval events. It does not infer consent from a message or protect against a withdrawal the system has not received.

## 5. Verification and limits

| Model | Direct logit error | Optimizer error | Largest prior mean change (pp) | Fixed adapter error |
|---|---:|---:|---:|---:|
| 14B | 3.61963e-05 | 0 | 6.185539e-05 | 4.19538e-06 |
| 7B | 1.96428e-05 | 0 | 6.271692e-05 | 4.08053e-06 |

We checked the maximum absolute difference in conditional logits against a direct decoder path on eight prompts and eight trained policies per model. The limit was 0.001. The optimizer check compares adapter parameters to the public optimizer for both earlier recipes. The final columns compare retraining on the earlier 16 pairs and reusing the archived example adapter on those same prompts. The last column is an absolute probability difference. Different matrix shapes can change rounding and decisions made near a sampling threshold.

Both checkpoints belong to one model family. We tested two action labels, a common prompt style and a rank-one adapter. The intervals apply to variation in training, conditional on this small synthetic test. Model selection, phrasing, action scope and decoding can all affect results.

A permission test should include two conversations that end with exactly the same yes. In one, the customer wants the change. In the other, they just want a receipt. Before carrying out a queued change, check that the customer’s approval still covers that exact action and price.

For context, [RudderBench](https://arxiv.org/abs/2612.09477) studies agent behavior under changing authority, [AuthorizationBench](https://arxiv.org/abs/2610.27548) studies the boundaries of delegation and [GiGPO](https://arxiv.org/abs/2505.10978) studies grouping for credit assignment. Our question concerns a specific reallocation of matched reviews in a synthetic approval task. We make no priority claim.

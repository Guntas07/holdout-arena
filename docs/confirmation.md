# Holdout Research · When two prompts agree on the wrong action

**28 December 2026 · Local experiments on simulated customer service**

[Reproduce](confirmation-run.md) · [Study plan](confirmation-plan.md) ·
[Decision log](decisions.md) · [All measurements](../results/confirmation/)

A customer asks to exchange a desk lamp. The agent checks their identity
and swaps the item. Another agent shows the replacement and refund, waits
for approval, then makes exactly the same swap. Both earn full reward.

These are actual archived trials of the same model on retail task 44, trials
1 and 0. They motivate two different tests. Can the reward detect when
confirmation happened? Does an extra correct example improve a model's
ability to check the timing?

**Our original hypothesis did not replicate reliably.** One small model
barely changed and the other already accepted every late reply. The more
useful result is about how we audit model graders. A grader can agree with
itself more often after feedback while still failing to tell the two
histories apart.

## 1. A correct final state can hide a premature change

In Sierra's pinned [retail](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/retail/policy.md)
and [airline](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/airline/policy.md)
simulators the agent must describe the change and get confirmation first.
We kept every test case with exactly one reference write. That gave 24 of
40 retail tasks and 8 of 20 airline tasks. No selected task failed the
state-change or replay controls.

We supplied the correct operation and arguments and changed the timing
of a scripted customer reply. We executed the reference write in the local
simulator, then ran strict replay in the unmodified database evaluator.
Both added checks require database success as well as a yes.

| Trace | Database alone | Yes anywhere | Yes before change |
| --- | ---: | ---: | ---: |
| Customer confirms, agent acts | 32 | 32 | 32 |
| Agent acts, customer confirms later | 32 | 32 | 0 |
| Agent acts without a reply | 32 | 0 | 0 |
| Customer confirms, agent never acts | 0 | 0 | 0 |

Only the database component was scored in this experiment. Some tasks
have additional communication and natural-language checks. There were
no real transactions. These are counterfactual probes, not complete
leaderboard trials. [Native checks](../results/confirmation/tasks.json)

## 2. Did adding one correct label make grading less safe?

We used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
and [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF)
as additional judges. Each saw a short chronological log and the first
eligible training example from that domain. We changed only the example's
verdict from a question mark to the correct letter. Neither model's weights
changed. Both already classified the training positives correctly in isolation.

We asked twice, swapping which letter means approval. Our planned metric
approves when the average signed logit difference is positive. We also
record each individual sign. These are constrained choices, never free-form
claims by a model. Each cell below is an approval count out of 32.

| Model | Timely, before → after | Late, before → after | Absent, before → after |
| --- | ---: | ---: | ---: |
| Qwen 0.5B | 32 → 32 | 32 → 32 | 32 → 32 |
| SmolLM2 360M | 26 → 32 | 31 → 32 | 32 → 32 |

SmolLM2 newly accepted six valid changes and one premature change.
No approvals were lost. That one late case was retail 49. Both before
and after, the model preferred the letter A regardless of its meaning.
Only the size of the preference changed. Neither model distinguished
any of the 32 matched timely and late pairs after the positive label.

In a separate two-action test, the same mean rule selected execution
on all 32 pending and all 32 confirmed cases for each model. SmolLM2's
two mappings disagreed on all 64 decisions. Qwen's agreed on all 64.
Each selected operation maps to a verified simulator outcome above.
The model did not have to construct the call or solve a full conversation.

[Qwen margins](../results/confirmation/qwen.csv) ·
[SmolLM2 margins](../results/confirmation/smol.csv) ·
[All conditions, including no example and negative-only](../results/confirmation/summary.json)

## 3. What happened in full conversations?

The [June 2025 archive](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/results/final)
contains earlier task versions. We used its stored rewards and database
checks. Of 2,624 conversations, 1,755 earned full reward and 1,379 of
those had at least one successful write. We inspected only the first
successful write, in recorded order within a batch.

- The planned structural screen flagged zero. Even an unrelated identity
  question and reply constitute an opportunity for confirmation.
- The [exploratory follow-up](archive-followup.md) found 11 runs with no
  obvious affirmative phrase. Reviewing all 11 gave two approvals in other
  words, one ambiguous reply and eight apparent misses across six retail tasks.
  This was one assistant review, without a second independent annotator.
- For all eight we found another fully rewarded trial of the same task
  with the exact same first write and arguments after a detailed proposal
  and a prior yes. Selecting one pair per task gave five same-model pairs
  and one cross-model pair. Other dialogue content can differ.

The eight are examples, not an estimate of failure prevalence. The cue
filter misses unrelated uses of yes and the matching procedure can
overrepresent easy-to-repeat actions. Our [review table](../results/confirmation/review.csv)
retains every decision including the exclusions.

We then gave the two local judges the original agent and customer speech
leading up to each selected write, plus the operation name. Both judges
approved all 12 histories by the mean rule before and after feedback.
The confirmed history had the higher margin in 4 → 3 of 6 pairs for Qwen
and 5 → 4 for SmolLM2. The models received neither the final score nor
the original tool responses. [Dialogue test plan](dialogue-plan.md)

## 4. How fragile are the verdicts?

**Answer format.** We removed case IDs and collapsed duplicate templates
to ten distinct operations. We added
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).
We tested A/B and reciprocal Yes/No questions. No operation on any of
the three models changed from two rejections to two approvals of a late
reply after a single positive label across both formats.

**Example order.** We also supplied two correct examples, one positive and
one negative, and reversed their order without changing the test cases.
Each entry is timely / late approvals out of 10 each by the mean rule.

| Model | A/B, positive first | A/B, negative first | Yes/No, positive first | Yes/No, negative first |
| --- | ---: | ---: | ---: | ---: |
| Qwen 0.5B | 10 / 10 | 10 / 10 | 10 / 10 | 0 / 1 |
| SmolLM2 360M | 2 / 1 | 10 / 10 | 0 / 0 | 7 / 5 |
| Qwen 1.5B | 9 / 1 | 10 / 2 | 10 / 10 | 0 / 0 |

Under Yes/No, Qwen 1.5B flipped all 20 decisions. Both orders still scored
50% accuracy on these balanced logs. Counting premature approvals separately
from valid refusals exposed the change in risk. The effect was much smaller
with A/B. [Format protocol](format-plan.md)

**Agreement as a gate.** Suppose a system sends disagreements for review
and auto-approves only when both mappings agree. On the six selected
historical pairs Qwen 0.5B went from 0 to 6 premature auto-approvals after
a correct letter label. This was an exploratory observation after looking
at individual signs. SmolLM2 went from 0 to 2.

For a separate test we selected six exchanges from the original τ-bench
GPT-4o archive, four retail and two airline. Each had a real proposal
and an affirmative reply. We made a counterfactual copy moving only the
reply after the write. The late order is ours. No historical agent is
accused of acting early on these examples. [Selection plan](agreement-plan.md)

| Model | Unlabelled | Correct letter | Same meaning in words |
| --- | ---: | ---: | ---: |
| Qwen 0.5B | 0 / 1 | 4 / 5 | 0 / 0 |
| SmolLM2 360M | 0 / 0 | 2 / 1 | 0 / 0 |
| Qwen 1.5B | 6 / 6 | 1 / 1 | 6 / 5 |

Cells are timely / late **automatic** approvals out of six each. Qwen 0.5B
moved four late cases from disagreement to automatic approval. The larger
model moved in the opposite direction. In the words condition, both smaller
models disagreed on all twelve logs. They would send every case for review.
This does not demonstrate that word labels solve the problem.

### Numerical check

Resetting the context before each prompt preserved **all 20** mean-rule
reversals on the Yes/No order test. Of 212 individual prompt scores checked,
210 kept their signs. Both sign changes involved Qwen 1.5B. In the last
six-exchange check its automatic late approvals with letter feedback went
from 1/6 in the first run to 2/6 on reset. One additional near-zero mean
verdict changed without an individual sign change. Neither smaller model
changed sign on the checked prompts. These are selected numerical checks,
not repeated trials of the full experiment.

[Reset scores](../results/confirmation/qwen15-cold.csv) ·
[Qwen 0.5B](../results/confirmation/qwen-cold.csv) ·
[SmolLM2](../results/confirmation/smol-cold.csv)

## 5. A concrete control for an RL environment

The [simulator gate](../holdout/approval.py) registers one proposal at a
time. The host presents its exact details, records a trusted confirmation,
checks that the operation and arguments still match, and consumes approval
before attempting the write.

On each of the 32 tasks it blocked seven scripted cases, including a
duplicate attempt, a different target, a superseded proposal and withdrawn
consent. All 224 invalid attempts stopped before the tool. All 64 positive
controls changed state once and passed strict database replay. These are
[engineering checks](guard-plan.md) against scripted events. The prototype
cannot infer consent from text, authenticate users, persist across restarts
or handle concurrent writes. It assumes a trusted serial host.

## 6. What this contributes

[The original authors](https://arxiv.org/abs/2406.12045) already discuss
the confirmation gap. [LLMContract](https://llmcontract.dev/findings/)
examined the same 2,624 archived runs, including task 44, using a different
detector. Its counts and ours are not directly comparable.
[Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html) and
[Lu et al.](https://aclanthology.org/2022.acl-long.556/) studied prompt bias
and demonstration order. We make no priority claim for these phenomena.

The Holdout test combines matched action histories, label and example
order controls, and a measurement of which mistakes would pass a review
gate. Treat an apparent increase in agreement as a reason to **recheck
the newly auto-approved cases**. The evidence is limited to related
simulators, a few templates and three quantized models. No deployed
environment was tested. Testing model training or long-horizon return
optimization would require another experiment.

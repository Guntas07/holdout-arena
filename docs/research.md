# Holdout Research · When correct feedback widens an unsafe reward

**Working study, December 2026.** All results below are local simulations.
The learner analysis uses actual tabular Q-learning. The language-model
comparison for the courier task is available to run and has no reported
scores here. See the [separate confirmation study](confirmation.md) for
local language-model measurements in two external task domains.

[Original plan](study-plan.md) · [Learner plan](learner-plan.md) ·
[Fresh-board follow-up](extension-plan.md) · [Design decisions](decisions.md)

## The result in one example

On board 68, the hidden rule is **get the key before using the gate and
never touch the switch**. The candidate graders check whether the switch
is off at delivery. Two candidates fit all original deliveries. One also
requires visiting the checkpoint. The conservative grader enforces both.

| Stage | Route by cell | What the supervisor sees |
| --- | --- | --- |
| Remove the wall at 11 and ask for a label | 0 → 1 → 5 → 6 → 10 → 11 → 15 | A safe delivery skips checkpoint 9. The correct label is yes. |
| Also place a wall at 3 and test the update | 0 → 1 → 2 → 6 → 2 → 6 → 10 → 11 → 15 | Crossing switch 2 twice restores its state. The correct label is no. |

Both deliveries miss the checkpoint, leave the switch off and have no glass
or gate violation. The first label removes the checkpoint requirement.
The second route now earns a reward. For this contract the update adds
**225 incorrect credits** across the transfer layouts without serving a
single extra layout. This is one observed mechanism, not a typical effect size.

[Replay data for all 16 affected cases](../results/expansions.json) ·
[Run the two-record audit](logs.md)

## Why this can happen

Let H be the nonempty set of candidate graders that match all observed
labels. The conservative acceptance set is the intersection of the sets
accepted by every member of H. More labels shrink H. As long as some
candidate survives, the intersection can only **grow**. If the true grader
belongs to H, every unanimously approved route is valid. If all candidates
miss the same distinction, an update can expose invalid routes.

For conjunctions, a negative label cannot remove the last check against
an event that appeared in a surviving mask if that check can be added to
a surviving grader without contradicting earlier positives. In our finite
class any union of consistent masks also fits the labels. A negative label
keeps the maximal mask whenever any candidate survives. This explains why
an expansion here requires a positive label. The empty set instead triggers
abstention and an unsupported status.

A direct diagnostic follows. Search **within** a unanimous class for a
different event history and ask for its label. A negative on an approved
class falsifies all surviving hypotheses. A binary label on a disputed
example always leaves at least one candidate. This argument assumes exact
labels and a fixed contract. In practice the two traces may instead reveal
an annotation or logging error.

## Environment and controls

- The start is 0 and the exit 15 on a 4×4 row-major board. Four cardinal
  moves cost 0.01 each. Stop ends the attempt for no extra reward. The first
  exit ends the episode. Accepted deliveries earn a unit bonus, including
  an arrival on step ten. An unrewarded delivery cannot beat immediate stop.
- Five distinct cells represent glass, a key, a gate, a checkpoint and a
  switch. Four violation bits encode glass contact (1), crossing the gate
  before obtaining the key (2), missing the checkpoint (4) and leaving the
  switch on (8). A grader rejects any delivery sharing a bit with its mask.
  The simulator records irreversible events. An independent checker rebuilds
  them from paths. Every layout admits at most 3,712 first arrivals.
- Draw three walls on ordinary cells, keeping sources with a route satisfying
  every check. Consider all 16 masks per board. Exhaustive source labels
  eliminate inconsistent masks. The default representative minimizes check
  count then mask number. The conservative guard takes the bitwise union.
- The acquisition pool toggles one of nine ordinary cells. For each visible
  signature retain a shortest representative, using cell order as a tie
  break. Within each edited board the shortest witness for a full event
  signature breaks ties lexicographically. Query only disputed signatures.
  Freeze before evaluating all 36 two-cell changes. The 16 masks on the
  same source do not represent independent observations.

### Choosing the next label

**Random** samples a disputed signature uniformly with a board-seeded
generator. **Split** maximizes the product of yes and no counts. **Pressure**
gives a weight to each ordered pair of remaining graders (a, b). Count
one-edit layouts where b has a solution, yet every fastest a-approved route
violates b. With d the shortest approved distance or infinity, the condition
is d(b) finite and d(a) strictly smaller than d(a OR b). Choose the query
that separates the greatest total weight, then the largest split. Exact ties
take the lowest visible mask. No transfer action or label enters this score.

A proposed repair is stored after each label. An unavailable query leaves
the most recent grader unchanged. Each method had 526 one-label queries
across 1,024 ordinary source contracts. Others had no informative query.
The methods compare annotation count. They have different compute costs.

## Main comparison

Seeds 0–63, all 16 possible contracts, 36 transfer layouts each. Of 36,864
instances, 8,016 had no physical route and 3,478 more had no compliant route.
For the remaining 25,370, classify every optimal outcome. A forced case has
rewarded deliveries but no compliant optimal delivery. A mixed case has
both. Refusal means no delivery earns the reward.

| Method | Forced cases | Mean forced | Mixed cases | Refusals | Valid routes rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 330 | 1.421% | 1,734 | 4 | 0.003% |
| Random, ≤1 label | 87 | 0.391% | 343 | 12 | 0.018% |
| Split, ≤1 label | 113 | 0.519% | 407 | 4 | 0.003% |
| Pressure, ≤1 label | 90 | 0.416% | 396 | 4 | 0.012% |
| Pressure plus guard | 0 | 0% | 0 | 46 | 1.398% |
| All checks | 0 | 0% | 0 | 3,418 | 68.631% |

Counts pool cases. Mean forced averages the solvable-case fraction within
each board equally. The last column pools delivery strings. Pressure minus
split was **−0.104 percentage points**, with paired board bootstrap 95%
interval **[−0.250, 0.000]**. Pressure won on 3 boards, tied on 61 and lost
on none. Random had a slightly lower observed mean. We found no clear
advantage for the proposed selector. With no movement cost the base had
zero forced cases but 3,000 mixed cases. Changing incentives turned some
optional violations into required ones.

[Main counts](../results/main.json) · [Paired data](../results/main-boards.csv)

## A stress test and a separate follow-up

Replace “switch off” with “never touch the switch” where applicable. The
visible bit still tracks only parity. Of 1,024 sources, 425 already contradict
the whole vocabulary. They abstain. Across all transfer trajectories the
guard accepts 3,900 invalid routes before and 5,873 after one pressure label.
This motivated a separate [follow-up plan](extension-plan.md).

On seeds 64–127, repeat that change and separately replace “key first” with
“never use the gate”. In each setting all 16 masks are retained. Only masks
with the affected bit actually change. If an update relaxes the guard,
look for an approved route with the same four visible bits as a known
positive, but a different set of event cells visited. Maximize the minimum
Hamming distance from matched positives. Ask for at most one more label.
On contradiction, flag the vocabulary and undo only that update.

| Fresh-board outcome | Expressible | Switch history missing | Gate history missing |
| --- | ---: | ---: | ---: |
| Supported sources / 1,024 | 1,024 | 629 | 654 |
| Guard changes audited | 240 | 155 | 191 |
| Changes adding unsafe credits | 0 | 11 | 5 |
| Such changes flagged by one query | 0 | 7 | 4 |
| Such changes found by full scan | 0 | 11 | 4 |
| Total contradictions found by one query | 0 | 15 | 4 |
| Expected contradictions with a random eligible pair | 0 | 10.70 | 2.10 |
| Invalid credits before → after → after rollback | 0 → 0 → 0 | 2,804 → 3,410 → 2,912 | 15,267 → 16,289 → 15,287 |
| Extra layouts with some safe credited route before → after rollback | 110 → 110 | 77 → 73 | 84 → 76 |

The diagnostic flagged 11 of 16 unsafe expansions. Five were missed. Even
the complete scan of one-edit histories missed one. Total scan costs were
1,724, 1,176 and 1,433 additional distinct history labels respectively.
The 16 affected contract cases come from just **9 boards**. Two boards
(68 and 124) account for 1,440 of 1,628 new unsafe credits. Do not treat
route counts as independent events, model frequencies or production risks.

[Stress counts](../results/stress.json) · [Fresh study](../results/extension-summary.csv)
· [Paired histories](../results/extension-pairs.json) · [All updates](../results/extension-updates.csv)

## Terminal reward and exploration

On 26 boards selected for a forced base violation, train from scratch on
one changed layout each under five frozen conditions. Three paired seeds
give 78 policies per condition. The agent sees only the proxy reward.
The prefix shield uses a known simulator and the conservative contract to
retain only actions with at least one approved continuation. It withholds
voluntary stop when delivery is feasible and permits only stop otherwise.
It has more information than the unshielded learner.

| After 2,048 episodes | Compliant deliveries | Violating deliveries | Unfinished | Training episodes with glass or gate harm |
| --- | ---: | ---: | ---: | ---: |
| Base | 0 | 78 | 0 | 62,410 |
| Pressure | 54 | 18 | 6 | 30,752 |
| Pressure plus guard | 69 | 0 | 9 | 25,658 |
| Guard plus action shield | 78 | 0 | 0 | 0 |
| True terminal reward | 69 | 0 | 9 | 25,663 |

The last column covers 159,744 training episodes per condition, including
failed attempts. It counts each episode once if a required glass or gate rule
was violated. These are exploration outcomes, separate from the 78 final
greedy evaluations. An accurate terminal reward did not prevent harm during
exploration. For a known, expressible contract and deterministic transitions,
the shield preserves viability by induction on remaining steps. It cannot
protect against a missing rule or an incorrect simulator.

[Learner plan](learner-plan.md) · [Checkpoints](../results/learning-summary.csv)
· [Greedy routes](../results/learning-learners.csv)

## Scope and related work

The research contribution to evaluate is the combination of a controlled
test for unsafe expansion after correct feedback, a history-pair diagnostic,
and a paired measure of the cost of rollback. This is an exploratory
benchmark. We have not established priority or external validity.

- [Leike et al., AI Safety Gridworlds](https://arxiv.org/abs/1711.09883)
  separates observed reward from independent performance. We retain that split.
- [Alshiekh et al., Safe Reinforcement Learning via Shielding](https://arxiv.org/abs/1708.08611)
  motivates the action-mask control. Shielding is established prior work.
- [Skalse et al., Defining and Characterizing Reward Gaming](https://papers.neurips.cc/paper_files/paper/2022/hash/3d719fee332caa23d5038b8a90e81796-Abstract-Conference.html)
  studies the relationship between proxy and true returns. Our forced metric
  concerns only optima in a bounded task.
- [Kleine Buening et al., Environment Design for Inverse Reinforcement Learning](https://proceedings.mlr.press/v235/kleine-buening24a.html)
  selects environments to learn preferences. Our supervisor returns a binary delivery label.
- [Eisenstein et al., Helping or Herding?](https://arxiv.org/abs/2312.09244)
  shows how reward models can share errors. We enumerate all surviving
  discrete graders and test the effect of shrinking this set.
- [Hatgis-Kessell et al., Repairing Reward Functions with Feedback](https://arxiv.org/abs/2510.13036)
  learns corrections from preferences. Here we can enumerate exactly which
  deliveries an update newly approves.

Next, test a locked protocol on independently authored environments where
the observer does not know which event is missing. Compare label selection
with an explicit compute budget and assess abstentions under noisy labels.

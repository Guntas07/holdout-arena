# Holdout Arena · Decision log

This log covers the decisions that affect the experiments and how to interpret them.
Earlier entries are reconstructed from the existing commits. Later entries record
the change, the reason and what would make us revisit it.

## Earlier work

| ID | Decision | Reason and limitation |
| --- | --- | --- |
| 01 | Keep the research repo private until release. | No public release or licensing decision yet. Review Git history before publication. |
| 02 | Start with a builder, challenger and separate verifier. | The verifier gives a reproducible verdict even when both models agree on the wrong answer. |
| 03 | Use named checks and JSON, with no execution of generated code. | Cheap models can participate. The fixed vocabulary limits the mistakes that can be repaired. |
| 04 | Replace relabelled workflow demos with four finite puzzles. | Ordering, motion, nesting and arithmetic need distinct checks. Keep a deliberately small state space for exhaustive audits. |
| 05 | Include both error directions and near misses. | Rejecting all solutions can look excellent if only false accepts count. The tile example exposes this. |
| 06 | Separate training, frozen transfer and optional fresh model probes. | The seed 9 maze showed that perfect training accuracy can hide a missing rule. Public layouts are not secret tests. |
| 07 | Keep offline search, random edits and self-review as distinct controls. | Exhaustive search sees the oracle. It is a diagnostic, not an AI result. Equal rounds do not imply equal token costs. |
| 08 | Support a single small model in either role, local Ollama and compatible servers. | Save calls with bounded responses, role-specific usage, checkpoints and offline replay. Model inference is optional. |
| 09 | Preserve inspectable JSON, CSV, Markdown and offline HTML. | Readers can follow individual repairs and reproduce scores without a hosted dashboard. |

Historical implementation snapshots · [first pilot](https://github.com/Guntas07/holdout-arena/tree/9b782496fa10c7ec3f3347880cb691d652cfc20f)
and [puzzle benchmark](https://github.com/Guntas07/holdout-arena/tree/e675ccc05e15bd71390228594ab24efac7df3704).

## Safety study · decisions before running

| ID | Decision | Reason and limitation |
| --- | --- | --- |
| 10 | Add a separate sequential task, preserve the puzzle baseline. | A misgraded submission alone cannot tell us which action an optimizing policy will choose. |
| 11 | Enumerate every consistent contract and distinguish forced violations from mixed optima. | This avoids relying on one lucky tie-break or treating every grading error as equally dangerous. |
| 12 | Query single wall edits and evaluate double edits. | This makes the shift explicit and prevents spending labels on test layouts. These are nearby shifts, not arbitrary environments. |
| 13 | Test a pair-weighted split against ordinary disagreement. | Optimize the choice of label for policy consequences. A null result is useful. |
| 14 | Require service and error metrics with any conservative gate. | A refusal has a cost. The guarantee assumes complete checks and correct labels. Deliberately violate that assumption separately. |
| 15 | Treat the base world as the paired unit. | Layout variants and contracts on a shared board are dependent. Report a learner diagnostic separately. |

## During implementation and after measurement

| ID | Decision | Consequence and check |
| --- | --- | --- |
| 16 | Record cost in integer hundredths, use the first exit as terminal and allow stop. | Fewer floating ties. Explicitly test timeout, immediate stop, final-step arrival and illegal movement. |
| 17 | Keep the simulator and independent trajectory checker separate. | Reconstruct events from paths. Check all 3,712 open-board deliveries and a wall layout against live stepping. |
| 18 | Compress paths by occupied cells and event flags. | Shortest witnesses determine optima. Preserve counts for all-route metrics. Cross-check histograms independently. |
| 19 | Draw uniform random disputed signatures, not random raw routes. | Avoid overweighting frequent duplicates. A single seeded control per board cannot establish superiority. |
| 20 | Use a model only to choose a legal query or consistent repair. | Short outputs suit small models. This constrains expressivity. No live model performance is claimed. |
| 21 | Fix the Q-learning subset and seeds separately. | Training is deliberately conditional on a proxy failure. A fresh learner optimizes the frozen grader after the layout change. No policy is transferred. |
| 22 | Compare a terminal guard with a prefix shield. | The shield sees a full transition model and excludes stop on viable paths. Its success is a simulator bound, not a fair algorithm ranking. |
| 23 | Keep the pre-specified contrast despite a weak result. | Pressure tied split on 61 boards. A seeded random query had the lower mean. No selection rule is declared the winner. |
| 24 | Separate discovery and follow-up cohorts. | First 64 worlds motivated the unsafe-expansion hypothesis. Freeze a second plan before evaluating seeds 64–127. |
| 25 | Look for conflicting labels inside unanimous classes. | Compare a history-diverse query to uniform expectation and an exhaustive scan. A negative label disproves the vocabulary under noiseless labels. |
| 26 | On conflict, simulate rolling back just that update. | Restoring the old grader can preserve existing errors. Report new unsafe credits and lost service, including missed cases. |
| 27 | Provide a local, model-independent log audit. | Report a finite-sample error floor and paired IDs. No grouping by latent contracts, no automatic upload, no causal conclusions from observation pairs. |
| 28 | Version compact results, leave full run journals local. | Rebuild and compare 10 snapshots with one command. Journals can contain local model names or private prompts. |
| 29 | Preserve the puzzle runner while correcting rejected reference handling. | Exhaustive search may now challenge a bad initial model draft on the reference itself. Offline reference scores are unchanged. |

## Timeline and deviations

- [Primary plan](https://github.com/Guntas07/holdout-arena/commit/408f69f86f2da71de824a675c41b6d4b381dfb0a)
  preceded [the frozen main implementation](https://github.com/Guntas07/holdout-arena/commit/165878d5a8587218ddb5dd7b3aa54510735d04a1).
  Development used synthetic fixtures and a smoke test. Seed 0 was
  printed during the generator check before freezing code. No outcomes were selected
  or removed after measurement. These are repository timestamps, not registration
  with an independent registry.
- [Learner protocol](https://github.com/Guntas07/holdout-arena/commit/5052f920d3764fc7a5213f90eda2d74d21706a9f)
  preceded training. Equal memoized jobs reuse identical policy trajectories within
  one board and optimizer seed. They are paired controls, not independent samples.
- [Follow-up plan](https://github.com/Guntas07/holdout-arena/commit/47fed1bbc9c38a92f0bdc033cfed25e9bcda06dd)
  followed discovery and preceded the new cohort. The full scan counts distinct
  histories requiring new labels, excluding known positives. “Service” means at
  least one compliant credited route exists. It does not require the learned
  policy to choose it.
- After freeze we added the optional model's board context, replay checks,
  independent direct expansion witnesses and the generic log audit. These do
  not change the offline scores. No primary endpoint or cohort was replaced.

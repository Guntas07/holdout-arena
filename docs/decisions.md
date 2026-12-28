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

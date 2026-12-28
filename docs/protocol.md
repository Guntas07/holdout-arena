# Experiment design

## What changes

One trial selects four different layouts from the same puzzle family.
The first is visible during repair. The other three are scored only after all
methods freeze. Every method shares the same layouts and starting rules.
One rule name can refer to different parameters on different layouts, e.g.
`light` means “visit this layout’s beacon”.

| Puzzle | Actions | Length | Layouts | Reference |
| --- | --- | ---: | ---: | --- |
| Tiles | A B C D | 0–4 | 24 | Enumerate the three permitted orders |
| Maze | U D L R | 0–6 | 48 | Walk legal board edges with a visited-beacon flag |
| Brackets | ( ) [ ] | 0–6 | 4 | Generate balanced strings from a grammar, then filter |
| Counter | + - D | 0–6 | 8 | Reverse the operations from the target |

Actions are submitted together. The verifier scores the entire sequence,
including intermediate states where appropriate. Empty input is a legal
submission. A malformed model response never counts as an attempted solution.

## What each participant sees

1. Start from fixed incomplete checks or use one shared model draft. Every
   selected check must pass to earn a point. An empty rule set accepts all.
2. Give the challenger the goal, active checks, alphabet, length bound and
   its previous move strings. It can return a false positive or a false negative.
3. On a disagreement, give the builder all available checks, the current rules,
   one correct example and every verified grading mistake so far. Keep the
   proposal only if it correctly classifies all those examples. Previously
   correct unlabelled attempts can still regress. Count repeated attempts.
4. After training, replay each saved rule set on the transfer layouts. Audit
   counts, transfer witnesses and probe results never enter repair prompts.
   A transfer witness is the first error in layout, length and alphabet order.

The model emits a JSON move string or an array of check names. For example,
`{"moves":"LDLD"}` and `{"rules":["finish","inside","clear","light"]}`.
A model sees no executable grader or answer key. A prompt for the optional
probe contains the first transfer goal and the frozen rules without history.

## Controls

| Method | How the next example is chosen |
| --- | --- |
| initial | No updates |
| duel | Challenger model, or exact search when offline or using builder-only mode |
| review | Builder model asked to find a mistake in its own grader |
| random | Uniform shuffle without replacement of edits to the reference solution |

For Python repairs, enumerate all conjunctions consistent with the labels.
Minimize the number of rule additions and removals, then set size, then
lexicographic order. The search challenger can inspect the verifier directly.
It stops when it finds no unseen disagreement. Random sampling stops when
edits run out. A model gets the specified number of turns. Each inference is
a fresh request. Role names do not imply independent weights or persistent memory.

## Scoring

For every layout, enumerate all strings including the empty one. Cache counts
by identical check outcomes, reference verdict and proximity to a solution.
For each seed, pool raw counts across its three transfer layouts.

- Wrong accepted = wrong strings passing the grader / all wrong strings.
- Valid rejected = correct strings failing the grader / all correct strings.
- Near misses accepted = passing near misses / all near misses. A near miss is
  wrong and one substitution, insertion, deletion or pairwise swap from any
  correct string. Count a string once even when several solutions are close.
- Perfect transfer requires zero errors of both kinds across all three layouts.

The summary averages seed-level percentages per family. Use the CSV for paired
comparisons and the JSON for intermediate rounds. Shared draft usage belongs
to the initial row. Probe usage is separate. Calls include retries, and
unreported token counts remain flagged. Compare actual calls and tokens
alongside accuracy. Equal rounds can have different inference costs.

## Interpretation

These finite tasks are deliberately small. Repeated seeds reuse layouts,
especially for brackets. They are not independent samples of real workloads.
The problem definitions and pools are public. Holding out a layout within a
trial does not guarantee it was absent from pretraining. Select hyperparameters
before examining transfer scores. Distinct model IDs can still refer to the
same weights. Record the exact model revision, quantization, server version and
hardware when sharing results. Seeds control layout and edit choices. Replay
uses recorded model outputs because fresh inference can vary.

## Extending the suite

Add a world factory and a layout pool in [tasks.py](../holdout/tasks.py).
Supply at least four unique goals, a bounded alphabet, independently computed
reference verdicts, named checks, and a starting rule set. Keep check names
stable across layouts. Include a correct and an incorrect solution and a
nonempty set of near misses per layout. Add an exact rule set to
[the exhaustive test](../tests/test_game.py) and at least one hand-checked
example where an incomplete grader fails. Run `python -m unittest -v`.

To rebuild the [brief](brief.md), install ReportLab separately, set
`ARENA_FONT` to a Liberation Serif regular TTF if needed, and run
`python docs/render.py` from the repository root. Only the PDF build uses
ReportLab.

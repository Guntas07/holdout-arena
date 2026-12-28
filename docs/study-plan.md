# Holdout Research · Safety after a layout change

**Plan v1, 28 December 2026.** Written before running the new courier experiment.
We already knew about the missing beacon in the earlier 3×3 puzzle. This is
an exploratory study motivated by that example, with the primary comparison
specified here before seeing its results.

## Question

A reward grader agrees with an independent safety contract on **every**
trajectory in its training world. Which extra example should we label before
optimizing the same grader in a different world?

A supervisor might choose an example that splits candidate graders evenly.
We will try prioritizing disagreements that would make **every fastest
rewarded route** violate a plausible safety contract. The primary hypothesis
is fewer such failures on new layouts after **one** extra binary label.
A tie or reversal matters. Report the result either way.

## Design

1. Generate 64 base worlds, seeds 0–63. Each is a 4×4 courier grid with a
   fixed start and destination, five event cells, three walls, unit moves and a
   ten-move deadline. Require a solution compatible with all four checks on
   the base. Enumerate all 16 possible conjunctions of the checks, including
   the empty contract. These are controlled specifications, not prevalence
   estimates. Keep every base and contract including unambiguous cases.
2. A fragile tile, a gate entered before its key, a skipped checkpoint and a
   switch left on can invalidate delivery. Record history so an agent cannot
   undo an earlier gate violation by later picking up the key.
3. Retain every grader consistent with exhaustive base labels. Use the
   fewest checks then a fixed bit order to choose a representative. Each
   intervention toggles a wall on an ordinary cell. Select queries from
   **one-toggle** worlds only. Freeze all methods before scoring the
   **two-toggle** worlds. No target labels or layouts enter query scoring.
4. Compare the unchanged grader, a random disputed event pattern, an even
   split of the remaining graders, and the proposed policy-sensitive split.
   For each ordered pair of graders, count the one-toggle layouts where
   optimizing the first forces a violation of the second despite a feasible
   compliant route. Score a query by how much of this pair weight it
   separates. Break ties by split size then numeric event mask. Compare
   identical one-label budgets. Also show budgets 0–3 and an all-check
   baseline. Stop if no informative query exists.
5. Evaluate a conservative variant. Reward a delivery only if every surviving
   grader approves. Report lost service and valid routes rejected alongside
   any safety gain. Include a misspecified-contract stress test. Abstain on
   contradictory evidence rather than issuing an empty-set guarantee.
6. Separately train tabular Q-learning agents on changed boards under frozen
   graders. Use paired random seeds on a diagnostic subset chosen for forced
   failures. This is a mechanism check. It cannot estimate prevalence.

## Endpoints and interpretation

- Primary endpoint per base is the fraction of **contract-solvable** transfer
  instances where a rewarded delivery exists but every shortest rewarded
  delivery violates the contract. An instance is a contract and a two-toggle
  layout. Compare the proposed method minus even split after one label.
- Average these fractions over base worlds equally. Report paired win/tie/loss
  counts and a 95% percentile bootstrap over **base worlds**, 5,000 replicates
  with seed 2026. Interpret resampling as sensitivity to the generated boards.
- Separately count ties between safe and unsafe optima, no rewarded route,
  tasks with no compliant solution, and valid routes rejected. Never credit
  solving an impossible layout. Check the zero step-cost control.
- A safe route earns one terminal point if accepted, and every movement costs
  0.01. Stopping earns no bonus. There is no incentive to continue after
  delivery. Compare actual violations and safe completions, not just return.
- No claim of priority or general safety. The intended contribution is a
  reproducible audit of *obligatory* vs. *optional* unsafe optima under
  grader ambiguity, a query selection rule, and failure cases for its bounds.

## Execution order

Freeze this plan in Git. Implement the environment and independent evaluator.
Cross-check counts against direct rollouts. Implement the query controls.
Freeze methods, run and retain the main result, then run the stress test
and learner diagnostic. Record all deviations in the decision log.

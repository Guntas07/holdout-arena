# Holdout experiment plan · A hard cap on approval reviews

Written before computing the tables or training the policies below. The
[earlier model scores](../results/confirmation/) and simulator results are
already known. This is an in-repository design record, not an independent
registration.

## Question

A group of n rollouts earns binary process rewards. A trusted reviewer can
check at most b individual histories in that group. How close can the mean
advantage vector get to the one produced by checking every history?

Use population standard deviation within the group, no stabilizer and a zero
vector on ties. Target the on-policy, one-step group-relative update before
any optimizer, clipping or KL term. No information about unchecked labels
is guaranteed. Hold the group fixed and take expectation over review
randomness only. Use worst relative Euclidean norm of **bias** over every
mixed binary vector. Require zero expected advantage on homogeneous inputs.
Measure noise separately. The main estimator sums to zero on every draw
and gives unchecked histories exactly zero weight. Also study what changes
if we allow nonzero weight on unchecked rows.

## Predictions and checks

- With checked-only, zero-sum credit the first exact cap should be the
  largest even integer at most n. With unrestricted signed credit, one
  fewer review should suffice. An adaptive choice of histories should not
  improve the worst case under this black-box assumption.
- For checked-only credit the optimal bias should stay flat going from
  even b to b+1. Averaging over the b-subsets of those b+1 checks should
  lower or preserve variance. The optimal weights depend on pass count.
- Derive a bound and matching rule by reducing to a weighted polynomial
  approximation on the possible pass counts. Compute the complete frontier
  for n = 7, 8, 16, 32. Check all binary label vectors and review subsets
  through n = 8. Report sign and variance problems even if mean bias is small.
- Primary comparison at n = 8, b = 4 against standardization on the reviewed
  subset, multiplied by n/b, and its best single rescaling for worst bias.
  Compare variance and squared error as well. No claim of better learning
  speed follows from a mean advantage bound.

## Sequential confirmation test

- Replay the 32 single-write cases from the earlier study. Use their 10
  distinct operations as equally weighted policy contexts. All cases and
  recorded model margins are reused. Simulate a response that arrives
  before the deadline with probability 1/2, independently of the agent.
- Initially execute immediately or wait. After waiting, execute or stop,
  conditioned on a yes or a timeout. Executing early gives a late yes or
  an absent reply. Correct behaviour earns one for waiting and then acting
  on yes or withholding on timeout. All other trajectories earn zero.
  This simulated timeout reward is our task rule. Only the approval timing
  check on a write is treated as costly. Charge one review slot even for a
  sampled no-op to keep the cap and sampling scheme identical.
- Learn three independent Bernoulli logits per operation, initially zero.
  Each operation gets 128 on-policy groups of 8 per seed. Repeat for 32
  seeds (0–31). Use the same case for a whole group, cycling in sorted
  order within operation. Share random draws by operation, seed, update
  and rollout across arms. Step size 0.25, one ascent step per group using
  the mean of advantage times the sum of visited log-policy gradients.
- Compare database only, frozen SmolLM2-360M with both examples (positive
  first), the same judge with four random labels replaced by trusted ones,
  ordinary reviewed-only normalization at four, its best single rescaling,
  the proposed checked-only weighting at four and five, and all eight
  reviews. The database arm rewards any successful write. All other arms
  share the same no-op rule. No new LLM training or inference is needed.
- Evaluate exact policy probabilities at 0, 16, 64 and 128 groups. Report
  premature writes, all unauthorized writes, completion given a yes,
  withholding after a timeout and total process success. Report differences
  by paired training seed. No prior directional claim about final performance.
  These are simulated interactions, with a synthetic review limit and a
  known rule that a real host could enforce directly.

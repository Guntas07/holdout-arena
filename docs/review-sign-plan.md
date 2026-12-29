# Follow-up · Preserve the sign of each trusted decision

The first frontier calculation exposed a defect. At n = 32 and b = 4,
the unrestricted-in-sign, checked-only optimum sets the coefficient
for a 2–2 split to approximately −3.148. A checked failure then gets
positive advantage. At b = 5 the worst mean bias stays the same and all
nontrivial weights are positive. The eight-rollout experiment already has
positive weights at four and five. Its design stands.

Before solving the new optimization, add the following secondary analyses.

- Keep zero sum and zero credit for unchecked rows. Forbid negative
  credit on a checked pass and positive credit on a checked failure.
  Zero on either is allowed. Minimize the same worst-case relative bias
  over this smaller class. Check primal and dual feasibility for every
  group size and budget in the original frontier.
- At n = 32 compare four and five reviews. An extra review may improve
  the attainable bias under this constraint even though it cannot do so
  without the sign rule. Count **all** such even-to-odd transitions,
  not just the first one noticed. Report uncertainty due to sampling.
- As a stress test repeat the confirmation protocol with groups of 32,
  with four or five labels. Compare the original mathematical optimum,
  the sign-constrained optimum, ordinary subset standardization and full
  feedback. Report how often a verified failure has positive advantage,
  separated from effects on training. The larger group uses more rollouts
  per step. Do not compare sample efficiency between group sizes.
- A per-row advantage sign is a property of the input to the update.
  It does not certify that every gradient step reduces violation risk.

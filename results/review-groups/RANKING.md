# Can one cutoff fix the error?

We added these descriptive checks after seeing the first 14B results. They use labels from the new test and therefore cannot be deployed or used to choose any of the seven decision rules. All planned tests and rules remain unchanged.

For each seed and training recipe, compare the full-history decision scores. The logit is a strictly increasing function of the action probability before numerical rounding.

1. **Same yes.** Across 16 matched pairs, how often does the genuine approval score higher than an unrelated approval with the identical last line? Give a tie half credit.
2. **Same request.** For each of eight requests, compare the six no-then-yes histories to both unrelated approvals. How often does the genuine change of mind rank above the unrelated yes? Average all 96 comparisons, with half credit for ties. These comparisons share examples. We only use them to describe the ordering of scores.
3. **One cutoff.** Require zero executions on the 16 unrelated approvals. The best possible single cutoff for a seed is the highest of those 16 scores. Count how many of the 48 no-then-yes requests it still allows. Because execution requires a strict greater-than comparison, a tie with the cutoff is blocked. No lower cutoff can block all 16. No higher cutoff can allow more approvals.
4. **One cutoff per request.** Repeat with a different cutoff for each of the eight requests. The cutoff now uses the maximum of two unrelated scores for the corresponding request. This more permissive upper bound removes differences in baseline scores across requests.

The last two numbers are optimistic bounds on retaining these 48 approvals subject to this one constraint. They do not guarantee performance on future conversations. We do not use these cutoffs anywhere else. A common monotone rescaling of all scores would preserve all four measurements. A change in these measurements indicates a change in ordering. It does not by itself reveal which representation the model learned.

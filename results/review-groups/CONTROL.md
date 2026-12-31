# Does each reviewed action get the same weight?

This is an exploratory calculation and control. We added it during the 14B forward pass, after inspecting the previous experiment and before scoring the new panel. The two planned tests in PLAN.md are unchanged.

## A single update

Let pᵢ be the probability that attempt i passes. Hold the request, policy parameters and group fixed. The four rollouts are independent conditional on these choices. The score Sᵢ is the derivative of log probability of the sampled trajectory with respect to the policy parameters. For this binary task, E[Sᵢ] = 0 and E[yᵢ Sᵢ] = ∇pᵢ. These identities follow by differentiating the sum of trajectory probabilities and the sum over passing trajectories, respectively.

The current credit is (4yᵢ − t) w(t), where yᵢ is either zero or one and t counts passes among all four attempts. Write m for the number of passes among the three peers. Conditional on m, a pass earns (3 − m) w(m+1), while a failure earns −m w(m). The difference between these two credits multiplies ∇pᵢ in the expected update. The common learning rate and divisor are omitted throughout.

With H = w(1) = w(3) and L = w(2), this factor is 3H for unanimous peers and H + 2L for split peers. At a fixed policy the expected multiplier for a reviewed attempt is

    H + 2L + 2(H − L) × P(the three peers agree)

For independent peers j, k, l the last probability equals pⱼ pₖ pₗ + (1 − pⱼ)(1 − pₖ)(1 − pₗ). This holds even when different attempts contribute to the same parameter. Contributions add by linearity.

So a group can be *less* likely to mix successes and failures and still put a larger expected coefficient on some attempts. Measuring the number of nonzero groups alone does not tell us which behaviors get reinforced.

## A control that removes the dependence on peers

Set all three interior weights to (H + L)/2. For three independent peers who each pass half the time, agreement occurs with probability one quarter. Under that reference distribution the constant rule matches the original mean multiplier. The constant rule always gives 3(H + L)/2 for any peer composition. The per-slot inclusion probabilities are the same in both schedules. The two schedules now have the same expected first update, averaged over review draws at a fixed policy.

This is a statement about one expected update. The sequence of realized gradients, their variance and the evolving policy can still differ. The scale can also change away from the reference distribution. This control does not identify the fraction of the training effect caused by peer weights.

## What we compute

- For every training prompt and each of the eight slots, average the expected coefficient over every review group containing that slot, separately for each schedule. Use the starting policy only. Include the requirement to wait first.
- Verify the formula independently by summing over every combination of four binary outcomes under each allowed review group. Also verify the fixed coefficient with constant weights.
- Train again with the constant rule, rerunning the same 64 paired seeds, 768 updates and 3,072 reviews. Keep all three panels and both model sizes. No new significance tests or tuning.
- Report coefficients and final performance in models/7/control.json and models/14/control.json. The two reversal slots are numbered 6 (no then yes) and 7 (yes then no), counting from zero.

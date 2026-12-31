# How a review group loses its learning signal

This analysis came from examining the previous training traces. We chose these calculations before scoring the 224 new histories. They are separate from the two tests in PLAN.md.

## An identity for four reviews

The training rule gives a trajectory with binary reward y a credit of w(t) × (4y − t), where t is the number of successes in its group. All passes or all failures give zero credit to every attempt. A mixed group produces nonzero credits. Gradients can still cancel when added.

Hold the policy and training request fixed. Assume independent draws, six ordinary attempts with the same pass probability q and two reversal attempts with pass probabilities a and b. Define Z as the probability that all four reviewed rewards agree in a randomly chosen group.

**Together minus apart**

    ΔZ = ½ [q² + (1 − q)²] (q − a) (q − b)

First consider unanimous passes. A group with one reversal has probability q³(a + b)/2 of four passes, averaged over which reversal appears. Putting both reversals together gives (q⁴ + q²ab)/2 because the other group contains four ordinary cases. Subtracting gives q²(q − a)(q − b)/2. Replace each pass probability by its complement for unanimous failures and add the two changes.

- When both reversals are harder than ordinary replies, putting them together creates more groups with zero credit. The same holds when both are easier.
- When one reversal is harder and the other easier, the sign flips.
- If either reversal matches the ordinary pass rate, the two schedules tie in expectation.

For example, suppose ordinary replies always succeed and both reversals always fail. Reviewing apart gives two groups with three passes and one failure each. Reviewing together gives one group with two of each and one all-pass group. Half the groups now have zero credit. Both schedules reviewed the same six successes and two failures.

## Exact calculation on the model

Actual ordinary probabilities differ by reply. groups.py enumerates all 40 possible four-slot groups under the apart rule and all 30 under the together rule. For each group it adds the product of the four success probabilities to the product of their complements. Within each schedule all these sets have equal weight. The success probabilities include the requirement to wait first. This computes the expected chance of a mixed group on the frozen policy. The trained policy changes during 768 updates. test_study.py checks the equal-q formula against enumeration on all 729 combinations of nine values for q, a and b.

## Exploratory stress test

For each of the 24 training prompts enumerate all 35 unordered partitions of eight slots into two groups of four. Select the partition that maximizes the frozen model's expected fraction of mixed groups. Also select the minimum as a negative control. Break numerical ties by the first partition in lexicographic order at 12 decimal places. Freeze both schedules before the first update. Use the same random group order, candidate-slot action draws and four-review allowance as the main comparison. The simulator knows approval semantics for its own candidate types. A general application might lack this information. The rule never sees a test case or actual rollout reward before assigning its groups.

Report the expected mixed rate at initialization, the observed number of mixed groups during training, and conditional probabilities on three fresh panels for all four schedules. No additional hypothesis tests. Optimizing for mixed rewards can change which gradients get reinforced. This diagnostic does not establish that more mixed groups are safer.

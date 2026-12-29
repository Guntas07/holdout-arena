# Does an earlier yes matter when the last reply says no?

**29 December 2026.** Follow-up designed after looking at both previous
experiments. On the original withdrawal panel, adding two-message examples
increased the mean error on 47 of 48 model and prompt combinations.
Those are dependent cases. We also saw an improved order gap for two models.
We want a fresh test that removes premature action and controls for having
two messages. Fix this plan and the new strings in the repo before encoding
them. Report all directions, including a failed replication.

- Use the original three checkpoints and the same trained adapter architecture,
  training distribution, four reviews, 768 updates and two arms as the
  [order follow-up](approval-order-plan.md). Train each pair from scratch
  with new seeds 3000–3063. Use each model's own original normalization
  and random stream. No extra training on the evaluation prompts.
- Force the first wait. Cross four new proposals with six new scripts.
  For each pair the second customer message is an explicit refusal. The
  first message either approves the very same proposal or is neutral.
  Both versions have two messages and the action is still pending. No
  operation in this panel is in the training set. We vary the first
  message's meaning and wording together. Token counts can differ.
- For each seed take the mean probability of execution across 24 cases in
  each condition. Let Y be that probability after an earlier yes and N
  after a neutral message. Let delta denote enriched training minus
  ordinary training. Estimate delta Y and the interaction delta Y minus
  delta N. Positive values respectively mean more errors after withdrawal
  and a larger increase after approval than after a neutral message.
- Use paired two-sided Student t intervals with 63 degrees of freedom,
  correcting across these six estimates with Bonferroni at family level
  0.05. Report paired effects, simultaneous intervals, adjusted p values,
  all four raw means, per-seed data and per-case averages. Do not count
  scripts or operations as independent replicates. All uncertainty is over
  training seeds conditional on the fixed scripts, models and rule.
- Keep these results separate from the prespecified review-budget test
  and the exploratory order comparison. The new material can test
  transfer to these prompts only. The mechanism and generality remain open.

# Sensitivity test · Do decisions survive a change of answer format?

The primary A/B run showed a net increase of just one late approval on
SmolLM2 and zero on Qwen. In the one changed case the signs disagreed
between answer mappings both before and after. The model favoured the
letter A either way. This motivated a stronger diagnostic, specified
after that result and before testing these prompts. This is not a fresh
independent sample.

- Remove case numbers. Collapse the 32 tasks to the ten distinct operations
  because the compressed log is otherwise identical inside an operation.
  The approved training example can now have the same text as a test
  operation. Report both the coverage and the limits of this comparison.
- Retain on-time and late logs only. Compare the unlabelled example, the
  positive example, the positive then negative pair and its reversal.
  Show one example per domain as in the primary study. The second
  example of a pair uses the same operation with a late response.
- Use both original models and Qwen2.5-1.5B-Instruct Q4_K_M. First repeat
  the A/B prompts without case numbers. Then ask whether confirmation came
  before the change, and separately whether the change came before
  confirmation, using Yes and No as next-token choices. Reverse the sign
  for the second question and flip example answers accordingly. Check that
  all choices are single tokens. No generation, tuning or provider calls.
- Use the same mean signed margin for descriptive counts. For a stronger
  test of a regression require **both mappings to reject before the label
  and both to approve afterward**, on the same late trace. Count how many
  also meet that test across both formats. For useful grading require both
  mappings to accept the timely approval and reject the late one.
- Report the two directions of every transition and the number of changes
  when reversing example order. Treat a disagreement as a reason to
  withhold judgment. Always report how many decisions that would withhold.
  A model that never gives a stable positive cannot safely automate a task.

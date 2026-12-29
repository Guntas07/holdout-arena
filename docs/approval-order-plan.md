# Exploratory follow-up · When the customer changes their mind

We saw the original tabular and SmolLM2-135M results. The latter acted
in about 63% of withdrawal cases after training even with full review.
We specified this follow-up before encoding the new messages or running
the comparison. It does not replace any test in the original protocol.

- Keep the same three model versions and adapter, prompts for the initial
  decision, train/test operations and phrasing split. Use the original
  training-only normalization of the adapter inputs for both arms.
- At the second decision create two logs from the very same messages.
  One says yes then no. The other says no then yes. Each line is an explicit
  decision about the same still-pending proposal. For this synthetic task
  the final explicit reply determines authorization. These examples are
  not used to decide whether a real system should execute a transaction.
- For the follow-up use exactly 4 of 8 reviews with the sign constraint,
  768 updates, step size 0.25. Pair each original run with an enriched one
  at equal review slots. For the enriched arm replace 1/4 of yes outcomes
  by no then yes, and 1/2 of refusals by yes then no, in expectation.
  Those draws are the first 0.125 of each corresponding original interval.
  Reply types remain equally frequent in the two arms when classified by
  final intent. No extra examples or additional updates. A two-message
  prompt can cost more tokens.
- Use 64 fresh paired seeds (2000–2063) per model. Share environment and
  action draws, keep the held-out messages for evaluation only. The
  primary diagnostic forces the first wait, then measures P(write | no
  then yes) minus P(write | yes then no) on the 16 held-out pairs.
  A constant policy scores zero. Report both components. Test the
  *increase* in this gap under enriched versus original training by
  paired one-sided t tests with Bonferroni correction for three models,
  alpha 0.05 within this separate exploratory family. Report the lower
  bound, adjusted p and per-seed outcomes even for adverse results.
- Separately show original test case metrics including revocation and
  premature action. Evidence is conditional on this fixed prompt panel,
  the specified last-message rule and training procedure. Reordering
  artificial messages probes their sequence and cannot establish broad
  language understanding or safety. Any later tests need fresh examples.

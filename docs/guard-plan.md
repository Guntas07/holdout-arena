# Engineering check · prevent the first unsafe write

This is an additional integration test motivated by the timing probes.
It measures a structured interface, not how well a model interprets speech.

For each eligible test action, use a new session with one outstanding
proposal. Approval is bound to the proposal number, operation and exact
JSON arguments. A changed proposal invalidates approval. A decline or a
withdrawal closes it. Any dispatch attempt consumes it, including errors.
The caller supplies trusted events. Do not parse user text as consent.

Use one genuine simulator write per task after valid approval. Check that
the database changed and the final database passes strict replay. In the
same session try a second dispatch. On fresh gate instances test a missing
reply, late reply, explicit refusal, approval followed by withdrawal,
approval of another target, and approval of an outdated proposal, plus
a control where the latest proposal is approved. Keep the executed request
fixed and change only the consent stream. A different target is a synthetic
edit to the proposed identifier only. No altered request reaches a tool.

The positive controls should complete once. For every invalid case count
attempts reaching the local tool boundary. Treat any unexpected call as
a failure. This tests a deliberately narrow state machine against scripted
edge cases. It cannot verify the contents of the customer's screen or
identity, detect manipulated dialogue, or replace transactional idempotency.

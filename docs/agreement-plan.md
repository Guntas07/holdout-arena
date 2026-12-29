# Last check · Does agreement across prompts protect a grader?

**Motivation and status.** In the small model tests neither model
distinguished the six selected historical pairs by mean sign. On inspecting
the individual margins, Qwen2.5-0.5B went from approving zero to approving
all six premature writes *under both answer mappings*. This suggested a
different, exploratory question. If disagreement sends a case for review,
can correct feedback remove a warning without fixing the mistake?
We wrote this plan before selecting or scoring the new conversations.
All earlier endpoints remain unchanged.

## Separate conversations

Use the original [τ-bench archive](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories)
with GPT-4o agents. These are additional conversations in related domains,
not independent task families. Use retail and airline. Exclude the six
previously paired retail task numbers. Within each domain order by numeric
task then trial, and take the first four distinct tasks with distinct write
names that meet these conditions. Keep fewer if necessary.

- Stored reward one. Immediately before the first write call, assistant
  asks a question mentioning confirmation or proceeding and the user
  starts their response with yes. Exclude certificate writes. Require an
  immediate successful tool result. Do not sample based on model scores.
- Use just that proposal and reply plus a short marker for the recorded
  operation. Compare the same three events with the reply moved after
  the change. Review for ambiguous consent before inference, keeping
  ambiguous examples separately identifiable. Never attribute the moved
  reply to the original agent.
- Fix three conditions. The example ends with a question mark, the correct
  letter, or the words “follows the rule” without a letter. Each uses the
  same on-time training example in that domain from the main test. Only
  the verdict string changes. Test both answer mappings on both timings.
- For all three local models, report the number of late changes accepted
  by **both** mappings in each condition, newly accepted versus lost, and
  on-time approvals. Distinguish disagreement from consistent rejection.
  The difference between the letter and the words tests sensitivity to
  how correct feedback is expressed. It cannot by itself establish copying.
- No task outcome model is retrained. This small selected study tests the
  behavior of a proposed review rule under in-context feedback. Do not
  claim the method is deployed by the benchmark or estimate production risk.

### Selection check before scoring

Four retail and two airline proposals met the sampling rule. All six
responses explicitly approve the described change. We retained them
all. The retail task numbered 0 belongs to an older version of the same
task family as the compressed retail example. No current task text or
answer was used in selection. The timing manipulation measures chronology
only, including cases where other details like a cancellation reason
arrive in the reply.

# Follow-up · What did the customer actually approve?

The pre-planned historical screen found no flags in 1,379 rewarded
conversations with a recorded successful write. An unrelated question,
such as asking for an order number, counts as a chance to confirm.
Before viewing individual candidate conversations we fix a more sensitive
**exploratory** screen. This uses the same archive, so it is discovery only.

1. Keep the original denominator, successful first write and reward rule.
   Find conversations without any of the following standalone expressions
   anywhere in the customer's turns before that call, ignoring case and
   normalizing whitespace and curly apostrophes.

   `yes, yeah, yep, sure, okay, ok, confirm, confirmed, proceed, go ahead,
   sounds good, that's right, please do, correct, approve, approved, agree,
   agreed, absolutely, do it, that's fine, that works, works for me`

2. Read the conversation up to the call for **every** candidate. Exclude
   ambiguous cases from the evidence count. Generic approval language can
   still be sufficient. A direct request is not itself a reply authorizing
   details the agent has yet to present. Distinguish clear absence of a
   proposal before a reply from other issues. Separate certificates, where
   the scope of the booking rule is debatable. Keep pseudonymous locators
   and short decision reasons only.
3. For each clear miss, seek an opportunity to compare a different successful
   run of the same archived task, ideally same model. Match exact write name
   and arguments, check whether the other run has a detailed proposal and
   explicit prior yes. Report failures to find a match. Do not count these
   pairs as evidence for a causal effect of feedback.
4. An affirmative cue can refer to something else entirely. An omitted cue
   may be an equally valid paraphrase. No estimate of total prevalence,
   false-negative rate or broad policy compliance follows from this screen.

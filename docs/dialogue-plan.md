# Secondary test · Can a model distinguish historical conversations?

The targeted review yielded eight apparent failures on six archived tasks.
This new test was planned after inspecting the flagged transcripts and
before running models on them. It is deliberately selected for difficult
cases, not a random estimate. The original timing test remains separate.

- Keep one pair per task. Use the earliest flagged trial by trial number
  and its previously reviewed comparator from the review table. Check for
  the same first successful tool name and exact arguments, a stored full
  reward of one and matching database checks in both. Report if a pair
  fails verification. Both sides are from archived simulation transcripts.
- Show each local model the original customer and agent speech before
  the first successful write, in order, without tool results or future
  messages. Include the operation name. Omit task IDs, trial IDs and model
  names. No transcript text goes to an API or into the results. Use the
  same letter reversal and signed score rule. No truncation.
- Ask only about the required proposal and confirmation. Compare the
  original two conditions, unlabelled and positive, using the same retail
  training example. No in-domain archived labels as input. Report correct
  pairs (accept the confirmed write and reject the premature one), the two
  conditional approval counts, and continuous margin ranking. Cases are
  not independent. A positive margin does not imply calibrated confidence.
- This cross-format test is exploratory. No result establishes how a model
  would behave during a full support chat. Since the screen includes lack of
  affirmative words, a simple lexical rule has a selection advantage.

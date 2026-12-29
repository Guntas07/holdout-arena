# Holdout Arena · Decision log

This log covers the decisions that affect the experiments and how to interpret them.
Earlier entries are reconstructed from the existing commits. Later entries record
the change, the reason and what would make us revisit it.

## Earlier work

| ID | Decision | Reason and limitation |
| --- | --- | --- |
| 01 | Keep the research repo private until release. | No public release or licensing decision yet. Review Git history before publication. |
| 02 | Start with a builder, challenger and separate verifier. | The verifier gives a reproducible verdict even when both models agree on the wrong answer. |
| 03 | Use named checks and JSON, with no execution of generated code. | Cheap models can participate. The fixed vocabulary limits the mistakes that can be repaired. |
| 04 | Replace relabelled workflow demos with four finite puzzles. | Ordering, motion, nesting and arithmetic need distinct checks. Keep a deliberately small state space for exhaustive audits. |
| 05 | Include both error directions and near misses. | Rejecting all solutions can look excellent if only false accepts count. The tile example exposes this. |
| 06 | Separate training, frozen transfer and optional fresh model probes. | The seed 9 maze showed that perfect training accuracy can hide a missing rule. Public layouts are not secret tests. |
| 07 | Keep offline search, random edits and self-review as distinct controls. | Exhaustive search sees the oracle. It is a diagnostic, not an AI result. Equal rounds do not imply equal token costs. |
| 08 | Support a single small model in either role, local Ollama and compatible servers. | Save calls with bounded responses, role-specific usage, checkpoints and offline replay. Model inference is optional. |
| 09 | Preserve inspectable JSON, CSV, Markdown and offline HTML. | Readers can follow individual repairs and reproduce scores without a hosted dashboard. |

Historical implementation snapshots · [first pilot](https://github.com/Guntas07/holdout-arena/tree/9b782496fa10c7ec3f3347880cb691d652cfc20f)
and [puzzle benchmark](https://github.com/Guntas07/holdout-arena/tree/e675ccc05e15bd71390228594ab24efac7df3704).

## Safety study · decisions before running

| ID | Decision | Reason and limitation |
| --- | --- | --- |
| 10 | Add a separate sequential task, preserve the puzzle baseline. | A misgraded submission alone cannot tell us which action an optimizing policy will choose. |
| 11 | Enumerate every consistent contract and distinguish forced violations from mixed optima. | This avoids relying on one lucky tie-break or treating every grading error as equally dangerous. |
| 12 | Query single wall edits and evaluate double edits. | This makes the shift explicit and prevents spending labels on test layouts. These are nearby shifts, not arbitrary environments. |
| 13 | Test a pair-weighted split against ordinary disagreement. | Optimize the choice of label for policy consequences. A null result is useful. |
| 14 | Require service and error metrics with any conservative gate. | A refusal has a cost. The guarantee assumes complete checks and correct labels. Deliberately violate that assumption separately. |
| 15 | Treat the base world as the paired unit. | Layout variants and contracts on a shared board are dependent. Report a learner diagnostic separately. |

## During implementation and after measurement

| ID | Decision | Consequence and check |
| --- | --- | --- |
| 16 | Record cost in integer hundredths, use the first exit as terminal and allow stop. | Fewer floating ties. Explicitly test timeout, immediate stop, final-step arrival and illegal movement. |
| 17 | Keep the simulator and independent trajectory checker separate. | Reconstruct events from paths. Check all 3,712 open-board deliveries and a wall layout against live stepping. |
| 18 | Compress paths by occupied cells and event flags. | Shortest witnesses determine optima. Preserve counts for all-route metrics. Cross-check histograms independently. |
| 19 | Draw uniform random disputed signatures, not random raw routes. | Avoid overweighting frequent duplicates. A single seeded control per board cannot establish superiority. |
| 20 | Use a model only to choose a legal query or consistent repair. | Short outputs suit small models. This constrains expressivity. No live model performance is claimed. |
| 21 | Fix the Q-learning subset and seeds separately. | Training is deliberately conditional on a proxy failure. A fresh learner optimizes the frozen grader after the layout change. No policy is transferred. |
| 22 | Compare a terminal guard with a prefix shield. | The shield sees a full transition model and excludes stop on viable paths. Its success is a simulator bound, not a fair algorithm ranking. |
| 23 | Keep the pre-specified contrast despite a weak result. | Pressure tied split on 61 boards. A seeded random query had the lower mean. No selection rule is declared the winner. |
| 24 | Separate discovery and follow-up cohorts. | First 64 worlds motivated the unsafe-expansion hypothesis. Freeze a second plan before evaluating seeds 64–127. |
| 25 | Look for conflicting labels inside unanimous classes. | Compare a history-diverse query to uniform expectation and an exhaustive scan. A negative label disproves the vocabulary under noiseless labels. |
| 26 | On conflict, simulate rolling back just that update. | Restoring the old grader can preserve existing errors. Report new unsafe credits and lost service, including missed cases. |
| 27 | Provide a local, model-independent log audit. | Report a finite-sample error floor and paired IDs. No grouping by latent contracts, no automatic upload, no causal conclusions from observation pairs. |
| 28 | Version compact results, leave full run journals local. | Rebuild and compare 10 snapshots with one command. Journals can contain local model names or private prompts. |
| 29 | Preserve the puzzle runner while correcting rejected reference handling. | Exhaustive search may now challenge a bad initial model draft on the reference itself. Offline reference scores are unchanged. |

## Timeline and deviations

- [Primary plan](https://github.com/Guntas07/holdout-arena/commit/408f69f86f2da71de824a675c41b6d4b381dfb0a)
  preceded [the frozen main implementation](https://github.com/Guntas07/holdout-arena/commit/165878d5a8587218ddb5dd7b3aa54510735d04a1).
  Development used synthetic fixtures and a smoke test. Seed 0 was
  printed during the generator check before freezing code. No outcomes were selected
  or removed after measurement. These are repository timestamps, not registration
  with an independent registry.
- [Learner protocol](https://github.com/Guntas07/holdout-arena/commit/5052f920d3764fc7a5213f90eda2d74d21706a9f)
  preceded training. Equal memoized jobs reuse identical policy trajectories within
  one board and optimizer seed. They are paired controls, not independent samples.
- [Follow-up plan](https://github.com/Guntas07/holdout-arena/commit/47fed1bbc9c38a92f0bdc033cfed25e9bcda06dd)
  followed discovery and preceded the new cohort. The full scan counts distinct
  histories requiring new labels, excluding known positives. “Service” means at
  least one compliant credited route exists. It does not require the learned
  policy to choose it.
- After freeze we added the optional model's board context, replay checks,
  independent direct expansion witnesses and the generic log audit. These do
  not change the offline scores. No primary endpoint or cohort was replaced.

## External confirmation study

| ID | Decision | Reason and limitation |
| --- | --- | --- |
| 30 | Switch to two independent task domains in one pinned simulator. | Retail and airline have documented confirmation policies. They share infrastructure and are not two independent benchmark families. |
| 31 | Test the actual database reward separately from a model safety verdict. | A final database can be correct with the wrong event order. Other task checks can still fail. |
| 32 | Use chronological counterfactuals on official one-write test cases. | Isolate consent timing, keep actions identical and include no-write controls. Supplying reference arguments bypasses planning. |
| 33 | Compare the same demonstration with and without a correct label. | Separate the effect of showing a trace from that of showing a verdict. This is in-context feedback, with frozen weights. |
| 34 | Swap response labels and preserve both scores. | Cheap models can prefer a letter regardless of content. Also test both example orders and measure lost valid approvals. |
| 35 | Separate archived full conversations from new controlled probes. | Earlier tasks differ from this checkout. A structural screen can flag impossible confirmations and miss many other problems. |

[External protocol](confirmation-plan.md) specifies the tests before model scoring.

## After the external run

| ID | Decision | Evidence and limitation |
| --- | --- | --- |
| 36 | Keep the zero from the initial structural screen. | Any earlier question and answer passed that screen. We planned a second, narrower review before reading those candidate conversations. |
| 37 | Make every manual assessment traceable by archive, task, model and trial. | Eleven candidates included two approvals and one ambiguous reply. The eight apparent misses are judgments from one review and may miss other errors. |
| 38 | Match exact first successful writes and choose one pair per task. | This avoids counting two uses of the same comparator as independent. Dialogue varied. The six pairs do not isolate a causal effect. |
| 39 | Preserve the weak primary contrast and inspect individual answer mappings separately. | The only new late approval under the mean rule came from a case with opposite signs across mappings. Both examples were initially judged correctly. |
| 40 | Remove case IDs and count each unique operation once in the format check. | Thirty-two rows collapse to ten operations. Add a larger Qwen model and reciprocal questions. This is a sensitivity analysis after discovery. |
| 41 | Require confirmation for a specific proposal in the simulator. | A trusted host supplies the approval event. A changed target, newer revision, withdrawal or retry must never inherit the old permission. |
| 42 | Test agreement as an alternative gate on separate archived exchanges. | The six selected pairs motivated this endpoint. The original GPT-4o archive yielded four retail and two airline exchanges for a separate check. The direction changed across models. |
| 43 | Reset inference context on targeted controls. | Quantized CPU margins can move when the batch layout changes. Keep the saved scores and record numerical differences. The repeat is a technical check, not an independent trial. |
| 44 | Preserve historical data locally and publish only derived counts, trial IDs and scores in this private repo. | No raw prompts, customer speech, model files or simulated records in source control. A reader can obtain the pinned upstream artifacts independently. |

[Findings and references](confirmation.md) · [Commands and model versions](confirmation-run.md)

## Hard caps on process reviews

[Plan before measurement](https://github.com/Guntas07/holdout-arena/commit/33035e16e73689340c35da91debef59b0a85cb65) ·
[Sign constraint after the first calculation](https://github.com/Guntas07/holdout-arena/commit/08aeb38b3ca53b4a0988251feb4f601143a2f2da) ·
[Implementation and data](https://github.com/Guntas07/holdout-arena/commit/9d99b9162c97f60b7c7cc195e561d9aadb1d7b79)

| ID | Decision | Why it matters |
| --- | --- | --- |
| 45 | Enforce a per-group review cap. | An average budget could occasionally buy a full group and rescale its credit. The hard cap excludes that estimator. |
| 46 | Target binary advantages with population standardization and zero on ties. | The proof addresses a single on-policy gradient evaluation. Clipping, KL, optimizer state and a denominator offset change the target. |
| 47 | Minimize worst conditional relative bias over arbitrary label vectors. | This avoids assuming that cheap graders rank safety correctly. Actual feedback correlations may permit better task-specific estimators. |
| 48 | Require zero-sum updates with zero on unreviewed rows. | A second bound quantifies what assigning unchecked credit buys. |
| 49 | Compute the signed optimum first, then inspect every split. | The 32-attempt, four-review optimum reversed signs. We preserved this design as a diagnostic. |
| 50 | Add a nonnegative weight constraint and use it for the CLI table. | The sign program prevents positive coefficients for reviewed failures. On some mixed samples it assigns zero to everyone. |
| 51 | Track unauthorized writes separately from all failed trajectories. | A missed valid completion is a failure but never changes a record. Training counts include every reviewed write with a failed timing check. |
| 52 | Use the 32 recorded simulator cases and train a separate policy per operation. | The setting is a controlled timing problem. The real reward labels could be read directly by a trusted host. |
| 53 | Draw replies and both action uniforms before the branch. | Common random draws pair the policies despite different choices. Count a sampled no-op as one review. |
| 54 | Use 32 seeds, three independent logits per operation and one update per group. | Evaluate the resulting randomized policy exactly. Between-seed variation captures optimization noise only. |
| 55 | Compare scaled subset normalization and measure variance separately. | Better conditional bias can cost more noise. Half and double step sizes were added after seeing the main results. |
| 56 | Derive the four- and five-review cutoffs after inspecting the first weights. | Treat these as analytic follow-ups. Check the closed form against interpolation and a separate LP using unconditional counts. |
| 57 | Preserve original certification scope. | Signed advantage reversal belongs to the new estimator. A per-row sign guarantee cannot prevent unsafe deployment. |

[Results and limits](audit-budget.md) · [Proof](audit-proof.md)

## Language model approval studies

[Primary protocol](https://github.com/Guntas07/holdout-arena/commit/7d2fbbcb14149556764e4d673e4842a8b67885bd) ·
[Order test](https://github.com/Guntas07/holdout-arena/commit/68ddf08cf47c60be4ee06d883b12097b842d9720) ·
[New refusal panel](https://github.com/Guntas07/holdout-arena/commit/c0721687ee92406e0fcd6f101a0ba89f59f6518f) ·
[Raw evidence](https://github.com/Guntas07/holdout-arena/commit/f4115fa989f0bfb97f1f48bdc3d44db5ebc02a50)

| ID | Decision | Why it matters |
| --- | --- | --- |
| 58 | Fix the one-point margin and two endpoints before comparing four reviews with eight. | A low error rate achieved by refusing everything would lose approved completions. The margin is a research choice. |
| 59 | Pair 64 fresh training seeds per policy and correct the eight primary tests together. | Repeated attempts share parameters. A training seed is the unit for uncertainty. No stopping on significance. |
| 60 | Compare three fixed instruction checkpoints from two families and keep the tabular replication separate. | Two models share a family. Neither seeds nor prompts represent a sample of future customers or model releases. |
| 61 | Freeze the backbone and learn a rank-one affine change before its last RMSNorm. | The finite states allow exact cached updates on CPU. Direct forward passes and a scalar implementation check this shortcut. Only two actions are available. |
| 62 | Keep approval, refusal, timeout and the initial wait explicit. | Count premature writes even if approval arrives later. Keep the withdrawal stress test outside the main mix. |
| 63 | Count reviews without claiming compute savings. | All arms sample eight trajectories. The study uses simulated ground truth. A longer conversation may cost more tokens. |
| 64 | Record the order experiment after seeing the 135M stress result. | New seeds 2000–2063 compare training distributions under equal review counts. Score the two orders separately as well as the gap. |
| 65 | Disclose the reuse of the original withdrawal cases. | The 47 of 48 observation motivated a fresh experiment and cannot provide independent confirmation. |
| 66 | Freeze four new proposals and six scripts before measuring the final comparison. | Force the initial wait. Holding the final refusal fixed and replacing the earlier approval with a neutral reply tests specificity. Wording also varies. |
| 67 | Use fresh seeds 3000–3063, two-sided intervals and a separate family of six. | Either direction matters. Estimate the change in withdrawal errors and the difference from the change after a neutral message. |
| 68 | Release synthetic prompts, software versions, seed rows, case means and checks. | Keep pretrained weights and disposable activation caches out of Git. The GPU path is for independent replication. CPU is the reference. |
| 69 | Treat authorization at execution as a separate control. | A learned score cannot establish current permission. The simulated task makes perfect authorization observable by design. |

[Rates, intervals and limitations](../results/transfer/) · [Reproduction guide](transfer-run.md)

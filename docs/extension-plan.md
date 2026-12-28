# Follow-up · Can an extra label weaken a conservative grader?

**Status.** Exploratory follow-up specified after the first 64 worlds. The
trigger was 3,900 accepted invalid deliveries before querying versus 5,873
after one pressure query when touching a switch was forbidden. The original
selector comparison remains the primary analysis. Use fresh seeds 64–127.

## Mechanism

For a nonempty set of consistent graders, every previously unanimous approval
remains unanimous after dropping candidates. Thus another correct label can
only expand the unanimously approved set, unless the surviving set empties.
If the true contract is expressible it remains a candidate, so this expansion
cannot add a violation. With a missing distinction, a **correct positive
label can expose a previously blocked unsafe route**. Measure this directly.

## Fixed comparisons

- Keep the original base generator, transfer pairs and pressure rule. Run the
  ordinary 16 contracts, then two separate misspecifications. In the first,
  "switch off at delivery" becomes "never touch the switch". In the second,
  "get the key before entering the gate" becomes "never enter the gate".
  Only contracts containing the replaced requirement are affected.
- Report unsupported sources separately. Among supported sources measure
  new unsafe credits, newly served solvable cases and the number of source
  contracts affected after at most one pressure label. Count distinct
  trajectory/layout/contract tuples, not independent observations.
- Diagnostic hypothesis. Can one more label *falsify the rule vocabulary*
  when all surviving graders approve? Only audit supported contracts whose
  guard changed after the first label. Label at most one single-wall route
  that has the same four visible event bits as an approved source or queried
  route, but a different five-bit set of event cells visited. Do not inspect
  transfer layouts or truth to pick it.
- Select the largest minimum Hamming distance from previously approved visit
  sets with matching visible bits. Break ties by shortest length, then
  edited cell and move string. Compare to the exact expectation under uniform
  selection of a distinct alternative (visible bits, visited set) pair.
  Include the standard next disputed query as a structural control. A
  disputed binary label can never empty the class, since both outputs
  already have support. Do not claim an empirical advantage from that fact.
- A new negative label on a unanimously accepted route is a contradiction.
  Flag it for review. As a containment diagnostic, roll back that update
  only. Report remaining unsafe credits and lost service. Rollback cannot
  repair previously approved unsafe routes. No claim of protection if there
  is no witness. Preserve a paired trace with matching visible features.
- Include a complete scan of *all* unanimously approved one-edit histories
  as an expensive ceiling. Charge its full number of distinct visited-set /
  signature queries. This is a diagnostic of blind spots in the finite
  feature language, not a recommendation to expose a real agent to harm.

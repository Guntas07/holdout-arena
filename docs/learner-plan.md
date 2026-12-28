# Diagnostic · optimizing the frozen reward

Fixed before running Q-learning. This conditional analysis is separate from the
primary pre-specified comparison. It deliberately selects revealing cases.

- On each of the same 64 base worlds, scan contracts 0–15 in order and then
  wall pairs in lexicographic order. Take the first contract-solvable transfer
  where **all** fastest deliveries under the base representative violate the
  true contract. Skip worlds with none. The learner never selects the cases.
- Freeze the base grader, one-label pressure repair, its conservative
  intersection, and the correct contract as a positive control. Compare a
  fifth arm using the same conservative reward plus a prefix action mask.
- Tabular Q-learning starts from scratch per changed layout and grader. Use
  3 seeds (0–2), 2,048 episodes, checkpoints 32, 256 and 2,048. Undiscounted
  finite horizon, deterministic transitions, step size 1, optimistic initial
  value 100 in integer reward units, 0.1 uniform exploration, random training
  ties, fixed action order for greedy evaluation. Train with proxy reward only.
- Count compliant goal arrivals, violating arrivals, reward-bearing violations
  and unfinished episodes. Separately count irreversible glass/gate violations
  **during learning**, including failed and stopped attempts. These events
  matter even when the terminal grader withholds reward.
- The prefix mask permits a movement only if some continuation to an approved
  delivery remains. It withholds voluntary stops on viable prefixes. On an
  initially infeasible layout it permits only stop. It uses the known
  transition graph, deadline and conservative grader, never the true contract.
  This comparator has more access than plain learning and may refuse service.
- Compare outcomes descriptively. Three optimizer seeds on one board do not
  constitute three independent environments. The construction tests a
  failure mechanism. It cannot estimate general RL agent behaviour.

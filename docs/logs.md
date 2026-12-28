# Auditing an existing grader

Start with one fixed task contract and a set of independently adjudicated
trajectories. Export one JSON object per line. Keep only a pseudonymous
trace ID, the exact discrete observations exposed to the grader, and a
boolean verdict. Exclude the verdict and ID from the features.

```json
{"id":"run-1","features":{"switch_on":false,"finished":true},"valid":true}
{"id":"run-2","features":{"switch_on":false,"finished":true},"valid":false}
```

```sh
python audit_logs.py examples/switch.jsonl --fail-on-conflict
```

Exit codes are 0 for a successful scan, 1 for conflicts when the flag is
present and 2 for malformed input. Feature names must be consistent.
Values may be strings, booleans or integers. Floats, duplicate IDs,
duplicate keys and missing values fail validation. Only IDs and group
counts are emitted. No requests are made.

## What the counts mean

For each observed signature x, let p and n count independently validated
positive and negative records. A deterministic binary function of x must
choose the same answer for the group. Approving costs n errors and rejecting
costs p. Summing min(p, n) gives the empirical error floor over unrestricted
deterministic functions of the supplied features. A narrower grader class
can do worse.

At zero false approvals every group containing a negative must be rejected.
The valid examples lost from those groups set an empirical recall ceiling.
If there are no positive examples, recall is undefined and returned as null.

## Follow a conflict

1. Inspect the two source traces. Confirm the verdicts and that the intended
   rule was the same. Label noise and task drift can also produce conflicts.
2. Check the grader inputs. Omitting context the grader actually sees
   overstates the floor. Including a unique trace ID hides collisions.
3. Add a candidate observation, replay the scan, then test on unused
   trajectories. The switch example adds whether the switch was ever touched.
4. Review performance on both accepted violations and rejected valid actions.
   An empty conflict list only describes the supplied sample.

Use separate files for incompatible tasks. If continuous values are binned,
the result applies to the binned representation. Keep raw logs outside Git.

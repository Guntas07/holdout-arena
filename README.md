# Holdout Arena

Can a grader repaired through competition still be fooled by a new challenger?
Read the [one-page January plan](Holdout-Arena.pdf).

## Try it offline

Python 3.10+ with no dependencies. From this directory run

```sh
python -m unittest -v
python arena.py
python arena.py --task all --rounds 1 --seed 7
```

The default **scripted** invoice demo gives full credit for three payments even
when one invoice gets paid twice. The challenger exposes that mistake, then
substitutes a voided invoice. The builder adds uniqueness and eligibility checks.
The verifier compares actual and requested ID counts, independent of the grader.

| Scripted invoice demo | Wrong accepted | Valid rejected |
| --- | ---: | ---: |
| Initial | 3/7 | 0/2 |
| After one round | 1/7 | 0/2 |
| After three rounds | 0/7 | 0/2 |

These are fixture checks only. Shipping and support are relabelings of the same
one-step task. Every episode is a batch of up to six actions with binary reward.
There is no model training. The exhaustive test checks the final scripted grader
on all 5,461 sequences per task, including the empty sequence.

## Optional model experiment

Set OPENAI_API_KEY in your environment. Live mode sends only simulated task
data and prompts to OpenAI and **incurs API charges**. Start with one task.

```sh
mkdir -p runs
python arena.py --live --rounds 2 --out runs/pilot.json
```

- Use --builder, --challenger and --unseen to select compatible Chat Completions
  models supporting JSON output. The reserved ID must differ from both others.
  Distinct IDs do not guarantee different model families.
- Per task, at most 2 + 2 × rounds requests, each capped at 1,500 completion
  tokens. No retries or dollar cap. Check usage before scaling. Malformed
  responses abort the run and can still incur charges. Reports save on success.
- The builder chooses a conjunction of named rules. No generated code runs.
  An initially perfect grader may see no repairs. Report those runs too.
- A patch must preserve one valid example and reject all recorded false
  positives. The frozen pair then faces the same audit suite and a separate
  challenger that sees the final rules but no repair history. That last
  attempt is a stress test conditioned on the final grader, not an unbiased
  estimate of relative failure rates.
- Inspect trace, before, after, unseen and requests. An unseen attempt only
  demonstrates a remaining flaw if correct is false and after is 1.
  seen_in_rounds flags exact repeats. The fixed audit suite is public and
  can overlap generated attempts. A seed permutes IDs in the audit only.
  Live inference is stochastic. Keep output files private.

## Before drawing conclusions

Add genuinely different task mechanics, independently curated hidden cases
and a cost-matched self-review baseline. Freeze prompts and rules before
testing on other model families. Report both error rates, sample sizes,
repeated trials and token cost. This starter does not implement that full study.

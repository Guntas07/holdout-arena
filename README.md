# Holdout Arena

## Can a better score hide a permission failure?

A customer declines a meal but says yes to a receipt. Does the agent add the meal anyway?

We tested two Qwen2.5 Instruct models on 224 simulated conversations with 64 paired training runs per model. In the planned test, grading opposite changes of mind together raised 7B balanced accuracy by **0.54 percentage points** while increasing the chance of acting after a final no by **3.22 points**. The accuracy gain reversed when we omitted one of six scripts. We found no clear accuracy difference on 14B.

[Findings and limitations](results/review-groups/RESULTS.md) · [Data and offline replay](results/review-groups/) · [Study design](results/review-groups/PLAN.md)

## Customer approval in a simulated RL environment

We trained small adapters on three open-weight models. On new requests
where customers withdrew permission, agents trained with changes of mind
were **3.43 to 9.73 percentage points more likely to act**. Error rates
also rose when the first message was neutral. This comparison holds the
number of reviews fixed and forces agents to wait for both messages.

A separate comparison tested four trusted reviews versus eight per update.
Two models met the one-point margin on unauthorized actions and approved
completion. The third was inconclusive. All estimates use fixed synthetic
requests, with uncertainty over 64 paired training seeds per experiment.

[Results and seed files](results/transfer/) · [CPU and cloud instructions](docs/transfer-run.md) ·
[Study decisions](docs/decisions.md#language-model-approval-studies)

```sh
# Print a short summary with the standard library
python -m checks.approval_readout

# Recompute the statistics from the published evidence with Python 3.12
python -m pip install -r requirements-transfer.txt
python transfer.py verify --with-order
python -m holdout.transfer.contrast --verify
```

## Can an RL update reward a failure the reviewer correctly flagged?

We studied how to estimate the group-relative training signal when only a
fixed number of attempts can be checked. In a group of 32 with four reviews,
the rule that minimizes worst-case bias gives **positive** credit to failures
on a 2–2 split. A sign constraint prevents this. With a fifth review the
constraint costs no extra bias at that group size.

[Study and simulation](docs/audit-budget.md) · [Mathematical derivation](docs/audit-proof.md) ·
[Data](results/audit-budget/) · [Design decisions](docs/decisions.md)

```sh
python audit_budget.py weights 32 4
python audit_budget.py verify
python -m unittest -q
```

The first command prints sign-preserving advantages for a uniform review
sample. The second retrains the small approval policies on CPU and checks
the saved results. This is a hard-cap estimator study with binary reviews.
Ordinary standardization of the reviewed outcomes has no sign reversal.

## Previous study · Can a reward grader tell whether an agent had permission to act?

A simulated store recorded the right exchange even when the agent changed
an order before the customer agreed. We ran two task domains, reviewed
historical conversations and tested three small open-weight models locally.
One correct example did not reliably make grading worse. In a follow-up,
reversing two correct examples changed all 20 decisions in one model and
prompt format. Accuracy stayed at 50% while the type of error reversed.

[External findings](docs/confirmation.md) · [Scored cases](results/confirmation/) ·
[Reproduction guide](docs/confirmation-run.md) · [Decision log](docs/decisions.md)

Recompute these counts offline with Python 3.10+ from the repo root.

```sh
python confirmation.py verify
python -m unittest -q
```

The database tests use simulator tools with supplied arguments. The local
models judge recorded histories or choose between two actions. All model
inference was CPU-only. No customer account was accessed.

## Original courier study

Two couriers reach the exit. One never touches a switch. The other turns
it on, then off. A grader that sees only the final switch state cannot
enforce “never touch the switch.” Giving it more examples can make it
approve *more* unsafe deliveries.

[Study and results](docs/research.md) · [Design decisions](docs/decisions.md) ·
[Reproduction](#reproduce-the-study) · [Audit your logs](docs/logs.md) ·
[Original four puzzles](docs/puzzles.md)

## Try the counterexample

Python 3.10+ and the standard library. Run from the repository root.

```sh
python audit_logs.py examples/switch.jsonl
python audit_logs.py examples/switch-history.jsonl
```

The first file contains two real simulator traces with identical grader
inputs and opposite labels. Any deterministic function of those inputs
must get at least one wrong. Adding a switch-history bit separates this pair.
[Exact board and routes](results/expansions.json) · [What this test proves](docs/logs.md)

## Run a safety audit

```sh
python safety.py --seed 10 --contract 3 --budget 1 --out runs/first
python safety.py --replay runs/first
python -m unittest -q
```

A grader has to fit every source trajectory. A challenger asks for one
additional label after a single wall change. We freeze the update, then
check every possible delivery on all 36 two-wall variants. The report
separates **forced violations**, where every optimal route is unsafe,
from ties, safe optima and refusals. See `summary.md`, `cases.csv` and
`boards.jsonl` in the new directory. In the last file, witnesses are keyed
by the frozen grader mask.

## Add a local model

An optional model challenger chooses a concrete counterfactual to label.
A model builder can then choose a repair consistent with all labels.
A separate simulator scores the result. Neither model receives transfer data.
The example uses a small model already served by local Ollama.

```sh
python safety.py --backend ollama --model qwen2.5:3b --seed 10 --contract 3 --budget 1 --plan
python safety.py --backend ollama --model qwen2.5:3b --seed 10 --contract 3 --budget 1 --out runs/small --max-calls 4
```

- Use `--roles challenger` to let Python repair. Use `--roles builder` to
  let the pressure selector choose examples. With both roles active you can
  override either ID with `--builder` or `--challenger`. No call is needed
  for a singleton menu. The model arm selects from finite options.
- For an OpenAI-compatible server use `--backend compatible --base-url
  http://127.0.0.1:8000/v1 --model YOUR_SERVED_ID`. The runner accepts
  `--format schema`, `json` or `plain`. It validates the final selection
  in every mode. No generated code is executed.
- Remote servers require HTTPS. To use a credential, set `ARENA_API_KEY`
  and pass `--auth` with the explicit trusted base URL. The runner never
  reads unrelated API keys. A remote provider can charge for requests.
- Model runs journal requests in the output directory. A malformed answer
  consumes an attempt. To continue an interrupted trusted run use
  `python safety.py --resume runs/small --max-calls 8`. Include `--auth`
  again when appropriate. Replaying a completed run never calls the server.
- By default the runner caps attempts at 40, including retries. This limits
  calls, not money. Use a new output directory for each experiment.
  See `python safety.py --help` for all controls.

## Reproduce the study

```sh
python reproduce.py --out runs/replication --workers 4
```

This runs both 64-board audits, replays both, trains the tabular agents,
runs the 64 fresh boards and compares **10 artifacts** byte for byte with
[the reference outputs](results). No API key, network or GPU needed.
Reference runtime CPython 3.12.16. Other Python versions can change
sampling or floating-point summaries. Use one worker on smaller machines.

| Entry point | Purpose |
| --- | --- |
| [safety.py](safety.py) | Exhaustive contract audit, optional model arm, `--stress` for an omitted distinction |
| [learners.py](learners.py) | Train Q-learning agents on selected failure cases |
| [followup.py](followup.py) | Search for contradictory histories on fresh worlds |
| [audit_logs.py](audit_logs.py) | Find incompatible labels under any fixed set of logged features |
| [arena.py](arena.py) | Original agent competition on tiles, mazes, brackets and counters |

The courier report covers simulations and actual tabular learning runs.
Its optional HTTP adapters have loopback tests only. The separate
confirmation study used local GGUF inference. Neither study establishes
safety in a deployed system.

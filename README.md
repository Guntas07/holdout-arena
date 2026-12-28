# Holdout Arena

**When can a correct label make an RL reward grader less safe?**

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

The report contains simulated environments and actual tabular learning runs.
Language-model adapters have loopback integration tests only. There are no
live language-model results or guarantees about deployed systems.

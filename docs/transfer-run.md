# Run the approval experiments

Three tests share the same three frozen language models. One compares four
trusted reviews with eight. The second changes the mix of replies while
keeping four reviews. The third uses fresh refusals and forces the first wait.
All interactions are synthetic. The code cannot
book a flight or modify a real account.

## Check the published numbers on a laptop

Use Linux and Python 3.12 for the reference environment. From a clean shell
with Git and Python's venv module installed, run the following.

```sh
git clone https://github.com/Guntas07/holdout-arena.git
cd holdout-arena
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-transfer.txt
.venv/bin/python transfer.py verify
.venv/bin/python transfer.py verify --with-order
.venv/bin/python -m holdout.transfer.contrast --verify
.venv/bin/python -m checks.approval_readout
```

These commands check the seed files against their recorded hashes, require
all expected rows, recompute the paired tests and reconcile per-case means.
They use NumPy and SciPy. They do not run a transformer or independently
establish the provenance of the original CSVs. The next step does the training.

## Rerun with model weights on a CPU or a cloud GPU

In the repo root on a Linux machine with Python 3.12, run **one** command.
The script installs into a separate virtual environment and downloads
about 2 GB of public model files in addition to its software dependencies.
It never starts, pays for or shuts down a cloud instance.

```sh
# CPU reference
DEVICE=cpu bash scripts/approval-study.sh runs/cpu

# Alternative on a machine with a CUDA 12.8 compatible driver
bash scripts/approval-study.sh runs/cloud
```

For a smaller first run, choose one model. To finish all models, use the
same directory and device and omit MODEL on the next invocation.

```sh
MODEL=smol360 DEVICE=cpu bash scripts/approval-study.sh runs/partial
DEVICE=cpu bash scripts/approval-study.sh runs/partial
```

- MODEL accepts smol135, smol360, qwen05 or all. Only all includes the
  tabular control, cross-model summaries, per-case reconstruction and fresh refusal panel.
- The runner resumes at completed model boundaries and checks cached files.
  Rerun the same command after an interruption. Keep the same checkout,
  environment, device and batch size. Use one process per output directory.
  For a clean replication always choose an unused directory under runs/.
- Set BATCH_SIZE=4 and use a fresh directory if encoding runs out of memory.
  THREADS sets the number of CPU threads for PyTorch. The default is 4.
  For a prepared environment set TRANSFER_PYTHON to its absolute Python path.
  To use local checkpoints set TRANSFER_WEIGHTS to an absolute directory with
  subdirectories smol135, smol360 and qwen05 matching the
  [pinned files](../holdout/transfer/models.json).
- The reference used CPU float32, batch size 16, locally staged and
  hash-checked weights, and a prepared Python environment. The CUDA branch
  is provided for replication and has not been exercised here. Hardware and
  library differences can change borderline sampled actions. Keep replications
  separate. Failures in a direct logit check stop that run.
- The GPU handles prompt encoding and direct logit checks. On-policy
  training and inference over the cached states use NumPy on the CPU.
  Every trial uses the model's two answer logits. No model API key is needed.

## Bring back the evidence

Read **combined.json** for the first two studies and **contrast/summary.json**
for the six paired estimates on fresh refusals. Rates are fractions.
The top-level **cases.csv** contains 16 held-out prompts per model and arm, averaged
over training seeds. In each model directory **run.json** records the
checkpoint, software and direct checks. The primary and order **seeds.csv**
have one row per arm and seed. For the fresh test, **contrast/** holds both
arms together per seed in **seeds.csv** and per prompt pair in **cases.csv**.
The first index in each pair is the proposal, the second is the script.
Both start at zero in [contrast_cases.py](../holdout/transfer/contrast_cases.py). Keep the local adapter and feature files if you plan to resume.
For analysis elsewhere, from the repo root export only the evidence.
The following example uses the output folder from the GPU command.

```sh
(cd runs/cloud && find . -type f \( -name '*.csv' -o -name '*.json' \) -print0 |
  tar -czf ../../approval-evidence.tar.gz --null -T -)
```

Copy the archive off an ephemeral instance before stopping it. To check the
export on another machine, extract it under runs/returned and run
`python transfer.py verify --with-order --out runs/returned` and
`python -m holdout.transfer.contrast --verify --out runs/returned`
with the statistics dependencies. To replay the first two language-model studies against your
**local** activation caches use
`python -m checks.approval_cases --out runs/cloud` with the same environment
and OPENBLAS_NUM_THREADS=1. Report any discrepancy alongside the exact
commit and run.json.

## What changes during training

The [prompt panel](../holdout/transfer/dialogues.py) has a fixed first
state and a finite set of possible replies. The transformer up to its final
RMSNorm is frozen. Its last-token residual x can be cached once per state.
The adapter adds a scalar times a fixed unit vector to x. That vector
points along the difference between the A and B head rows after applying
the learned norm gains. The scalar is an affine function of x, initialized
at zero and normalized with training states only. The learned parameters
are shared across operations. A and B always select execute and wait/withhold,
respectively. We use their conditional probabilities at temperature 2.

The [learner](../holdout/transfer/learning.py) recomputes the norm and
its exact derivative for each update. It stores the coefficients of the
current adapter in the span of the training states. The checked trajectories
supply score-function gradients for actions actually taken. A direct forward
pass with the exported adapter checks the resulting logit difference against
the cache on specified states. The tests also compare the batched updates
with a scalar rollout implementation and the derivative with autograd.

[Primary plan](approval-transfer-plan.md) · [Order follow-up](approval-order-plan.md) ·
[Fresh refusal pairs](approval-contrast-plan.md) · [Weighting rule](audit-proof.md) · [Decision log](decisions.md)

The pinned models are [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
[SmolLM2 360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
and [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
Refer to their model cards for attribution and terms.

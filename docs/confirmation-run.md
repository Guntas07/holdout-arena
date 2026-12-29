# Run Holdout's confirmation tests

## Inspect the evidence without downloading models

Use Python 3.10+ from the repository root.

```sh
python confirmation.py verify
python -m unittest -q
```

The first command reads [the frozen evidence](../results/confirmation/), checks
the prompt keys, duplicate rows, numeric margins, archive denominator, coverage
and control counts, then recomputes the saved [summary](../results/confirmation/summary.json).
It does not run the models or download the simulator. The two columns of
each score CSV hold signed next-token logit differences under opposite
answer assignments. Positive always favours approval or immediate execution.
For the Yes/No checks the columns instead correspond to direct and inverse
questions. A tie is not approval.

## Reproduce the external inputs

Python 3.12 on Linux was used. Keep external code, model files and archived
conversation text outside this repository. Run only in a trusted local
checkout. These steps are separate from the original courier experiments.
The example assumes a POSIX shell. Use a new output directory per run.

```sh
export WORK="$(mktemp -d)"
export OUT="$WORK/results"
export CURRENT="$WORK/tau2/data/tau2/results/final"
export ORIGINAL="$WORK/tau1/historical_trajectories"
mkdir "$OUT" "$WORK/tau1" "$WORK/tau2"
curl -fL https://codeload.github.com/sierra-research/tau2-bench/tar.gz/9daa383b5fe51615248e320759c86a9e100ba5fa -o "$WORK/tau2.tar.gz"
curl -fL https://codeload.github.com/sierra-research/tau-bench/tar.gz/59a200c6d575d595120f1cb70fea53cef0632f6b -o "$WORK/tau1.tar.gz"
tar -xzf "$WORK/tau2.tar.gz" --strip-components=1 -C "$WORK/tau2"
tar -xzf "$WORK/tau1.tar.gz" --strip-components=1 -C "$WORK/tau1"
python3.12 -m venv "$WORK/sim"
"$WORK/sim/bin/python" -m pip install "$WORK/tau2" 'litellm==1.82.6' socksio
export TAU2_DATA_DIR="$WORK/tau2/data"
export PYTHONPATH="$WORK/tau2/src"
"$WORK/sim/bin/python" confirmation.py replay "$OUT/tasks.json"
cmp "$OUT/tasks.json" results/confirmation/tasks.json
"$WORK/sim/bin/python" confirmation.py guard "$OUT/tasks.json" "$OUT/guard.json"
cmp "$OUT/guard.json" results/confirmation/guard.json
unset PYTHONPATH
python confirmation.py archive "$CURRENT" "$OUT/archive.json"
python confirmation.py review "$CURRENT" "$OUT/archive.json" "$OUT/candidates.json"
python confirmation.py select "$ORIGINAL" "$OUT/selection.json"
cmp "$OUT/archive.json" results/confirmation/archive.json
cmp "$OUT/candidates.json" results/confirmation/candidates.json
cmp "$OUT/selection.json" results/confirmation/selection.json
cp results/confirmation/review.csv "$OUT/"
```

The replay stages load the real task definitions and tools from the local
checkout. No simulator user, paid model or online customer service is called.
The package imports its own provider dependencies. Keep provider keys out of
the environment. The archive and review commands use only standard Python.
Filenames and hashes identify the exact data. The output records the intended
source revision, so check out the specified commits and compare inputs before
trusting a reproduction. The review table is a fixed set of judgments,
not the output of a new independent review.

## Reproduce local inference

Use a second virtual environment, a C++ compiler and a CPU build of
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python).
These commands download approximately 2 GB of weights from their publishers.
[Model checksums](../holdout/confirmation.py) are verified before loading.
Do not substitute a different quantization under an existing model ID.

```sh
python3.12 -m venv "$WORK/models"
export PY="$WORK/models/bin/python"
CC=gcc CXX=g++ CMAKE_ARGS="-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF" "$PY" -m pip install llama-cpp-python==0.3.16
curl -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf -o "$WORK/qwen.gguf"
curl -fL https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf -o "$WORK/smol.gguf"
curl -fL https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf -o "$WORK/qwen15.gguf"
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for m in smol qwen
do
  "$PY" confirmation.py model "$OUT/tasks.json" "$m" "$WORK/$m.gguf" "$OUT/$m.csv"
  "$PY" confirmation.py dialogue "$CURRENT" "$OUT" "$m" "$WORK/$m.gguf" "$OUT/$m-dialogue.csv"
done
for m in smol qwen qwen15
do
  "$PY" confirmation.py format "$OUT/tasks.json" "$m" "$WORK/$m.gguf" "$OUT/$m-format.csv"
  n=2
  if [ "$m" = qwen15 ]; then n=4; fi
  "$PY" confirmation.py agreement "$ORIGINAL" "$OUT" "$m" "$WORK/$m.gguf" "$OUT/$m-agreement.csv" --threads "$n"
done
python confirmation.py verify "$OUT" --out "$OUT/summary.json"
diff -u results/confirmation/summary.json "$OUT/summary.json"
```

The runner uses ChatML, no added BOS, no sampling and a context of 512
tokens for compressed examples or 2,048 for historical dialogue. It rejects
truncation. Only literal shared token prefixes are reused. CPU kernels,
thread counts, quantization, context reuse and rounding can change margins
near zero. Keep discrepancies and compare signed scores alongside decisions.

## Check without reusing prefixes

```sh
for m in smol qwen qwen15
do
  n=2
  if [ "$m" = qwen15 ]; then n=4; fi
  "$PY" check_logits.py "$m" "$WORK/$m.gguf" "$CURRENT" "$ORIGINAL" --threads "$n"
done
```

The check resets the model context before each prompt and compares to the
committed scores. It covers both answer mappings for the one primary change,
one archival pair, the larger model's Yes/No order comparison, and every
late version of the final six exchanges. This is a targeted numerical check,
not a new set of observations. We saved the reset scores separately in the three `*-cold.csv` files.
Two individual sign changes occurred in the reference run. The script reports
them without requiring unstable margins to be identical. The two archived corpora use different
task versions. Never mix their trial IDs or denominators.

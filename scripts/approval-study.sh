#!/usr/bin/env bash
# Run inside a Linux CPU or CUDA machine you already control.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 || -z "$1" ]]; then
  echo "Usage: DEVICE=cuda bash scripts/approval-study.sh runs/new-study" >&2
  exit 2
fi
out="$1"
device="${DEVICE:-cuda}"
model="${MODEL:-all}"
case "$device" in
  cpu) index="cpu" ;;
  cuda) index="cu128" ;;
  *) echo "DEVICE must be cpu or cuda" >&2; exit 2 ;;
esac
case "$model" in
  all|smol135|smol360|qwen05) ;;
  *) echo "MODEL must be all, smol135, smol360 or qwen05" >&2; exit 2 ;;
esac
if [[ -n "${TRANSFER_PYTHON:-}" ]]; then
  py="$TRANSFER_PYTHON"
else
  venv=".venv-transfer-$index"
  if [[ ! -x "$venv/bin/python" ]]; then
    "${PYTHON:-python3.12}" -m venv "$venv"
  fi
  py="$venv/bin/python"
  "$py" -m pip install 'torch==2.8.0' --index-url "https://download.pytorch.org/whl/$index"
  "$py" -m pip install -r requirements-models.txt
fi
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}"
"$py" - "$device" <<'PY'
import sys
import torch
if sys.argv[1]=="cuda" and not torch.cuda.is_available():
    raise SystemExit("No CUDA device. Check the driver or set DEVICE=cpu.")
print("Using",torch.cuda.get_device_name(0) if sys.argv[1]=="cuda" else "CPU")
PY
opts=()
if [[ -n "${TRANSFER_WEIGHTS:-}" ]]; then
  opts+=(--weights "$TRANSFER_WEIGHTS")
fi
"$py" transfer.py run --device "$device" --model "$model" --out "$out" \
  --with-order --resume --threads "${THREADS:-4}" --batch-size "${BATCH_SIZE:-16}" "${opts[@]}"
if [[ "$model" == "all" ]]; then
  "$py" -m checks.approval_cases --out "$out"
  "$py" transfer.py verify --with-order --out "$out"
  "$py" -m holdout.transfer.contrast --device "$device" --out "$out" \
    --threads "${THREADS:-4}" --batch-size "${BATCH_SIZE:-16}" "${opts[@]}"
  "$py" -m holdout.transfer.contrast --verify --out "$out"
  echo "Finished. Read $out/combined.json, $out/cases.csv and $out/contrast/summary.json"
fi

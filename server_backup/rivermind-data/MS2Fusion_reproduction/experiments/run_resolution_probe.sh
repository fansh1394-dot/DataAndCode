#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root/extension:$root/deps"
export LD_LIBRARY_PATH="$root/cuda121/lib:/opt/conda/envs/rivermind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::FutureWarning
out="$root/resolution_probe_60e"
test ! -e "$out"
available="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ ! "$available" =~ ^[0-9]+$ ]] || (( available < 12000 )); then
  echo "Not started: requires 12000 MiB free; available=${available} MiB. No other processes were touched." >&2
  exit 3
fi
mkdir "$out"
for size in 640 960; do
  /opt/conda/envs/rivermind/bin/python -B "$root/experiments/evaluate_sizes.py" \
    --root "$root" --data-root "$root/data_clean" --dataset M3FD --split val \
    --weights "$root/runs/M3FD/stock_seed3407_clean_60e_b2/weights/best.pt" \
    --img-size "$size" --batch-size 1 --export-details --output "$out/eval_${size}.json"
done
echo "RESOLUTION_PROBE_COMPLETE"

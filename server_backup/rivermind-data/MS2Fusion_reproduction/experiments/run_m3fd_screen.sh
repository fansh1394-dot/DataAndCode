#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ! "$1" =~ ^[1-9][0-9]*$ || ! "$2" =~ ^[1-9][0-9]*$ || ! "$3" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: $0 EPOCHS BATCH_SIZE SEED" >&2
  exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
epochs="$1"
batch="$2"
seed="$3"
export MS2_DATA_ROOT="$root/data_clean"
export MS2_RUN_SUFFIX="clean_${epochs}e_b${batch}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::FutureWarning
export PYTHONPATH="$root/extension:$root/deps"
export LD_LIBRARY_PATH="$root/cuda121/lib:/opt/conda/envs/rivermind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
audit_hash=5426f4c2ed06e86b3b1c36b13853a98093ebf646575d924c2efd86a95d713c71
printf '%s  %s\n' "$audit_hash" "$MS2_DATA_ROOT/M3FD/manifest.jsonl" | sha256sum --check
mkdir -p "$root/logs"
for mode in stock center spatial match; do
  name="${mode}_seed${seed}_${MS2_RUN_SUFFIX}"
  if [[ -e "$root/runs/M3FD/$name" || -e "$root/logs/$name.log" ]]; then
    echo "Run or log already exists: $name" >&2
    exit 2
  fi
done

for mode in stock center spatial match; do
  name="${mode}_seed${seed}_${MS2_RUN_SUFFIX}"
  run="$root/runs/M3FD/$name"
  available="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ ! "$available" =~ ^[0-9]+$ ]] || (( available < 12000 )); then
    echo "Stopping before $name: less than 12000 MiB of available VRAM ($available MiB)." >&2
    exit 1
  fi
  printf '%s Starting %s (available VRAM: %s MiB)\n' "$(date -Iseconds)" "$name" "$available"
  bash "$root/experiments/run_experiment.sh" M3FD "$mode" "$epochs" "$batch" "$seed" >"$root/logs/$name.log" 2>&1
  for dx in 0 8; do
    /opt/conda/envs/rivermind/bin/python -B "$root/experiments/evaluate_sizes.py" \
      --root "$root" --data-root "$MS2_DATA_ROOT" --dataset M3FD --split val \
      --weights "$run/weights/best.pt" --output "$run/coco_val_dx${dx}.json" \
      --ir-shift "$dx" 0 >>"$root/logs/$name.log" 2>&1
  done
  printf '%s Completed %s\n' "$(date -Iseconds)" "$name"
done

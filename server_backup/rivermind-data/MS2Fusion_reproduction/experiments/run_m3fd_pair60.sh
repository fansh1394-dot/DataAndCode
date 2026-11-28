#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export MS2_DATA_ROOT="$root/data_clean"
export MS2_RUN_SUFFIX=clean_60e_b2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::FutureWarning
export PYTHONPATH="$root/extension:$root/deps"
export LD_LIBRARY_PATH="$root/cuda121/lib:/opt/conda/envs/rivermind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python=/opt/conda/envs/rivermind/bin/python
state_dir="$root/provenance/m3fd_pair60_seed3407"
test ! -e "$state_dir"
for mode in stock match; do
  name="${mode}_seed3407_${MS2_RUN_SUFFIX}"
  if [[ -e "$root/runs/M3FD/$name" || -e "$root/logs/$name.log" ]]; then
    echo "Refusing to overwrite existing run or log: $name" >&2
    exit 2
  fi
done
test -f "$root/analysis_10e/summary/error_summary.json"
grep -q '^ANALYSIS_COMPLETE ' "$root/logs/error_analysis_10e.log"
printf '%s  %s\n' 5426f4c2ed06e86b3b1c36b13853a98093ebf646575d924c2efd86a95d713c71 "$MS2_DATA_ROOT/M3FD/manifest.jsonl" | sha256sum --check
printf '%s  %s\n' 84f0a2d6945dfd65d64b0595ea7b912f6addac32dd23fe77bc3fa6d3c1385f16 "$root/weights/yolov5l.pt" | sha256sum --check
mkdir -p "$state_dir" "$root/logs"
stage=preflight
trap 'result=$?; printf "%s stage=%s exit=%s\n" "$(date -Iseconds)" "$stage" "$result" >"$state_dir/status.txt"' EXIT
cp "$root/experiments/run_experiment.sh" "$root/experiments/run_m3fd_pair60.sh" "$root/experiments/evaluate_sizes.py" "$state_dir/"
cp "$root/source/RGB-T OD/data/hyp.scratch.yaml" "$root/data_clean/M3FD/m3fd_val.yaml" "$root/data_clean/M3FD/audit.json" "$root/source/UPSTREAM_COMMIT" "$state_dir/"
find "$root/source/RGB-T OD" -type f \( -name '*.py' -o -name '*.yaml' \) -print0 | sort -z | xargs -0 sha256sum >"$state_dir/source_sha256.txt"
"$python" -B - <<'PY' >"$state_dir/environment.json"
import json, platform, torch
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "epochs": 60, "batch": 2, "seed": 3407, "input_size": 640,
    "initialization": "Ultralytics YOLOv5 v6.0 yolov5l.pt; same upstream double-stream loading",
    "resume": False, "best_selection": "upstream validation AP50", "evaluation": "best.pt and last.pt; clean validation only",
    "modes": ["stock", "match"], "test_set_used": False}, indent=2))
PY
for mode in stock match; do
  name="${mode}_seed3407_${MS2_RUN_SUFFIX}"
  run="$root/runs/M3FD/$name"
  available="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ ! "$available" =~ ^[0-9]+$ ]] || (( available < 12000 )); then
    echo "Stopping before $name: insufficient available VRAM ($available MiB)." >&2
    exit 1
  fi
  stage="training_$mode"
  printf '%s stage=%s\n' "$(date -Iseconds)" "$stage" >"$state_dir/status.txt"
  printf '%s Starting %s\n' "$(date -Iseconds)" "$name"
  bash "$root/experiments/run_experiment.sh" M3FD "$mode" 60 2 3407 >"$root/logs/$name.log" 2>&1
  stage="evaluating_$mode"
  printf '%s stage=%s\n' "$(date -Iseconds)" "$stage" >"$state_dir/status.txt"
  for checkpoint in best last; do
    "$python" -B "$root/experiments/evaluate_sizes.py" --root "$root" --data-root "$MS2_DATA_ROOT" \
      --dataset M3FD --split val --weights "$run/weights/$checkpoint.pt" \
      --output "$run/coco_val_${checkpoint}.json" --export-details >>"$root/logs/$name.log" 2>&1
  done
  printf '%s Completed %s\n' "$(date -Iseconds)" "$name"
done
stage=complete

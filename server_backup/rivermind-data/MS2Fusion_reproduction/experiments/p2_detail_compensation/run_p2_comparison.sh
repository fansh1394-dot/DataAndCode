#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$root/experiments/p2_detail_compensation"
state="$root/provenance/p2_detail_seed3407_clean_60e_b2"
source_dir="$root/source/RGB-T OD"
python=/opt/conda/envs/rivermind/bin/python
data="$root/data_clean/M3FD/m3fd_val.yaml"
manifest="$root/data_clean/M3FD/manifest.jsonl"
initial="$root/weights/yolov5l.pt"
baseline="$root/runs/M3FD/stock_seed3407_clean_60e_b2"
run_suffix=clean_60e_b2
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/extension:$root/deps:$source_dir:$work"
export LD_LIBRARY_PATH="$root/cuda121/lib:/opt/conda/envs/rivermind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$root/deps/bin:$root/cuda121/bin:/opt/conda/envs/rivermind/bin:$PATH"

test "$(cat "$root/source/UPSTREAM_COMMIT")" = "1c4225b8d4804736184be512e7dd006e641ff988"
test -f "$baseline/weights/best.pt" -a -f "$baseline/results.csv" -a -f "$baseline/opt.yaml"
test -f "$work/p2_detail_compensation.py" -a -f "$work/prepare_p2_variants.py" -a -f "$work/smoke_test_p2.py"
printf '%s  %s\n' 5426f4c2ed06e86b3b1c36b13853a98093ebf646575d924c2efd86a95d713c71 "$manifest" | sha256sum --check
printf '%s  %s\n' 84f0a2d6945dfd65d64b0595ea7b912f6addac32dd23fe77bc3fa6d3c1385f16 "$initial" | sha256sum --check
"$python" -B - "$baseline" <<'PY'
import csv, sys, yaml
from pathlib import Path
p = Path(sys.argv[1])
opt = yaml.safe_load((p / 'opt.yaml').read_text())
rows = list(csv.DictReader((p / 'results.csv').open()))
assert opt['epochs'] == 60 and opt['batch_size'] == 2 and opt['img_size'] == [640, 640]
assert opt['data'].endswith('/data_clean/M3FD/m3fd_val.yaml') and not opt['resume']
assert len(rows) == 60
print('Verified stock comparison: 60 epochs, batch 2, 640, matching clean M3FD split.')
PY
for mode in fixed gate; do
  name="p2${mode}_seed3407_${run_suffix}"
  test ! -e "$root/runs/M3FD/$name"
  test ! -e "$root/logs/$name.log"
done
test ! -e "$state"
mkdir -p "$state" "$root/logs"
exec 9>"$state/lock"
flock -n 9 || { echo "Another P2 comparison process holds the lock." >&2; exit 2; }

stage=waiting_gpu
trap 'result=$?; printf "%s stage=%s exit=%s\\n" "$(date -Iseconds)" "$stage" "$result" >>"$state/status.txt"' EXIT
printf '%s stage=waiting_gpu\n' "$(date -Iseconds)" >"$state/status.txt"
stable=0
while (( stable < 5 )); do
  read -r free util < <(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  if [[ "$free" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] && (( free >= 21000 && util <= 5 )); then
    ((stable+=1))
  else
    stable=0
  fi
  printf '%s stage=waiting_gpu free_mib=%s utilization=%s stable_checks=%s/5\n' \
    "$(date -Iseconds)" "${free:-unknown}" "${util:-unknown}" "$stable" >>"$state/status.txt"
  if (( stable < 5 )); then sleep 60; fi
done

stage=install
printf '%s stage=%s\n' "$(date -Iseconds)" "$stage" >>"$state/status.txt"
"$python" -B "$work/prepare_p2_variants.py" --root "$root" --module "$work/p2_detail_compensation.py"
"$python" -B "$work/smoke_test_p2.py" --root "$root" --experiment-dir "$work" \
  >"$state/smoke_test.log" 2>&1
printf '%s stage=smoke_passed\n' "$(date -Iseconds)" >>"$state/status.txt"

find "$source_dir" -type f \( -name '*.py' -o -name '*.yaml' \) -print0 | sort -z | xargs -0 sha256sum >"$state/source_sha256.txt"
cp "$work/run_p2_comparison.sh" "$work/prepare_p2_variants.py" \
  "$work/p2_detail_compensation.py" "$work/smoke_test_p2.py" "$state/"
cp "$data" "$manifest" "$root/data_clean/M3FD/audit.json" \
  "$source_dir/data/hyp.scratch.yaml" "$root/source/UPSTREAM_COMMIT" "$state/"
"$python" -B - "$state/environment.json" <<'PY'
import json, platform, sys, torch
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"python": platform.python_version(), "torch": torch.__version__,
    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "epochs": 60, "batch": 2,
    "seed": 3407, "input_size": 640, "initialization": "same YOLOv5l v6.0 checkpoint and upstream RGB-to-IR key mapping",
    "resume": False, "best_selection": "upstream validation AP50", "evaluation": ["best", "last"],
    "modes": ["P2 fixed mean", "P2 spatial modality gate"], "baseline": "existing stock seed3407 clean 60e batch2",
    "manifest_sha256": "5426f4c2ed06e86b3b1c36b13853a98093ebf646575d924c2efd86a95d713c71"}, indent=2))
PY

for mode in fixed gate; do
  name="p2${mode}_seed3407_${run_suffix}"
  run="$root/runs/M3FD/$name"
  available="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ ! "$available" =~ ^[0-9]+$ ]] || (( available < 12000 )); then
    echo "Stopping before $name: insufficient available VRAM ($available MiB)." >&2
    exit 1
  fi
  stage="training_$mode"
  printf '%s stage=%s\n' "$(date -Iseconds)" "$stage" >>"$state/status.txt"
  "$python" -B "$source_dir/train.py" --weights "$initial" \
    --cfg "$source_dir/models/p2_variants/m3fd_p2_${mode}.yaml" --data "$data" \
    --hyp "$source_dir/data/hyp.scratch.yaml" --epochs 60 --batch-size 2 \
    --img-size 640 640 --device 0 --workers 8 --project "$root/runs/M3FD" \
    --name "$name" >"$root/logs/$name.log" 2>&1
  for checkpoint in best last; do
    stage="evaluating_${mode}_${checkpoint}"
    printf '%s stage=%s\n' "$(date -Iseconds)" "$stage" >>"$state/status.txt"
    "$python" -B "$root/experiments/evaluate_sizes.py" --root "$root" --data-root "$root/data_clean" \
      --dataset M3FD --split val --weights "$run/weights/$checkpoint.pt" \
      --output "$run/coco_val_${checkpoint}.json" --export-details >>"$root/logs/$name.log" 2>&1
  done
done
printf '%s stage=complete exit=0\n' "$(date -Iseconds)" >>"$state/status.txt"

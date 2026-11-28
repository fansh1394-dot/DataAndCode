#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 NO_ALBUMENTATIONS_UPDATE=1
python=/opt/conda/envs/rivermind/bin/python
mkdir -p logs .runtime
exec 9>.runtime/baseline.lock
flock -n 9
state() {
    printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" > .runtime/baseline-status.tmp
    mv -- .runtime/baseline-status.tmp baseline-status.tsv
}
trap 'state failed "line-$LINENO exit-$?"' ERR
state waiting_data DroneVehicle
while [[ ! -s data/dronevehicle/audit.json ]]; do
    if ! pgrep -f '^/opt/conda/envs/rivermind/bin/python -u prepare_data.py$' >/dev/null; then
        state failed data_preparation
        exit 2
    fi
    sleep 20 9>&-
done
"$python" - <<'PY'
from pathlib import Path
import json
p=Path('data/dronevehicle')
a=json.loads((p/'audit.json').read_text())
expected={'train':17990,'val':1469,'test':8980}
for split, count in expected.items():
    assert a[split]['pairs']==count
    for view in ['visible','infrared']:
        for group,extension in [('images','png'),('labels','txt')]:
            assert len(list((p/view/group/split).glob(f'*.{extension}')))==count
PY
wait_gpu() {
    local operation="$1" memory utilization used
    state waiting_gpu "$operation"
    while true; do
        if read -r memory utilization <<< "$(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr ',' ' ')"; then
            used="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)"
            if [[ "$memory" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ && -z "$used" ]] && ((memory <= 1024 && utilization <= 5)); then
                return
            fi
        fi
        sleep 60 9>&-
    done
}
for dataset in kaist dronevehicle; do
    for mode in rgb tir dual; do
        unit="$dataset-$mode-seed27"
        if [[ -s "runs/$unit/weights/best.pt" && -f "logs/$unit.done" ]]; then
            continue
        fi
        wait_gpu "$unit"
        state training "$unit"
        "$python" -u train_baseline.py "$dataset" "$mode" --device 0 --epochs 150 --batch 16 --resume > "logs/$unit.log" 2>&1
        test -s "runs/$unit/weights/best.pt"
        touch "logs/$unit.done"
    done
    if [[ ! -s "results/$dataset-seed27/metrics.json" ]]; then
        wait_gpu "$dataset-export-and-evaluation"
        state evaluating "$dataset"
        "$python" -u evaluate_baselines.py "$dataset" > "logs/$dataset-evaluation.log" 2>&1
    fi
done
state complete baseline-and-prediction-fusion

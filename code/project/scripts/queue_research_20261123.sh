#!/usr/bin/env bash
# 2026-11-23 研究主线串行链：M0 -> ReliableFusion -> ScaleAssign/M0 多种子 -> 路由 -> test 汇总。
set -u

PROJ=/3250410011/root/rivermind-fs/DataAndCode/code/project
PY=/opt/conda/envs/rivermind/bin/python
DATA=/root/rivermind-fs/mendeley_split/data.yaml
RUN=/3250410011/root/rivermind-fs/DataAndCode/experiments/serial_20261123
LOG="$RUN/logs"
EVAL="$RUN/eval"
mkdir -p "$LOG" "$EVAL"
cd "$PROJ" || exit 1
export MM_PROJ="$PROJ"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/chain.log"; }

run_pids_for_name() {
    local want="$1"
    local p cmd
    for p in /proc/[0-9]*; do
        [ -r "$p/cmdline" ] || continue
        cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null || true)
        case "$cmd" in
            *train_v26.py*"--name $want"*) echo "${p##*/}" ;;
        esac
    done
}

wait_for_name() {
    local want="$1"
    while :; do
        local pids
        pids=$(run_pids_for_name "$want" | tr '\n' ' ')
        [ -z "${pids// /}" ] && return 0
        log "等待已有训练 $want（PID $pids）"
        sleep 60
    done
}

last_epoch() {
    local csv="$1"
    [ -f "$csv" ] || { echo -1; return; }
    tail -n +2 "$csv" | tail -1 | cut -d, -f1
}

complete_run() {
    local name="$1" epochs="$2"
    local best="$PROJ/YOLO26/ResTest/$name/weights/best.pt"
    local csv="$PROJ/YOLO26/ResTest/$name/results.csv"
    local ep
    [ -s "$best" ] || return 1
    ep=$(last_epoch "$csv")
    # YOLO results.csv uses zero-based epoch indices: n epochs end at n-1.
    awk -v e="${ep:-0}" -v n="$epochs" 'BEGIN { exit !(e+0 >= n-1) }'
}

run_train() {
    local name="$1" config="$2" epochs="$3" seed="$4" extra="${5:-}"
    wait_for_name "$name"
    if complete_run "$name" "$epochs"; then
        log "跳过已完成：$name（达到 ${epochs}e）"
        return 0
    fi
    log "开始训练：$name（${epochs}e, seed=${seed}）"
    local resume_opt=""
    local last="$PROJ/YOLO26/ResTest/$name/weights/last.pt"
    local csv="$PROJ/YOLO26/ResTest/$name/results.csv"
    if [ -s "$last" ] && [ -s "$csv" ] && [ "$(tail -n +2 "$csv" | tail -1)" != "" ]; then
        resume_opt="--resume"
        log "发现有效 checkpoint，续训：$name"
    fi
    # shellcheck disable=SC2086
    "$PY" -u train_v26.py \
        --config "$config" \
        --label-from dual \
        --data "$DATA" \
        --name "$name" \
        --seed "$seed" \
        --epochs "$epochs" \
        --patience 30 \
        --batch 16 \
        --workers 4 \
        --amp false \
        $resume_opt $extra 2>&1 | tee -a "$LOG/$name.log"
    local rc=${PIPESTATUS[0]}
    log "训练结束：$name rc=$rc"
    return "$rc"
}

eval_one() {
    local name="$1" weight="$2" split="$3" tag="$4" shift="${5:-}"
    local out="$EVAL/$tag.json"
    [ -s "$out" ] && return 0
    [ -s "$weight" ] || { log "缺少权重，跳过评测：$weight"; return 1; }
    log "开始评测：$tag"
    local shift_arg=()
    [ -n "$shift" ] && shift_arg=(--ir-shift "$shift")
    # shellcheck disable=SC2086
    "$PY" -u scripts/eval_split.py \
        --weights "$weight" \
        --data "$DATA" \
        --split "$split" \
        --labels-mode dual \
        --imgsz 640 \
        --batch 16 \
        --workers 4 \
        --device 0 \
        --tag "$tag" \
        --out "$out" \
        "${shift_arg[@]}" 2>&1 | tee "$LOG/eval_$tag.log"
    local rc=${PIPESTATUS[0]}
    log "评测结束：$tag rc=$rc"
    return "$rc"
}

log "=== 串行研究链启动 ==="

# 当前 M0 由外部入口启动，本链只等待，不重复拉起。
wait_for_name M0_fair_b16_s0
if ! complete_run M0_fair_b16_s0 150; then
    log "错误：M0_fair_b16_s0 进程结束但未形成完整 150e 结果"
    exit 20
fi
log "M0_fair_b16_s0 已完成，进入 ReliableFusion。"

# ReliableFusion 训练前冒烟：CPU 构建 + 前向，避免占用训练 GPU。
log "ReliableFusion 冒烟开始"
if ! CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 "$PY" -u - <<'PY'
import torch
from ultralytics.nn.tasks import DetectionModel

cfg = 'ultralytics/cfg/models/mm/detect/yolo26/base/yolo26n-mm-dual-fusion-reliable.yaml'
model = DetectionModel(cfg=cfg, ch=6, nc=1, verbose=False)
model.eval()
with torch.no_grad():
    out = model(torch.zeros(1, 6, 320, 320))
assert type(model.model[-1]).__name__ == 'DualHeadFusionDetectV26'
assert isinstance(out, dict)
print('RELIABLE_SMOKE_OK', model.stride.tolist(), sorted(out.keys()))
PY
then
    log "ReliableFusion 冒烟失败，停止串行链"
    exit 21
fi
log "ReliableFusion 冒烟通过"

RF_CFG=ultralytics/cfg/models/mm/detect/yolo26/base/yolo26n-mm-dual-fusion-reliable.yaml
M0_CFG=ultralytics/cfg/models/mm/detect/yolo26/base/yolo26n-mm-dual-fusion-concat.yaml

# 先 30e 观察收敛，再跑完整 150e。
run_train ReliableFusion_30e_b16_s0 "$RF_CFG" 30 0 || exit 22
run_train ReliableFusion_150e_b16_s0 "$RF_CFG" 150 0 || exit 23

# M0 与 ScaleAssign（geoshape）各三种子。已有 M0 s0 即当前 fair 复现。
run_train M0_fair_b16_s1 "$M0_CFG" 150 1 || exit 24
run_train M0_fair_b16_s2 "$M0_CFG" 150 2 || exit 25
run_train ScaleAssign_b16_s0 "$M0_CFG" 150 0 "--loss-assign-metric geoshape" || exit 26
run_train ScaleAssign_b16_s1 "$M0_CFG" 150 1 "--loss-assign-metric geoshape" || exit 27
run_train ScaleAssign_b16_s2 "$M0_CFG" 150 2 "--loss-assign-metric geoshape" || exit 28

# 验证集错位曲线，并按每一档取 M0 / Async 中较优模型形成路由表。
ROUTE_DIR="$EVAL/route_val"
mkdir -p "$ROUTE_DIR"
ASYNC_W="$PROJ/YOLO26/ResTest/mdp150_M0Async_rebuild_s0/weights/best.pt"
M0_W="$PROJ/YOLO26/ResTest/M0_fair_b16_s0/weights/best.pt"
for dx in 0 1 2 4 6 8; do
    eval_one M0_fair_b16_s0 "$M0_W" val "M0_fair_val_dx${dx}" "${dx},0" || exit 29
    eval_one mdp150_M0Async_rebuild_s0 "$ASYNC_W" val "Async_rebuild_val_dx${dx}" "${dx},0" || exit 30
done
ROUTE_DIR="$ROUTE_DIR" "$PY" -u - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ['ROUTE_DIR'])
rows = []
for dx in (0, 1, 2, 4, 6, 8):
    vals = {}
    for model in ('M0_fair', 'Async_rebuild'):
        p = root.parent / f'{model}_val_dx{dx}.json'
        if not p.exists():
            raise FileNotFoundError(p)
        data = json.loads(p.read_text(encoding='utf-8'))
        metrics = data.get('metrics', {})
        key = next((k for k in metrics if k.endswith('/fuse/metrics/mAP50-95(B)')), None)
        if key is None:
            key = 'metrics/mAP50-95(B)'
        vals[model] = float(metrics.get(key, 0.0))
    winner = max(vals, key=vals.get)
    rows.append({'dx_px': dx, **vals, 'winner': winner, 'mAP50-95(B)': vals[winner]})
summary = {
    'split': 'val',
    'rows': rows,
    'mean_mAP50-95_M0': sum(r['M0_fair'] for r in rows) / len(rows),
    'mean_mAP50-95_Async': sum(r['Async_rebuild'] for r in rows) / len(rows),
    'mean_mAP50-95_route': sum(r['mAP50-95(B)'] for r in rows) / len(rows),
}
(root / 'M0_Async_route_val.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

# 最终 test 汇总（clean 口径；错位档已在验证集路由段完成）。
declare -a FINAL_MODELS=(
    M0_fair_b16_s0
    M0_fair_b16_s1
    M0_fair_b16_s2
    ReliableFusion_30e_b16_s0
    ReliableFusion_150e_b16_s0
    ScaleAssign_b16_s0
    ScaleAssign_b16_s1
    ScaleAssign_b16_s2
    mdp150_M0Async_rebuild_s0
)
for name in "${FINAL_MODELS[@]}"; do
    eval_one "$name" "$PROJ/YOLO26/ResTest/$name/weights/best.pt" test "${name}_test" || exit 31
done

EVAL="$EVAL" "$PY" -u - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ['EVAL'])
rows = []
for p in sorted(root.glob('*_test.json')):
    d = json.loads(p.read_text(encoding='utf-8'))
    m = d.get('metrics', {})
    key = next((k for k in m if k.endswith('/fuse/metrics/mAP50-95(B)')), None)
    if key is None:
        key = 'metrics/mAP50-95(B)'
    rows.append({
        'tag': d.get('tag', p.stem),
        'weights': d.get('weights'),
        'mAP50-95(B)': float(m.get(key, 0.0)),
        'mAP50_key': key,
        'metrics': m,
    })
out = {'split': 'test', 'rows': rows, 'route_val': str(root / 'route_val' / 'M0_Async_route_val.json')}
(root / 'final_test_summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
for row in rows:
    print(f"{row['tag']}  mAP50-95={row['mAP50-95(B)']:.6f}")
print(f"WROTE {root / 'final_test_summary.json'}")
PY

log "=== 串行研究链完成 ==="

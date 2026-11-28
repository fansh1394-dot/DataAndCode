#!/bin/bash
# A4/A5 消融：单卡串行跑两轮 100-epoch 训练，与 N0/S3 完全同构。
#
# A4 = dfs 0.1 + RGB 掩码半强度 0.1（检验「掩码过强」假设）
# A5 = dfs 0.1 + RGB 掩码 0.2 但延迟到 ep30 才开启（检验「早期掩码有害」假设）
#
# 同构性要点（与 N0/S3 保持一致）：--route A --label-from dual
# --epochs 100 --batch 32 --imgsz 640 --workers 4 --seed 0 --safe-augment
# close_mosaic 由 ultralytics 默认 15 生效，lr0=0.01 常量（cos_lr=false）。
set -u

ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
DATA=$ROOT/uav_data_v2/data.yaml
LOG=$ROOT/logs/ab_A4A5_run.log

cd "$ROOT" || exit 1
mkdir -p "$ROOT/logs"

run_one () {
    local NAME="$1"; shift
    echo "" >> "$LOG"
    echo "===== START $NAME  $(date '+%F %T') =====" >> "$LOG"
    echo "ARGS: $*" >> "$LOG"
    "$PY" "$PROJ/train_full.py" \
        --route A --label-from dual \
        --data "$DATA" \
        --epochs 100 --batch 32 --imgsz 640 --workers 4 \
        --seed 0 --safe-augment \
        --config dual-fusion-reliable \
        --name "$NAME" "$@" >> "$LOG" 2>&1
    local rc=$?
    echo "===== END $NAME rc=$rc  $(date '+%F %T') =====" >> "$LOG"
    return $rc
}

echo "RUNNER_START $(date '+%F %T')" >> "$LOG"

run_one v2_A4_s0 \
    --mm-dfs-weight 0.1 --mm-fusion-rgb-mask 0.1

run_one v2_A5_s0 \
    --mm-dfs-weight 0.1 --mm-fusion-rgb-mask 0.2 \
    --mm-fusion-rgb-mask-epoch-start 30

echo "RUNNER_ALL_DONE $(date '+%F %T')" >> "$LOG"
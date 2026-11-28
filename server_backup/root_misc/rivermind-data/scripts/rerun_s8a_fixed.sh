#!/bin/bash
# ============================================================
# S8a 重跑（修复版）：补齐 P0 的 L_gate + 修正 fuse loss 报告口径
# 与首次 S8a 的唯一差异：新增 --mm-gate-reg-weight 0.1（P0 门控激活正则）
# 目的：① 跑满 100 epoch（上次被容器迁移在 ep40 掐断）
#       ② 验证 L_gate 能否激活 L48/L50 门控（std 从 ~0 升上来）
# ============================================================
set -euo pipefail
PY=/opt/conda/envs/rivermind/bin/python
PROJ=/3250410011/root/rivermind-data/MutilModel_3485988898
DATA=/root/rivermind-data/uav_data_v2/data.yaml
LOG=/root/rivermind-data/logs/v2_S8a_fix_run.log
NAME=v2_S8a_fix_s0

mkdir -p /root/rivermind-data/logs
cd "$PROJ"

echo "===== S8a 修复重跑 ====="
echo "数据: $DATA"
echo "输出: ResTest/$NAME"
echo "新增: --mm-gate-reg-weight 0.1（P0 L_gate）"
echo "启动时间: $(date)"

nohup "$PY" -u train_full.py \
  --route A --label-from dual --data "$DATA" \
  --epochs 100 --batch 32 --imgsz 640 --workers 4 --seed 0 --safe-augment \
  --config dual-fusion-gated --name "$NAME" \
  --mm-dfs-weight 0.1 \
  --mm-dual-w-fuse 2.0 \
  --mm-gate-reg-weight 0.1 --mm-gate-reg-target 0.15 \
  --mm-fusion-rgb-mask 0.2 --mm-fusion-rgb-mask-scope sample \
  > "$LOG" 2>&1 &
echo "PID=$!  LOG=$LOG"

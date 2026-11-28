#!/bin/bash
# 确认 rgb_mask 作用点 + DFSC 损失 + 当前训练进度
set -u
SEP() { printf '=%.0s' $(seq 1 78); printf '\n'; }
REPO=/root/rivermind-data/MutilModel_3485988898

SEP
echo "A. apply_fusion_rgb_mask 实现"
SEP
sed -n '1155,1200p' "$REPO/ultralytics/nn/tasks.py"

SEP
echo "B. forward 中的应用点（上下文）"
SEP
sed -n '1325,1350p' "$REPO/ultralytics/nn/tasks.py"

SEP
echo "C. _init_fusion_rgb_mask 完整实现"
SEP
sed -n '150,200p' "$REPO/ultralytics/models/yolo/multimodal/train.py"

SEP
echo "D. DFSCLoss 是什么（docstring）"
SEP
sed -n '246,300p' "$REPO/ultralytics/nn/mm/dual_loss.py"

SEP
echo "E. 当前 S3 训练进度 / 存活状态 / GPU"
SEP
for d in v2_N0_s0 v2_S3_s0; do
  C="$REPO/ResTest/$d/results.csv"
  if [ -f "$C" ]; then
    echo "  $d: 行数=$(($(wc -l < "$C")-1))  最后一行:"
    tail -1 "$C" | cut -c1-200
  fi
done
echo
echo "--- 训练进程 ---"
ps -ef | grep -E "train_full|yolo" | grep -v grep | head -10
echo
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
echo
echo "--- S3 最新日志尾部 ---"
LOG=$(ls -t $REPO/ResTest/v2_S3_s0/*.log $REPO/*S3*.log $REPO/ResTest/v2_S3_s0/train*.log 2>/dev/null | head -1)
echo "log=$LOG"
[ -n "$LOG" ] && tail -25 "$LOG"

echo
echo "REMOTE_DONE"

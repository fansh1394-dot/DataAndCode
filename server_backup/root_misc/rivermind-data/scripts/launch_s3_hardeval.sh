#!/bin/bash
# 启动 S3 的困难子集评测（当前 best.pt，即中途检查点），并在启动后巡检一次。
set -u
ROOT=/root/rivermind-data
RES="${ROOT}/MutilModel_3485988898/ResTest"
W="${RES}/v2_S3_s0/weights/best.pt"

echo "===== 启动前：确认权重存在 / S3 已训练到第几轮 ====="
stat -c "%n  size=%s  mtime=%y" "$W"
tail -1 "${RES}/v2_S3_s0/results.csv" | cut -d, -f1 | sed 's/^/当前 S3 last epoch = /'

echo
echo "===== 启动评测（TAG=S3mid，中途检查点，避免覆盖最终 S3 结果） ====="
bash "${ROOT}/scripts/eval_hard.sh" "$W" S3mid 4

echo
echo "===== 等待 45s 后巡检 ====="
sleep 45
echo "--- 评测进程 ---"
pgrep -af "eval_hard_subset.py" | head -3
echo "--- 评测日志尾 ---"
LOG=$(ls -t "${ROOT}/logs"/eval_hard_S3mid_*.log 2>/dev/null | head -1)
echo "LOG=${LOG}"
tr '\r' '\n' < "$LOG" 2>/dev/null | tail -25
echo "--- GPU（确认训练未被挤掉） ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader

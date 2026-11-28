#!/bin/bash
# final100_check.sh —— S3 跑满 100 轮后的终局状态 + 守护产物
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
L=/root/rivermind-data
echo "=== 服务器时间 ==="; date '+%F %T %Z'
echo
echo "=== 训练进程/守护 ==="
echo "[train_full] $(pgrep -cf 'train_full.py' 2>/dev/null || echo 0)"
echo "[watch]"; pgrep -af 'watch' 2>/dev/null | head -5 || echo "  无"
echo "[eval_hard]"; pgrep -af 'eval_hard' 2>/dev/null | head -5 || echo "  无"
echo
echo "=== 轮数 ==="
for tag in N0 S3; do
  f="$ROOT/ResTest/v2_${tag}_s0/results.csv"
  [ -f "$f" ] && echo "  $tag: $(( $(wc -l < "$f") - 1 )) 轮"
done
echo
echo "=== S3 权重 ==="
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/weights/*.pt 2>/dev/null | tail -6
echo
echo "=== 产物 ==="
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/hard_eval_*.json 2>/dev/null || echo "  (无 hard_eval json)"
ls -l --time-style=+%F_%T "$L"/logs/hard_compare_N0_S3.txt 2>/dev/null || echo "  (无 hard_compare_N0_S3.txt)"
ls -l --time-style=+%F_%T "$L"/logs/watch_S3_summary.txt 2>/dev/null || echo "  (无 watch_S3_summary.txt)"
echo
echo "=== GPU / 磁盘 ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
df -h /root/rivermind-data | tail -1

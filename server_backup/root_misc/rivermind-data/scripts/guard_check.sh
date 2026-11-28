#!/bin/bash
# guard_check.sh —— 核实 watch 守护是否存活 + 精确 ETA
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
L=/root/rivermind-data
echo "=== 服务器当前时间 ==="
date '+%F %T %Z'
echo
echo "=== watch 守护相关 ==="
ls -la "$L"/.watch_S3.pid 2>/dev/null || echo "  (.watch_S3.pid 不存在)"
for p in "$L"/.watch_S3.pid; do
  if [ -s "$p" ]; then
    pid=$(cat "$p")
    echo "  pidfile=$pid  alive=$(kill -0 $pid 2>/dev/null && echo yes || echo no)"
  fi
done
echo "  [pgrep watch]"; pgrep -af 'watch' 2>/dev/null | head -10 || echo "    无"
echo "  [pgrep train_full]"; pgrep -af 'train_full.py' 2>/dev/null | head -3 || echo "    无"
echo "  [pgrep eval_hard]"; pgrep -af 'eval_hard' 2>/dev/null | head -3 || echo "    无"
echo
echo "=== S3 最新权重与每轮耗时 ==="
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/weights/epoch*.pt 2>/dev/null | tail -5
echo
echo "=== 产物 ==="
ls -l --time-style=+%F_%T "$L"/logs/watch_S3_summary.txt 2>/dev/null || echo "  (无 watch_S3_summary.txt)"
ls -l --time-style=+%F_%T "$ROOT"/ResTest/v2_S3_s0/hard_eval_*.json 2>/dev/null || echo "  (无 hard_eval json)"
ls -l --time-style=+%F_%T "$L"/logs/hard_compare_N0_S3.txt 2>/dev/null || echo "  (无 hard_compare_N0_S3.txt)"
echo
echo "=== 守护脚本是否还在盘上 ==="
ls -l "$L"/scripts/watch_s3_final_eval.sh 2>/dev/null || echo "  (无 watch_s3_final_eval.sh)"

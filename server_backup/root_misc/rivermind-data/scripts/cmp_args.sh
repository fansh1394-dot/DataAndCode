#!/bin/bash
# 对比 N0 与 S3 的实际训练超参（ultralytics 保存的 args.yaml），定位差距归因。
set -u
R=/root/rivermind-data/MutilModel_3485988898/ResTest
for n in v2_N0_s0 v2_S3_s0; do
  echo "===== $n ====="
  for d in "$R/$n" "$R/$n/weights"; do
    if [ -f "$d/args.yaml" ]; then
      echo "  args.yaml: $d/args.yaml"
      grep -E "^(batch|epochs|imgsz|workers|optimizer|lr0|seed|name|model|data|close_mosaic|nbs|amp|fraction):" "$d/args.yaml" | sed 's/^/    /'
      break
    fi
  done
  # 从训练日志里找 accumulate / batch 相关信息
  LOG=$(ls -t /root/rivermind-data/logs/*${n#v2_}* 2>/dev/null | head -1)
  [ -z "$LOG" ] && LOG=$(ls -t /root/rivermind-data/logs/ 2>/dev/null | head -1)
  [ -n "$LOG" ] && echo "  log=$LOG"
done

echo
echo "===== 训练日志中的优化器/批次提示 ====="
LOG=$(ls -t /root/rivermind-data/logs/*N0* 2>/dev/null | head -1)
[ -n "$LOG" ] && { echo "  N0 log=$LOG"; tr '\r' '\n' < "$LOG" | grep -iE "accumulate|batch=|nbs|Optimizer|AMP|workers" | head -8 | sed 's/^/    /'; }

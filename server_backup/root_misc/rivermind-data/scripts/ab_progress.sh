#!/usr/bin/env bash
# A4/A5 进度监控：轮数、末轮/最优指标、日志尾部、显存
ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
LOG=$ROOT/logs/ab_A4A5_run.log

echo "=== 时间 ==="; date '+%F %T'
echo
echo "=== 进程 ==="
pgrep -af "ab_run_a4a5.sh" | head -2 || echo "(runner 已退出)"
echo "train_full 进程数: $(pgrep -cf train_full.py)"
echo "当前阶段: $(grep -o -E 'START v2_[A-Z0-9_]+|END v2_[A-Z0-9_]+|RUNNER_ALL_DONE' "$LOG" 2>/dev/null | tail -1)"
echo

for N in v2_A4_s0 v2_A5_s0; do
  C="$PROJ/ResTest/$N/results.csv"
  echo "=== $N ==="
  if [ -f "$C" ]; then
    "$PY" - "$C" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(f"  已完成轮数: {len(rows)}")
if rows:
    last = rows[-1]
    for k in ["epoch", "metrics/precision(B)", "metrics/recall(B)",
              "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        if k in last:
            print(f"  {k:<26} = {last[k]}")
    key = "metrics/mAP50-95(B)"
    if key in rows[0]:
        best = max(rows, key=lambda r: float(r[key] or 0))
        print(f"  最优 mAP50-95 = {float(best[key]):.5f} @ep{best['epoch']}")
    for c in ["metrics/subset/ir/only_ir/metrics/recall(B)",
              "metrics/subset/fuse_ir/only_ir/metrics/recall(B)"]:
        if c in rows[0]:
            print(f"  末轮 {c.split('/')[-2]}/{c.split('/')[-3]} recall = {last[c]}")
PYEOF
  else
    echo "  (无 results.csv)"
  fi
done
echo
echo "=== 日志尾部 ==="
tail -c 900 "$LOG" 2>&1
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo
echo "=== 磁盘 ==="
df -h /root/rivermind-data | tail -1
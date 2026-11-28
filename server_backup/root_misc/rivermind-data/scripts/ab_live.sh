#!/usr/bin/env bash
# A4/A5 实时训练看板。用法：
#   bash /root/rivermind-data/scripts/ab_live.sh          # 每 20 秒刷新
#   bash /root/rivermind-data/scripts/ab_live.sh 10       # 每 10 秒刷新
#   Ctrl+C 退出
INTERVAL="${1:-20}"
ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
PY=/opt/conda/bin/python
LOG=$ROOT/logs/ab_A4A5_run.log

while true; do
  printf '\033[2J\033[H'
  echo "================ A4/A5 训练看板 ================ $(date '+%F %T')"
  echo

  if pgrep -f "ab_run_a4a5.sh" >/dev/null 2>&1; then
    STAGE=$(grep -o -E 'START v2_[A-Za-z0-9_]+|END v2_[A-Za-z0-9_]+|RUNNER_ALL_DONE' "$LOG" 2>/dev/null | tail -1)
    echo "状态: 运行中   train_full 进程数=$(pgrep -cf train_full.py)   最近标记=[${STAGE:-初始化中}]"
  else
    echo "状态: 已停止（runner 进程不存在）"
  fi
  echo

  echo "--- 当前进度 ---"
  T=$(tail -c 30000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -E "640:" | tail -1 | sed 's/^ *//' | cut -c1-150)
  V=$(tail -c 30000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -E "Class +Images +Instances" | tail -1 | cut -c1-150)
  if [ -n "$T" ]; then echo "训练: $T"; else echo "训练: (训练进度条已滚出窗口)"; fi
  if [ -n "$V" ]; then echo "验证: $V"; fi
  echo

  echo "--- 已完成轮次的指标 ---"
  for N in v2_A4_s0 v2_A5_s0; do
    C="$PROJ/ResTest/$N/results.csv"
    printf "%-12s " "$N"
    if [ -f "$C" ]; then
      "$PY" - "$C" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("results.csv 已建但尚无完整轮次")
else:
    k = "metrics/mAP50-95(B)"
    last = rows[-1]
    best = max(rows, key=lambda r: float(r[k] or 0))
    print(f"完成 {len(rows)}/100 | 末轮 ep{last['epoch']}: "
          f"mAP50-95={float(last[k]):.5f} recall={float(last['metrics/recall(B)']):.4f} "
          f"| 最优 {float(best[k]):.5f}@ep{best['epoch']}")
PYEOF
    else
      echo "尚无 results.csv（首轮进行中）"
    fi
  done
  echo

  echo "--- 预计剩余（按 11 min/轮 估算）---"
  "$PY" - "$PROJ" <<'PYEOF'
import csv, os, sys
proj = sys.argv[1]
def done(name):
    p = os.path.join(proj, "ResTest", name, "results.csv")
    if not os.path.exists(p): return 0
    try: return len(list(csv.DictReader(open(p))))
    except Exception: return 0
a4, a5 = done("v2_A4_s0"), done("v2_A5_s0")
mins = (100 - a4) * 11 + (100 - a5) * 11
print(f"  A4 完成 {a4}/100, A5 完成 {a5}/100 -> 合计剩余约 {mins/60:.1f} 小时")
PYEOF
  echo

  echo "--- GPU ---"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  echo
  echo "（每 ${INTERVAL}s 刷新，Ctrl+C 退出）"
  sleep "$INTERVAL"
done
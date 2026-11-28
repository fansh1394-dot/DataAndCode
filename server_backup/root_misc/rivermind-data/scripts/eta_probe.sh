#!/bin/bash
# eta_probe.sh —— S3 当前轮次 / 每轮耗时 / ETA / 守护存活
set -u
R=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0
L=/root/rivermind-data/logs
echo "############ S3 进度 ############"
CSV=$R/results.csv
if [ -f "$CSV" ]; then
  N=$(( $(wc -l < "$CSV") - 1 ))
  echo "results.csv 数据行 = $N  （已训 $N / 100 轮，剩余 $((100-N))）"
  echo "mtime = $(date -r "$CSV" +%F_%T)"
else
  echo "(无 results.csv)"
fi
echo
echo "############ 权重文件时间戳（推每轮耗时）############"
ls -l --time-style=+%F_%T $R/weights/*.pt 2>/dev/null
echo
echo "############ 由 .pt 间隔估算每轮耗时与 ETA ############"
/opt/conda/bin/python - "$R" <<'PY'
import glob, os, re, sys, time, datetime
R = sys.argv[1]
w = glob.glob(os.path.join(R, "weights", "*.pt"))
rows = []
for p in w:
    m = re.search(r"epoch(\d+)", os.path.basename(p))
    if m:
        rows.append((int(m.group(1)), os.path.getmtime(p)))
rows.sort()
for i in range(1, len(rows)):
    de = rows[i][0] - rows[i-1][0]
    dt = rows[i][1] - rows[i-1][1]
    if de > 0 and dt > 0:
        per = dt / de
        print(f"  ep{rows[i-1][0]:>3}->ep{rows[i][0]:>3}: {dt/60:8.1f} min  → 每轮 {per/60:5.2f} min")
        last_ep, last_t = rows[i]
        if i == len(rows) - 1:
            rem = 100 - last_ep
            eta = datetime.datetime.fromtimestamp(time.time() + per * rem)
            print(f"  → 以该速度估算：剩余 {rem} 轮 ≈ {per*rem/3600:.1f} h，预计完成于 {eta:%F %T}")
PY
echo
echo "############ 守护与训练进程 ############"
if [ -f "$L/.watch_S3.pid" ]; then
  P=$(cat "$L/.watch_S3.pid")
  if kill -0 "$P" 2>/dev/null; then echo "watch 守护存活 pid=$P"; else echo "watch 守护 pid=$P 已死"; fi
else
  echo "(无 pidfile $L/.watch_S3.pid)"
fi
pgrep -cf "train_full.py.*v2_S3_s0" | sed 's/^/  v2_S3_s0 训练相关进程数: /'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  GPU: /'
echo
echo "############ 已完成的困难子集评测产物 ############"
ls -l /root/rivermind-data/scripts/hard_eval_*.json /root/rivermind-data/scripts/hard_compare_*.txt 2>/dev/null || echo "  (尚无 hard_eval_*.json / hard_compare_*.txt)"

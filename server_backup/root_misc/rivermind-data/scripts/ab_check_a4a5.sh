#!/usr/bin/env bash
# 启动后验证：进程存活 + 日志尾部 + 显存 + 目录生成
ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898
echo "=== 时间 ==="; date '+%F %T'
echo
echo "=== 1) runner 进程 ==="
pgrep -af "ab_run_a4a5.sh" || echo "(无 runner)"
echo
echo "=== 2) 训练进程 ==="
pgrep -af "train_full.py" || echo "(无训练进程)"
echo
echo "=== 3) 日志尾部 ==="
tail -n 30 "$ROOT/logs/ab_A4A5_run.log" 2>&1
echo
echo "=== 4) 启动日志 ==="
tail -n 20 "$ROOT/logs/ab_A4A5_launch.log" 2>&1
echo
echo "=== 5) 结果目录 ==="
ls -la "$PROJ/ResTest/" 2>&1 | grep -E "v2_A4_s0|v2_A5_s0" || echo "(尚未生成)"
echo
echo "=== 6) GPU ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv 2>&1
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
echo
echo "=== 7) 磁盘 ==="
df -h /root/rivermind-data 2>&1 | tail -1
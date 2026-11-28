#!/bin/bash
# 停止当前 AMP 版 S9_fix，改用 fp32 重启（选项 A）
set +e
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
LOG=/root/rivermind-data/logs/v2_S9_fix_s0_run.log

echo "=== 1) 停止当前训练 ==="
pkill -9 -f 'train_full.*v2_S9_fix'
sleep 8
echo "剩余训练进程: $(pgrep -f 'train_full' | wc -l)"

echo "=== 2) 清理 AMP 版残缺输出 ==="
rm -rf "$RT/v2_S9_fix_s0"
echo "已删除 $RT/v2_S9_fix_s0"
mv "$LOG" "${LOG}.amp_aborted" 2>/dev/null && echo "旧日志改名保留: ${LOG}.amp_aborted"

echo "=== 3) GPU 现状 ==="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

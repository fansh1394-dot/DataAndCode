#!/bin/bash
# 侦察：S3 跑到第几轮、日志在哪、逐轮指标表长什么样。
set -u
L=/root/rivermind-data/logs
ROOT=/root/rivermind-data/MutilModel_3485988898
RUN=$ROOT/ResTest/v2_S3_s0
RUN0=$ROOT/ResTest/v2_N0_s0

echo "=== 1) log 目录（按时间）==="
ls -lt "$L" 2>/dev/null | head -20

echo
echo "=== 2) 进程与轮数 ==="
echo "训练进程: $(pgrep -fc 'train_full.py.*--name v2_S3_s0' 2>/dev/null || echo 0)"
echo "S3 rows: $(( $(wc -l < $RUN/results.csv 2>/dev/null || echo 1) - 1 ))"
echo "N0 rows: $(( $(wc -l < $RUN0/results.csv 2>/dev/null || echo 1) - 1 ))"
echo "S3 weights 目录:"; ls -l --time-style=+%m-%d_%H:%M "$RUN/weights/" 2>&1 | tail -6
echo "GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1)"

echo
echo "=== 3) 各候选日志文件（含 S3 字样，最新 4 个）==="
for f in $(ls -t $L/*S3*.log 2>/dev/null | head -4); do
    echo "--- $f  ($(wc -c < "$f") bytes, mtime $(stat -c %y "$f" | cut -c1-19)) ---"
done

echo
echo "=== 4) 最新训练日志尾部 130 行（去过进度条）==="
NEW=$(ls -t $L/*S3*.log 2>/dev/null | head -1)
echo "目标文件: $NEW"
tail -130 "$NEW" 2>&1 | tr -d '\r' | grep -vE 'it/s|it\]|%\|' | tail -110

echo
echo "=== 5) 逐轮指标表：最近 3 个 epoch 块 ==="
grep -nE 'epoch|分支|^rgb|^ir |^fuse|mAP50-95' "$NEW" 2>/dev/null | tr -d '\r' | tail -45

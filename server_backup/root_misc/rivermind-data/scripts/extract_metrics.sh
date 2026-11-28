#!/bin/bash
# 提取 N0/S3 逐轮指标 + 分支级验证表，做 ep40 中期对比。
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
M=$ROOT/ResTest
ML=$(ls -t /root/rivermind-data/logs/matrix_v2main_*.log | head -1)

echo "=== 0) 矩阵日志 ==="
echo "$ML  ($(wc -c < "$ML") bytes)"
echo "mtime: $(stat -c %y "$ML" | cut -c1-19)"

echo
echo "=== 1) results.csv 表头 ==="
head -1 "$M/v2_N0_s0/results.csv"
echo "--- N0 最后 3 行 ---"
tail -3 "$M/v2_N0_s0/results.csv"
echo "--- S3 最后 3 行 ---"
tail -3 "$M/v2_S3_s0/results.csv"

echo
echo "=== 2) S3 逐轮关键列（fuse 分支 / 总指标）最近 12 轮 ==="
head -1 "$M/v2_S3_s0/results.csv" | tr ',' '\n' | cat -n | head -30

echo
echo "=== 3) 矩阵日志里 epoch 验证块的行样式（采样）==="
grep -nE '^\s*(rgb|ir|fuse|fuse_ir)\s' "$ML" | tail -20

echo
echo "=== 4) 日志中的分支表头 ==="
grep -nE '分支|mAP50-95' "$ML" | tail -12

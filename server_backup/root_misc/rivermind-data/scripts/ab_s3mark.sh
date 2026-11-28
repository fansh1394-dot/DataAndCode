#!/usr/bin/env bash
M=/root/rivermind-data/logs/matrix_v2main_0929_111819.log
echo "=== 主日志总行数 ==="
wc -l "$M"
echo
echo "=== 段落分界标记 (launching) ==="
grep -n "=== launching" "$M"
echo
echo "=== 训练开始/结束标记 ==="
grep -n -E "Starting training for|results saved to|epochs completed" "$M" | head -20
echo
echo "=== S3 段内前 30 行（S3 起始之后） ==="
S=$(grep -n "=== launching S3" "$M" | head -1 | cut -d: -f1)
echo "S3 起始行号: $S"
if [ -n "$S" ]; then
  sed -n "${S},$((S+30))p" "$M" | sed 's/\x1b\[[0-9;]*m//g'
fi
echo
echo "=== results.csv 表头（前 12 列） ==="
head -1 /root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0/results.csv | tr ',' '\n' | head -12
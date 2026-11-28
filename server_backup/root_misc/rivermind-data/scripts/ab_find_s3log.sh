#!/usr/bin/env bash
ROOT=/root/rivermind-data
PROJ=$ROOT/MutilModel_3485988898

echo "=== 1) /root/rivermind-data/logs/ 全部文件（按时间倒序） ==="
ls -lt --time-style=+%F_%T "$ROOT/logs/" 2>&1 | head -40
echo

echo "=== 2) 项目 logs/ ==="
ls -lt --time-style=+%F_%T "$PROJ/logs/" 2>&1 | head -30
echo

echo "=== 3) 含 S3 字样的日志文件（全盘扫，限 rivermind-data） ==="
find "$ROOT" -maxdepth 3 -type f \( -name "*.log" -o -name "*.txt" \) -newermt "2026-09-29" 2>/dev/null \
  | xargs -r grep -l -i "v2_S3" 2>/dev/null | head -20
echo

echo "=== 4) 矩阵启动日志 ==="
ls -lt --time-style=+%F_%T "$ROOT/logs/"matrix_*.log 2>&1 | head -10
echo

echo "=== 5) v2_S3_s0 目录下日志类文件 ==="
ls -lt --time-style=+%F_%T "$PROJ/ResTest/v2_S3_s0/" 2>&1 | grep -i -E "log|txt|json" | head -20
echo

echo "=== 6) 各候选文件大小与首行 ==="
for f in "$ROOT"/logs/*.log "$PROJ"/logs/error_report_*.txt; do
  [ -f "$f" ] || continue
  echo "--- $f ($(wc -c < "$f") B) ---"
  head -c 200 "$f" | tr '\n' ' '
  echo
done
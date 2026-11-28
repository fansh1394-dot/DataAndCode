#!/bin/bash
# 检查持久 tools 目录现状
DST=/3250410011/root/rivermind-data/tools
echo "=== tools 目录: $DST ==="
if [ -d "$DST" ]; then
  ls -la "$DST"
else
  echo "目录不存在"
fi
echo
echo "=== 训练状态 ==="
echo "进程: $(pgrep -f 'train_full.py' | wc -l)"
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
echo
echo "=== S9_fix 进度 ==="
CSV=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S9_fix_s0/results.csv
if [ -f "$CSV" ]; then echo "完成轮数: $(($(wc -l < "$CSV") - 1))"; else echo "results.csv 未生成"; fi

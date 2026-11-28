#!/bin/bash
CSV=/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S8a_fix_s0/results.csv
LOG=/root/rivermind-data/logs/v2_S8a_fix_run.log
if [ -f "$CSV" ]; then
  echo "完成轮数: $(($(wc -l < "$CSV") - 1))"
  echo "ep,cls_fuse,box_fuse,fuse_map,rgb_map,ir_map,fuse_ir_map,gain_rgb"
  cut -d, -f1,8,7,30,20,25,35,39 "$CSV"
else
  echo "results.csv 尚未生成（epoch 1 未完成）"
fi
echo "--- 训练迭代进度 ---"
grep -oE '[0-9]+/465' "$LOG" 2>/dev/null | tail -1
echo "--- 进程 / GPU ---"
pgrep -f 'train_full.*S8a_fix' | wc -l
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader

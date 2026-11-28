#!/usr/bin/env bash
LOG=/root/rivermind-data/logs/ab_A4A5_run.log
echo "=== 日志尾部 40 行 ==="
tail -n 40 "$LOG" 2>&1
echo
echo "=== 报错扫描 ==="
grep -n -i -E "error|traceback|exception|out of memory|assert" "$LOG" 2>&1 | tail -20 || echo "(无报错)"
echo
echo "=== 关键行 ==="
grep -n -E "fusion_rgb_mask|DFSC|标签来源|Starting training|optimizer:|Epoch|GPU_mem" "$LOG" 2>&1 | tail -25
echo
echo "=== 显存 ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
echo
echo "=== 目录 ==="
ls -la /root/rivermind-data/MutilModel_3485988898/ResTest/ 2>&1 | grep -E "v2_A4_s0|v2_A5_s0" || echo "(尚未生成)"
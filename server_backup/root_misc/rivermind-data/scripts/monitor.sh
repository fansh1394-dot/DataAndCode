#!/bin/bash
# ============================================================
# 训练监控速查（一次性打印当前状态，可反复执行）
# 用法：
#   bash monitor.sh              # 打印一次
#   bash monitor.sh watch        # 持续跟踪日志（tail -f，\r 转 \n）
#   bash monitor.sh table        # 打印指标表（show_results）
# ============================================================
PY=/opt/conda/envs/rivermind/bin/python
NAME=${NAME:-v2_S9_fix_s0}
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
LOG=/root/rivermind-data/logs/${NAME}_run.log
SHOW=/root/rivermind-data/scripts/show_results.py

case "${1:-status}" in
  watch)
    # 实时跟踪训练日志：tr 把进度条的 \r 转成 \n，才能逐行看清
    echo "[实时日志] $LOG  (Ctrl+C 退出)"
    tail -f "$LOG" | tr '\r' '\n'
    ;;
  table)
    # 人类可读指标表：★ 标出 best.pt 对应 epoch
    "$PY" "$SHOW" "$NAME" --all
    ;;
  status|*)
    echo "===== 训练状态: $NAME ====="
    echo "进程数: $(pgrep -f "train_full.*${NAME}" | wc -l)"
    nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
    if [ -f "$RT/$NAME/results.csv" ]; then
      echo "完成轮数: $(($(wc -l < "$RT/$NAME/results.csv") - 1)) / 100"
      echo
      echo "[最近 5 轮指标]"
      "$PY" "$SHOW" "$NAME" --last 5
    else
      echo "results.csv 尚未生成（epoch 1 进行中）"
      echo
      echo "[当前迭代进度]"
      grep -oE '[0-9]+/465 \[[0-9:]+<[0-9:]+' "$LOG" 2>/dev/null | tail -1
    fi
    ;;
esac

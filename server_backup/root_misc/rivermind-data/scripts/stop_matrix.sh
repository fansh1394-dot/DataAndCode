#!/bin/bash
# 停止 v2core 训练矩阵（用户要求改 batch 与 epochs 后重启）。
#
# 为什么要写成脚本：run_remote.ps1 走 plink bash -s，内联多行/复杂引号会被 PowerShell 5
# 破坏，凡是多步操作都必须落成 .sh 上传再 bash 执行。
#
# 顺序很重要：先杀矩阵父进程，再杀 train_full.py，避免矩阵在子进程退出后继续拉起下一个实验。
set -u

echo "=== BEFORE ==="
pgrep -af "run_experiment_matrix" || echo "no matrix"
pgrep -af "train_full.py" | sed 's/--data.*--epochs/.../' || echo "no train"

echo "=== KILL MATRIX ==="
pkill -f "run_experiment_matrix" && echo "matrix signaled" || echo "matrix not found"

echo "=== KILL TRAIN ==="
pkill -f "train_full.py" && echo "train signaled" || echo "train not found"

# 给 Ultralytics 一点时间走 KeyboardInterrupt/清理，再补刀
sleep 15
echo "=== AFTER 15s ==="
REMAIN=$(pgrep -f "run_experiment_matrix|train_full.py" | tr '\n' ' ')
if [ -n "${REMAIN}" ]; then
    echo "still alive: ${REMAIN} -> SIGKILL"
    pkill -9 -f "run_experiment_matrix" || true
    pkill -9 -f "train_full.py" || true
    sleep 5
fi

echo "=== FINAL ==="
pgrep -af "run_experiment_matrix|train_full.py" || echo "ALL_STOPPED"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "STOP_DONE"
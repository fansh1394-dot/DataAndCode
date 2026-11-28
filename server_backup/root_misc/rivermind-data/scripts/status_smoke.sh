#!/bin/bash
# Report the state of the v2 N0/S3 smoke run: newest log, GPU, procs, errors.
set -u

LOG="$(ls -t /root/rivermind-data/logs/smoke_v2_N0_S3_*.log 2>/dev/null | head -n 1)"

echo "===== SMOKE STATUS ====="
if [ -z "${LOG}" ]; then
    echo "NO_LOG_FOUND"
else
    echo "LOGFILE=${LOG}"
    echo "LOG_MTIME=$(stat -c '%y' "${LOG}")"
    echo "LOG_LINES=$(wc -l < "${LOG}")"
fi

echo "----- GPU -----"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "----- PROCS -----"
pgrep -af "run_experiment_matrix|train_full.py" | sed 's/--data.*--epochs/.../' || echo "NO_PROC_FOUND"

echo "----- ERRORS -----"
if [ -n "${LOG}" ]; then
    grep -n -E "Traceback|NotImplementedError|RuntimeError|CUDA out of memory|failed with exit|Error:" "${LOG}" | tail -n 25 || echo "NO_ERROR_MATCH"
    echo "----- TAIL -----"
    tail -n 30 "${LOG}"
fi
echo "===== END STATUS ====="

#!/bin/bash
# Re-launch the v2 N0/S3 2-epoch smoke run after the save_model fix.
# Cleans the previous corrupted ResTest outputs so the run starts fresh.
set -u

ROOT="/root/rivermind-data"
PY="/opt/conda/bin/python"
DATA="${ROOT}/uav_data_v2_smoke/data.yaml"
TS="$(date +%m%d_%H%M%S)"
LOG="${ROOT}/logs/smoke_v2_N0_S3_${TS}.log"

mkdir -p "${ROOT}/logs"

echo "LOGFILE=${LOG}"
echo "DATA=${DATA}"

cd "${ROOT}" || exit 1
cp -n "${ROOT}/MutilModel_3485988898/yolo11n.pt" "${ROOT}/yolo11n.pt" 2>/dev/null || true

# Clear the corrupted smoke outputs from the previous run (v2_S3_s0 etc).
rm -rf "${ROOT}/MutilModel_3485988898/ResTest/v2_S3_s0" "${ROOT}/MutilModel_3485988898/ResTest/v2_N0_s0"
rm -f "${ROOT}/MutilModel_3485988898/logs/error_report_26.09.29_"*.txt

setsid nohup "${PY}" "${ROOT}/scripts/run_experiment_matrix.py" \
    --data "${DATA}" \
    --epochs 2 --batch 2 --workers 2 \
    --only N0 S3 --launch \
    > "${LOG}" 2>&1 < /dev/null &

echo "LAUNCHED_PID=$!"
sleep 20
echo "--- tail of ${LOG} ---"
tail -n 25 "${LOG}" || true
echo "--- running procs ---"
pgrep -af "run_experiment_matrix|train_full.py" || echo "NO_PROC_FOUND"

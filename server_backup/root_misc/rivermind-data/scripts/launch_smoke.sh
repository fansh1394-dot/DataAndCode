#!/bin/bash
# Launch the v2 N0/S3 2-epoch smoke run in the background, detached from SSH.
# Kept as a file so no host-shell quoting can corrupt it.

set -u

ROOT="/root/rivermind-data"
PY="/opt/conda/bin/python"
DATA="${ROOT}/uav_data_v2_smoke/data.yaml"
TS="$(date +%m%d_%H%M%S)"
LOG="${ROOT}/logs/smoke_v2_N0_S3_${TS}.log"

mkdir -p "${ROOT}/logs"

echo "LOGFILE=${LOG}"
echo "DATA=${DATA}"

# Weights must sit in the cwd the matrix script uses, otherwise the AMP check
# tries to download yolo11n.pt from GitHub (no internet on this host).
cd "${ROOT}" || exit 1
cp -n "${ROOT}/MutilModel_3485988898/yolo11n.pt" "${ROOT}/yolo11n.pt" 2>/dev/null || true
ls -la "${ROOT}/yolo11n.pt"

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

#!/bin/bash
# 幂等导出完整 v2 数据集（Anti-UAV300 -> images/ images_ir/ labels/ labels_ir/ metadata/）。
#
# 与 launch_matrix.sh 同样的理由：run_remote.ps1 会因连接重置重试整条命令，
# 导出脚本必须先探测存活进程，避免两个导出进程并发写同一输出目录。
#
# 用法: export_v2_dataset.sh [OUT_ROOT]     默认 /root/rivermind-data/uav_data_v2
set -u

ROOT=/root/rivermind-data
PY=/opt/conda/bin/python
OUT="${1:-${ROOT}/uav_data_v2}"

if pgrep -f "prepare_mm_dataset.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING: pid(s)=$(pgrep -f prepare_mm_dataset.py | tr '\n' ' ')"
    echo "已有导出进程在跑，本次不重复启动。"
    exit 0
fi

mkdir -p "${ROOT}/logs"
LOG="${ROOT}/logs/export_v2_$(date +%m%d_%H%M%S).log"

echo "OUT=${OUT}"
echo "SRC=$(ls -d ${ROOT}/Anti-UAV300 2>/dev/null || echo MISSING)"
echo "FREE_BYTES=$(df -B1 --output=avail "${ROOT}" | tail -n 1)"

# 抽帧步长与画布沿用 config.py 默认（FRAME_STEP=5, 640x640），与 smoke 导出保持一致口径
setsid nohup "${PY}" "${ROOT}/scripts/prepare_mm_dataset.py" \
    --out "${OUT}" \
    --splits train val test \
    --pair-policy any \
    --label-from dual \
    > "${LOG}" 2>&1 < /dev/null &

echo "LAUNCHED pid=$! log=${LOG}"
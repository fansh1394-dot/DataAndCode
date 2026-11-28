#!/bin/bash
# 幂等启动实验矩阵。
#
# 为什么需要幂等：run_remote.ps1 在连接被服务器重置时会重试整条命令；如果启动脚本
# 不是幂等的，重试就会再起一个 run_experiment_matrix，两个进程并发写同一 ResTest
# 目录（现象：results.csv 出现 1,2,1,2 两组 epoch，日志出现两份同分钟日志）。
# 这里在启动前先探测存活进程，已存在就直接退出，绝不起第二个。
#
# 用法: launch_matrix.sh TAG DATA_YAML EPOCHS BATCH WORKERS [ONLY_ID ...]
set -u

ROOT=/root/rivermind-data
PY=/opt/conda/bin/python

TAG="${1:?usage: launch_matrix.sh TAG DATA_YAML EPOCHS BATCH WORKERS [ONLY_ID ...]}"
DATA="${2:?missing DATA_YAML}"
EPOCHS="${3:?missing EPOCHS}"
BATCH="${4:?missing BATCH}"
WORKERS="${5:?missing WORKERS}"
shift 5
ONLY="$*"

if pgrep -f "run_experiment_matrix.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING: pid(s)=$(pgrep -f run_experiment_matrix.py | tr '\n' ' ')"
    echo "已有实验矩阵在跑，本次不重复启动。"
    exit 0
fi

mkdir -p "${ROOT}/logs"
LOG="${ROOT}/logs/matrix_${TAG}_$(date +%m%d_%H%M%S).log"

cd "${ROOT}" || exit 1
# 矩阵以 cwd=ROOT 运行 train_full.py，权重路径需在 ROOT 下可见
cp -n "${ROOT}/MutilModel_3485988898/yolo11n.pt" "${ROOT}/yolo11n.pt" 2>/dev/null || true

setsid nohup "${PY}" "${ROOT}/scripts/run_experiment_matrix.py" \
    --data "${DATA}" \
    --epochs "${EPOCHS}" --batch "${BATCH}" --workers "${WORKERS}" \
    --only ${ONLY} --launch \
    > "${LOG}" 2>&1 < /dev/null &

echo "LAUNCHED pid=$! log=${LOG}"
echo "TAG=${TAG} DATA=${DATA} EPOCHS=${EPOCHS} BATCH=${BATCH} ONLY=[${ONLY}]"
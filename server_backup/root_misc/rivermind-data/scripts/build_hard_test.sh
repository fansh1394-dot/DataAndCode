#!/bin/bash
# 构建困难子集（单模态可见帧）—— 默认取 test split。
#
# 为什么需要幂等守卫：run_remote.ps1 在连接被服务器重置时会重试整条命令；
# make_hard_subset.py 不是幂等的（会重复扫描视频并并发写同一输出目录），
# 所以启动前先探测存活进程，已存在就直接退出。
#
# 用法: build_hard_test.sh [OUT_ROOT] [SPLITS]
set -u

ROOT=/root/rivermind-data
PY=/opt/conda/bin/python
OUT="${1:-${ROOT}/uav_hard_test}"
SPLITS="${2:-test}"

if pgrep -f "make_hard_subset.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING: pid(s)=$(pgrep -f make_hard_subset.py | tr '\n' ' ')"
    echo "已有构建进程在跑，本次不重复启动。"
    exit 0
fi

mkdir -p "${ROOT}/logs"
LOG="${ROOT}/logs/hardsubset_${SPLITS}_$(date +%m%d_%H%M%S).log"

cd "${ROOT}" || exit 1
setsid nohup "${PY}" "${ROOT}/scripts/make_hard_subset.py" \
    --out "${OUT}" --splits ${SPLITS} \
    > "${LOG}" 2>&1 < /dev/null &

echo "LAUNCHED pid=$! log=${LOG}"
echo "OUT=${OUT} SPLITS=${SPLITS}"

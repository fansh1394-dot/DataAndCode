#!/bin/bash
# 在困难子集（单模态可见帧）上评测指定权重，分模态输出 rgb / ir / fuse [/ fuse_ir]。
#
# 幂等守卫：run_remote.ps1 在连接被重置时会重试整条命令；eval_hard_subset.py
# 不是幂等的，重试会起两个评测进程并并发写同一结果 JSON。
#
# 结果 JSON 用 TAG 区分：默认输出路径是 <data.yaml 同目录>/hard_subset_eval.json，
# 多次评测会互相覆盖，故这里显式 --out 到 logs/hard_eval_<TAG>.json。
#
# 用法: eval_hard.sh WEIGHTS [TAG] [BATCH] [DATA_YAML]
set -u

ROOT=/root/rivermind-data
PY=/opt/conda/bin/python
W="${1:?usage: eval_hard.sh WEIGHTS [TAG] [BATCH] [DATA_YAML]}"
TAG="${2:-eval}"
BATCH="${3:-4}"
DATA="${4:-${ROOT}/uav_hard_test/data.yaml}"

if pgrep -f "eval_hard_subset.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING: pid(s)=$(pgrep -f eval_hard_subset.py | tr '\n' ' ')"
    echo "已有评测进程在跑，本次不重复启动。"
    exit 0
fi

mkdir -p "${ROOT}/logs"
LOG="${ROOT}/logs/eval_hard_${TAG}_$(date +%m%d_%H%M%S).log"
OUT="${ROOT}/logs/hard_eval_${TAG}.json"

cd "${ROOT}" || exit 1
setsid nohup "${PY}" -u "${ROOT}/scripts/eval_hard_subset.py" \
    --weights "${W}" \
    --data "${DATA}" \
    --groups --batch "${BATCH}" --workers 2 \
    --out "${OUT}" \
    > "${LOG}" 2>&1 < /dev/null &

echo "LAUNCHED pid=$! log=${LOG}"
echo "WEIGHTS=${W}"
echo "DATA=${DATA}  OUT=${OUT}  BATCH=${BATCH}"

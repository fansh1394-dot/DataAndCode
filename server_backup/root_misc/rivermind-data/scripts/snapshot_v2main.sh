#!/bin/bash
# 打印 v2main 矩阵（N0/S3, batch 32, 100 epochs）的进度快照。
#
# 为什么放服务器端：run_remote.ps1 走 plink bash -s，PowerShell 5 会破坏内联命令里的
# $()、-f1 这类 token（`\$` 不是 PS 的转义符，反引号才是），凡多步逻辑一律落 .sh 执行。
set -u

LOG="${1:-/root/rivermind-data/logs/matrix_v2main_0929_111819.log}"
R=/root/rivermind-data/MutilModel_3485988898/ResTest

echo "--- procs ---"
pgrep -cf train_full.py || echo 0

echo "--- runs ---"
for d in v2_N0_s0 v2_S3_s0; do
    f="${R}/${d}/results.csv"
    if [ -f "${f}" ]; then
        n=$(($(wc -l < "${f}") - 1))
        hdr=$(head -n 1 "${f}")
        # 找出 fuse 头 mAP50-95 所在列号（列名里含 fuse 且以 mAP50-95 结尾）
        col=$(echo "${hdr}" | tr ',' '\n' | grep -n 'metrics/mAP50-95' | grep -i 'fuse' | head -1 | cut -d: -f1)
        [ -z "${col}" ] && col=1
        val=$(tail -n 1 "${f}" | cut -d, -f"${col}")
        echo "${d}: epochs_done=${n} fuse_mAP50-95_col${col}=${val}"
    else
        echo "${d}: (no csv yet)"
    fi
done

echo "--- gpu ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "--- current epoch line ---"
tr '\r' '\n' < "${LOG}" | grep -E '^ +[0-9]+/100' | tail -1

echo "--- errors ---"
tr '\r' '\n' < "${LOG}" | grep -cE 'CUDA out of memory|Traceback'
echo "SNAPSHOT_DONE"
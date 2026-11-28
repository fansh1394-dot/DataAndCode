#!/bin/bash
# v2main 矩阵跑完后的最终汇总：CSV 行数/列数、关键指标、权重文件、DFSC 失败数、报错数。
set -u

LOG="${1:-/root/rivermind-data/logs/matrix_v2main_0929_111819.log}"
R=/root/rivermind-data/MutilModel_3485988898/ResTest

echo "=== CSV ==="
for d in v2_N0_s0 v2_S3_s0; do
    f="${R}/${d}/results.csv"
    echo "-- ${d} --"
    if [ -f "${f}" ]; then
        echo "epochs=$(($(wc -l < "${f}") - 1)) cols=$(head -n 1 "${f}" | awk -F, '{print NF}')"
        echo "header:"; head -n 1 "${f}" | tr ',' '\n' | nl | sed 's/^/    /'
        echo "last row:"; tail -n 1 "${f}" | tr ',' '\n' | nl | sed 's/^/    /'
    else
        echo "MISSING"
    fi
done

echo "=== WEIGHTS ==="
for d in v2_N0_s0 v2_S3_s0; do
    echo "-- ${d} --"
    ls -la "${R}/${d}/weights" 2>&1
done

echo "=== DFSC FAIL (expect 0) ==="
tr '\r' '\n' < "${LOG}" | grep -c 'DFSC 计算失败'

echo "=== OOM/TRACEBACK (expect 0) ==="
tr '\r' '\n' < "${LOG}" | grep -cE 'CUDA out of memory|Traceback'

echo "=== TAIL ==="
tr '\r' '\n' < "${LOG}" | tail -25
echo "SUMMARY_DONE"
#!/bin/bash
# 追查总指标 metrics/mAP50-95(B) 的聚合口径：
#   它是"所有分支取平均"还是"单一分支"，以及 subset 指标如何汇总。
set -u

ROOT=/root/rivermind-data/MutilModel_3485988898
echo "===== 0. 仓库根目录 ====="
ls -1 "$ROOT" 2>/dev/null | head -40

echo
echo "===== 1. 定位可能包含评测/聚合逻辑的 py 文件 ====="
grep -rln "mAP50-95(B)" "$ROOT" --include=*.py 2>/dev/null | head -40

echo
echo "===== 2. 搜索 subset 指标写入点 ====="
grep -rn "subset/" "$ROOT" --include=*.py 2>/dev/null | head -60

echo
echo "===== 3. 搜索分支名与指标汇总关键字 ====="
for kw in "BRANCH_LABEL_KEYS" "fuse_ir" "branch_metrics" "aggregate" "mean(" "over_branches"; do
  echo "--- kw=$kw ---"
  grep -rn "$kw" "$ROOT" --include=*.py 2>/dev/null | head -30
done

echo
echo "===== 4. 结果目录结构 ====="
ls -1 "$ROOT/ResTest/v2_S3_s0" 2>/dev/null
echo "--- N0 ---"
ls -1 "$ROOT/ResTest/v2_N0_s0" 2>/dev/null

echo
echo "===== 5. results.csv 表头（完整）====="
for d in v2_N0_s0 v2_S3_s0; do
  echo "--- $d ---"
  head -1 "$ROOT/ResTest/$d/results.csv" 2>/dev/null | tr ',' '\n' | nl | head -100
done

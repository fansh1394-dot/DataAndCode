#!/bin/bash
# 用 results.csv 做 N0 vs S3 的逐轮对齐对比（避开日志里的进度条噪声）。
set -u
M=/root/rivermind-data/MutilModel_3485988898/ResTest

echo "=== 表头（带列号）==="
head -1 "$M/v2_N0_s0/results.csv" | tr ',' '\n' | cat -n

echo
echo "=== N0 行数=$(($(wc -l < $M/v2_N0_s0/results.csv)-1))  S3 行数=$(($(wc -l < $M/v2_S3_s0/results.csv)-1)) ==="

/opt/conda/bin/python - <<'PY'
import csv, os

M = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(tag):
    p = os.path.join(M, f"v2_{tag}_s0", "results.csv")
    rows = []
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for d in r:
            rows.append({k.strip(): v.strip() for k, v in d.items() if k})
    return rows, list(rows[0].keys())

n0, cols = load("N0")
s3, _ = load("S3")

print("列名:", cols)
print()

# 找出可能的关键列
def num(d, k):
    try:
        return float(d[k])
    except Exception:
        return None

# 打印第 1 行原始，看看命名
print("N0 第 1 行:")
for k in cols:
    print(f"   {k:32s} = {n0[0][k]}")
print()
print("S3 第 40 行:")
for k in cols:
    print(f"   {k:32s} = {s3[-1][k]}")
PY

#!/bin/bash
# 检查 S3 训练进度 + N0/S3 困难子集评测产物是否齐备，用于决定能否直接启动 S3 的困难子集评测。
# 为什么只读：S3 仍在训练，本脚本不触碰训练目录，仅 stat/读取，避免干扰。
set -u
ROOT=/root/rivermind-data
RES="${ROOT}/MutilModel_3485988898/ResTest"

echo "===== 1) S3 训练进度（results.csv 末行 + 行数） ====="
for tag in N0 S3; do
    f="${RES}/v2_${tag}_s0/results.csv"
    if [ -f "$f" ]; then
        echo "[$tag] rows=$(wc -l < "$f")  last_line:"
        tail -1 "$f"
    else
        echo "[$tag] MISSING $f"
    fi
done

echo
echo "===== 2) 训练进程 / GPU ====="
pgrep -af "train.py|yolo" | head -5
echo "--- nvidia-smi ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null

echo
echo "===== 3) S3 best.pt / last.pt 状态 ====="
for w in best last; do
    p="${RES}/v2_S3_s0/weights/${w}.pt"
    if [ -f "$p" ]; then
        stat -c "%n  size=%s  mtime=%y" "$p"
    else
        echo "MISSING $p"
    fi
done

echo
echo "===== 4) S3 的 best.pt 对应第几轮（results.csv 里 best fitness 行） ====="
/opt/conda/bin/python - <<'PY'
import csv, os
p = "/root/rivermind-data/MutilModel_3485988898/ResTest/v2_S3_s0/results.csv"
if not os.path.exists(p):
    print("no results.csv"); raise SystemExit
with open(p) as f:
    rows = list(csv.DictReader(f))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
if not rows:
    print("empty"); raise SystemExit
def g(r, k):
    for kk in r:
        if kk == k:
            return float(r[kk])
    return float("nan")
# 用 mAP50-95(B) 近似 best fitness（该列与 fuse 头一致）
key = None
for k in rows[0]:
    if "mAP50-95(B)" in k:
        key = k; break
print("fitness_key =", key)
if key:
    best = max(rows, key=lambda r: g(r, key))
    print("当前 best epoch =", best["epoch"], " value =", g(best, key))
    print("最新 epoch =", rows[-1]["epoch"], " value =", g(rows[-1], key))
PY

echo
echo "===== 5) 困难子集产物 ====="
ls -la "${ROOT}/uav_hard_test/" 2>/dev/null | head -20
echo "--- data.yaml ---"
cat "${ROOT}/uav_hard_test/data.yaml" 2>/dev/null
echo "--- 图片数 ---"
for d in images/test labels labels_ir; do
    n=$(ls "${ROOT}/uav_hard_test/${d}" 2>/dev/null | wc -l)
    echo "${d}: ${n}"
done

echo
echo "===== 6) 已有困难评测结果 ====="
ls -la "${ROOT}/logs/" 2>/dev/null | grep -iE "hard|eval" | tail -20

echo
echo "===== 7) 磁盘 ====="
df -h "${ROOT}" | tail -2

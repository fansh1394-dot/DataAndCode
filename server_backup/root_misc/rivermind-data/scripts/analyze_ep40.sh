#!/bin/bash
# N0 vs S3 严格同轮次对齐比对 + 配置核对 + 趋势判定。
set -u
PKG=/root/rivermind-data/MutilModel_3485988898

echo "=============== A) 实验配置核对 ==============="
for T in N0 S3; do
    A=$(ls -t $PKG/ResTest/v2_${T}_s0/*/args.yaml $PKG/ResTest/v2_${T}_s0/args.yaml 2>/dev/null | head -1)
    echo "--- $T : $A ---"
    if [ -n "$A" ] && [ -f "$A" ]; then
        grep -E '^(epochs|batch|imgsz|optimizer|lr0|seed|name|model|data|mm_dfs_weight|mm_fusion_rgb_mask_p|mm_fusion_rgb_mask_fill|safe_augment|label_from|route|pair_policy):' "$A" 2>/dev/null
    fi
done

echo
echo "=============== B) 同轮次对齐核心指标 ==============="
/opt/conda/bin/python - <<'PY'
import csv, os

M = "/root/rivermind-data/MutilModel_3485988898/ResTest"

KEYS = [
    ("总/fuse mAP50-95", "metrics/mAP50-95(B)"),
    ("总/fuse recall  ", "metrics/recall(B)"),
    ("总/fuse mAP50   ", "metrics/mAP50(B)"),
    ("rgb mAP50-95    ", "metrics/rgb/metrics/mAP50-95(B)"),
    ("ir  mAP50-95    ", "metrics/ir/metrics/mAP50-95(B)"),
    ("gain_over_rgb   ", "metrics/fusion_gain_over_rgb"),
    ("gain_over_ir    ", "metrics/fusion_gain_over_ir"),
]

def load(tag):
    p = os.path.join(M, f"v2_{tag}_s0", "results.csv")
    d = {}
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v.strip() for k, v in r.items() if k}
            d[int(float(r["epoch"]))] = r
    return d

n0, s3 = load("N0"), load("S3")
n0n, s3n = len(n0), len(s3)
print(f"N0 轮数={n0n}   S3 轮数={s3n}\n")

def g(d, ep, col):
    try:
        return float(d[ep][col])
    except Exception:
        return None

EPS = [1, 5, 10, 15, 20, 25, 30, 35, 40]

for label, col in KEYS:
    print(f"### {label}")
    print(f"{'ep':>4} | {'N0':>9} {'S3':>9} | {'S3-N0':>9}")
    print("-" * 40)
    for ep in EPS:
        if ep not in s3:
            continue
        a, b = g(n0, ep, col), g(s3, ep, col)
        if a is None or b is None:
            continue
        flag = ""
        if col.startswith("metrics/mAP50-95") or "fusion_gain" in col:
            flag = "  ←" if b > a else "  ↓"
        print(f"{ep:>4} | {a:>9.5f} {b:>9.5f} | {b-a:>+9.5f}{flag}")
    print()

print("### 最终对比：S3@40  vs  N0@100(终值)")
print(f"{'指标':<18} {'S3@40':>9} {'N0@100':>9} {'差值':>9}")
print("-" * 50)
for label, col in KEYS:
    b = g(s3, 40, col)
    a = g(n0, n0n, col)
    if a is None or b is None:
        continue
    print(f"{label:<18} {b:>9.5f} {a:>9.5f} {b-a:>+9.5f}")

# N0 自身最优轮（按总 mAP50-95）
best_ep = max(n0, key=lambda e: g(n0, e, "metrics/mAP50-95(B)") or -1)
print(f"\nN0 最优轮 = ep{best_ep}  总 mAP50-95 = {g(n0, best_ep, 'metrics/mAP50-95(B)'):.5f}")
print(f"S3@40       总 mAP50-95 = {g(s3, 40, 'metrics/mAP50-95(B)'):.5f}  "
      f"(差 {g(s3,40,'metrics/mAP50-95(B)') - g(n0,best_ep,'metrics/mAP50-95(B)'):+.5f})")
PY

echo
echo "=============== C) 关键主张指标（困难子集 / 单模态可见帧）==============="
/opt/conda/bin/python - <<'PY'
import csv, os
M = "/root/rivermind-data/MutilModel_3485988898/ResTest"

SUB = [
    ("仅IR帧 ir/only_ir  mAP50-95", "metrics/subset/ir/only_ir/metrics/mAP50-95(B)"),
    ("仅IR帧 ir/only_ir  recall  ", "metrics/subset/ir/only_ir/metrics/recall(B)"),
    ("仅IR帧 ir/only_ir  mAP50   ", "metrics/subset/ir/only_ir/metrics/mAP50(B)"),
    ("仅RGB帧 rgb/only_rgb mAP50-95", "metrics/subset/rgb/only_rgb/metrics/mAP50-95(B)"),
    ("仅RGB帧 rgb/only_rgb recall ", "metrics/subset/rgb/only_rgb/metrics/recall(B)"),
    ("仅RGB帧 fuse/only_rgb mAP50-95", "metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)"),
    ("仅RGB帧 fuse/only_rgb recall", "metrics/subset/fuse/only_rgb/metrics/recall(B)"),
    ("双模态 fuse/both   mAP50-95", "metrics/subset/fuse/both/metrics/mAP50-95(B)"),
    ("双模态 fuse/both   recall  ", "metrics/subset/fuse/both/metrics/recall(B)"),
    ("双模态 ir/both     mAP50-95", "metrics/subset/ir/both/metrics/mAP50-95(B)"),
]

def load(tag):
    d = {}
    with open(os.path.join(M, f"v2_{tag}_s0", "results.csv"), newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v.strip() for k, v in r.items() if k}
            d[int(float(r["epoch"]))] = r
    return d

n0, s3 = load("N0"), load("S3")
def g(d, ep, col):
    try: return float(d[ep][col])
    except Exception: return None

print(f"{'指标':<30} {'N0@40':>9} {'S3@40':>9} {'Δ(同轮)':>9} {'N0@100':>9} {'Δ(vs终值)':>10}")
print("-" * 84)
for label, col in SUB:
    a40, b40 = g(n0, 40, col), g(s3, 40, col)
    a100 = g(n0, max(n0), col)
    if None in (a40, b40, a100):
        continue
    print(f"{label:<30} {a40:>9.5f} {b40:>9.5f} {b40-a40:>+9.5f} {a100:>9.5f} {b40-a100:>+10.5f}")
PY

echo
echo "=============== D) S3 趋势判定（是否仍在上升 / 收敛）==============="
/opt/conda/bin/python - <<'PY'
import csv, os
M = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(tag):
    d = {}
    with open(os.path.join(M, f"v2_{tag}_s0", "results.csv"), newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v.strip() for k, v in r.items() if k}
            d[int(float(r["epoch"]))] = r
    return d

s3, n0 = load("S3"), load("N0")
def g(d, ep, c="metrics/mAP50-95(B)"):
    try: return float(d[ep][c])
    except Exception: return None

def block(d, lo, hi):
    v = [g(d, e) for e in range(lo, hi + 1) if e in d]
    return sum(v) / len(v) if v else None

print("S3 分段均值（总 mAP50-95）:")
prev = None
for lo in range(1, 41, 5):
    hi = min(lo + 4, 40)
    m = block(s3, lo, hi)
    if m is None: continue
    delta = "" if prev is None else f"  (较上段 {m-prev:+.5f})"
    slope = "↑ 仍上升" if prev is None or m > prev else "↓ 回落"
    print(f"  ep{lo:>2}-{hi:<2}: {m:.5f}{delta}   {slope}")
    prev = m

print()
print("N0 同期分段均值（总 mAP50-95）:")
prev = None
for lo in range(1, 41, 5):
    hi = min(lo + 4, 40)
    m = block(n0, lo, hi)
    if m is None: continue
    print(f"  ep{lo:>2}-{hi:<2}: {m:.5f}" + ("" if prev is None else f"  (较上段 {m-prev:+.5f})"))
    prev = m

print()
print("N0 全程分段均值（到 100）:")
for lo in range(1, 101, 10):
    hi = min(lo + 9, 100)
    m = block(n0, lo, hi)
    if m: print(f"  ep{lo:>3}-{hi:<3}: {m:.5f}")

print()
# N0 最后 10 轮是否已平台
m81, m100 = block(n0, 81, 90), block(n0, 91, 100)
print(f"N0 ep81-90={m81:.5f}  ep91-100={m100:.5f}  → {'已平台' if abs(m100-m81)<0.003 else '仍在变化'}")
s36, s40 = block(s3, 36, 40), block(s3, 31, 35)
print(f"S3 ep31-35={s36:.5f}(实为31-35)  ep36-40={s40:.5f}  → {'仍上升' if s40>s36 else '回落'} ({s40-s36:+.5f})")
PY

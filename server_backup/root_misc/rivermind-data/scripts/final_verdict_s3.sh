#!/bin/bash
# final_verdict_s3.sh —— S3 checkpoint 判定：块趋势 / 轮次滞后 / 核心主张 / ETA
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
L=/root/rivermind-data/logs
GL=$L/watch_S3.log
ML=$(ls -t $L/matrix_v2main_*.log | head -1)

echo "############ 1. 进度与 ETA ############"
echo "--- watch 日志里的每轮 checkpoint 时间戳（取末尾 12 条）---"
if [ -f "$GL" ]; then
  grep -a "CKPT_EP" "$GL" | tail -12
else
  echo "(无 $GL)"
fi
echo
echo "--- 训练进程 / GPU / 磁盘 ---"
pgrep -af "train_full.py.*v2_S3_s0" | head -3
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
df -h /root/rivermind-data | tail -1
echo

echo "############ 2. 块趋势与轮次滞后 ############"
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, glob, os
ROOT = os.sys.argv[1]
def load(tag):
    g = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    if not os.path.exists(g): return []
    with open(g, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        return [float(row["metrics/mAP50-95(B)"]) for row in r if row.get("metrics/mAP50-95(B)")]
n0, s3 = load("N0"), load("S3")
print(f"N0: {len(n0)} 轮 末={n0[-1]:.5f} 最优={max(n0):.5f}@ep{n0.index(max(n0))+1}")
print(f"S3: {len(s3)} 轮 末={s3[-1]:.5f} 最优={max(s3):.5f}@ep{s3.index(max(s3))+1}")
print()
def blocks(v, size=5):
    out = []
    for i in range(0, len(v), size):
        ch = v[i:i+size]
        out.append((i+1, i+len(ch), sum(ch)/len(ch)))
    return out
def slope(v, k=5):
    if len(v) < 2*k: return float("nan")
    return sum(v[-k:])/k - sum(v[-2*k:-k])/k
print("=== S3 五轮块均值（总 mAP50-95）===")
bs = blocks(s3)
for a, b, m in bs[-6:]:
    print(f"  ep{a:>3}-{b:<3} mean={m:.5f}")
print(f"  → 最后一块增量 = {slope(s3):+.5f}")
print()
print("=== N0 五轮块均值（总 mAP50-95）===")
bn = blocks(n0)
for a, b, m in bn[-6:]:
    print(f"  ep{a:>3}-{b:<3} mean={m:.5f}")
print(f"  → 最后一块增量 = {slope(n0):+.5f}")
print()
print("=== 同轮次 Δ（S3 − N0，总 mAP50-95）===")
for ep in (5, 10, 15, 20, 25, 30, 35, 40, 41):
    if ep <= len(s3) and ep <= len(n0):
        print(f"  ep{ep:>3}: S3={s3[ep-1]:.5f}  N0={n0[ep-1]:.5f}  Δ={s3[ep-1]-n0[ep-1]:+.5f}")
print()
print("=== 轮次滞后估计：S3 当前值 ≈ N0 第几轮？ ===")
cur = s3[-1]
lag = None
for i, v in enumerate(n0):
    if v >= cur:
        lag = i + 1
        break
print(f"  S3@{len(s3)} = {cur:.5f} → N0 首次达到该值在第 {lag} 轮 （滞后 ≈ {len(s3)-lag} 轮）")
print()
print("=== 收敛速度（同区间增量对比）===")
print(f"  N0 ep15→ep40: {n0[39]-n0[14]:+.5f} ；S3 ep15→ep40: {s3[39]-s3[14]:+.5f}")
print(f"  N0 ep30→ep40: {n0[39]-n0[29]:+.5f} ；S3 ep30→ep40: {s3[29] and s3[39]-s3[29]:+.5f}")
PY
echo
echo "############ 3. 核心主张：only_ir 子集 ############"
/opt/conda/bin/python - "$ML" <<'PY'
import re, sys
raw = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
lines = re.split(r"[\r\n]+", raw)
def kv(ln):
    if ":" not in ln: return {}
    o = {}
    for t in re.split(r"\s+", ln.split(":", 1)[1].strip()):
        if "=" in t:
            k, _, v = t.partition("=")
            try: o[k.strip()] = float(v)
            except ValueError: pass
    return o
h_n0, h_s3 = [], []
for ln in lines:
    if "DualHead" not in ln or "困难子集" not in ln or "mAP" not in ln: continue
    h = kv(ln)
    if not h: continue
    (h_s3 if "fuse_ir/only_ir" in h else h_n0).append(h)
print(f"N0 困难子集行={len(h_n0)}   S3 困难子集行={len(h_s3)}")
print()
def col(rows, k): return [r.get(k, float("nan")) for r in rows]
print("=== N0 的 ir/only_ir 曲线（关键采样点）===")
n0ir = col(h_n0, "ir/only_ir")
print("  " + "  ".join(f"ep{e}:{n0ir[e-1]:.5f}" for e in (10,20,30,40,50,60,70,80,90,96,100) if e <= len(n0ir)))
print(f"  → 峰值 = {max(n0ir):.5f} @ep{n0ir.index(max(n0ir))+1} ；末值 = {n0ir[-1]:.5f}")
print()
print("=== S3 的 ir/only_ir 与 fuse_ir/only_ir（关键采样点）===")
s3ir, s3fir = col(h_s3, "ir/only_ir"), col(h_s3, "fuse_ir/only_ir")
print("  ir : " + "  ".join(f"ep{e}:{s3ir[e-1]:.5f}" for e in (10,20,25,30,35,40) if e <= len(s3ir)))
print("  fir: " + "  ".join(f"ep{e}:{s3fir[e-1]:.5f}" for e in (10,20,25,30,35,40) if e <= len(s3fir)))
print(f"  → fuse_ir 峰值 = {max(s3fir):.5f} @ep{s3fir.index(max(s3fir))+1} ；末值 = {s3fir[-1]:.5f}")
print()
print("=== 三方并列（only_ir 子集, mAP50-95）===")
print(f"  N0 最佳(全100轮)        : {max(n0ir):.5f} @ep{n0ir.index(max(n0ir))+1}")
print(f"  N0 末值(ep100)          : {n0ir[-1]:.5f}")
print(f"  S3@40  ir 分支          : {s3ir[39]:.5f}")
print(f"  S3@40  fuse_ir 分支(主张): {s3fir[39]:.5f}   Δ vs S3-ir = {s3fir[39]-s3ir[39]:+.5f}")
print(f"  S3 最优 fuse_ir         : {max(s3fir):.5f} @ep{s3fir.index(max(s3fir))+1}   Δ vs N0最佳 = {max(s3fir)-max(n0ir):+.5f}")
print()
print("=== Δ = fuse_ir/only_ir − ir/only_ir 逐轮（看是否穿越 0）===")
for i in range(len(s3fir)):
    d = s3fir[i] - s3ir[i]
    mark = "  <== 正" if d > 0 else ""
    if i < 6 or i >= len(s3fir) - 6 or d > 0:
        print(f"  ep{i+1:>3}: Δ={d:+.5f}{mark}")
print()
pos = [i+1 for i in range(len(s3fir)) if s3fir[i] > s3ir[i]]
print(f"  正 Δ 出现的轮次: {pos}")
PY

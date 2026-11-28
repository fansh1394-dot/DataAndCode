#!/bin/bash
# diag_mask.sh —— 定位 S3 总指标落后的机制：rgb mask 是否在拖累 rgb/fuse 分支
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys, math
ROOT = sys.argv[1]
def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f); return list(r.fieldnames), list(r)
C = {t: load(t) for t in ("N0","S3")}
def series(tag, col):
    cols, rows = C[tag]
    if col not in cols: return []
    out=[]
    for row in rows:
        try: out.append(float(row[col]))
        except Exception: out.append(float("nan"))
    return out
def at(tag, col, ep):
    s = series(tag, col)
    return s[ep-1] if 1 <= ep <= len(s) else float("nan")
def blk(s, a, b):
    v=[x for x in s[a-1:b] if not math.isnan(x)]
    return sum(v)/len(v) if v else float("nan")

EP = 71
print("############ 1) 顶层三分支 mAP50-95 轨迹（五轮块，看谁在拖后腿）############")
for br in ("rgb","ir","fuse"):
    col = f"metrics/{br}/metrics/mAP50-95(B)"
    a, b = series("N0", col), series("S3", col)
    print(f"  -- {br} --")
    print(f"     {'窗口':<10} {'N0':>9} {'S3':>9} {'Δ':>9}")
    for s0 in range(1, min(len(a),len(b))+1, 10):
        e0 = min(s0+9, len(a), len(b))
        va, vb = blk(a,s0,e0), blk(b,s0,e0)
        print(f"     ep{s0:>2}-{e0:<3} {va:>9.5f} {vb:>9.5f} {vb-va:>+9.5f}")
    print()

print("############ 2) 子集 mAP50-95 @ep71：N0 vs S3 ############")
SUBS = [
    ("rgb/both",       "rgb"), ("rgb/only_rgb",   "rgb"),
    ("ir/both",        "ir"),  ("ir/only_ir",     "ir"),
    ("fuse/both",      "fuse"),("fuse/only_rgb",  "fuse"),
    ("fuse_ir/both",   "fuse_ir"), ("fuse_ir/only_ir", "fuse_ir"),
]
print(f"  {'子集':<20} {'N0@71':>10} {'S3@71':>10} {'Δ':>10}")
for g, _ in SUBS:
    col = f"metrics/subset/{g}/metrics/mAP50-95(B)"
    a, b = at("N0", col, EP), at("S3", col, EP)
    fa = "  nan  " if math.isnan(a) else f"{a:.5f}"
    fb = "  nan  " if math.isnan(b) else f"{b:.5f}"
    d  = a if False else (b-a)
    fd = "  nan  " if (math.isnan(a) or math.isnan(b)) else f"{d:+.5f}"
    print(f"  {g:<20} {fa:>10} {fb:>10} {fd:>10}")
print()

print("############ 3) 子集 recall @ep71（困难场景召回，论文主张口径）############")
print(f"  {'子集':<20} {'N0@71':>10} {'S3@71':>10} {'Δ':>10}")
for g, _ in SUBS:
    col = f"metrics/subset/{g}/metrics/recall(B)"
    a, b = at("N0", col, EP), at("S3", col, EP)
    fa = "  nan  " if math.isnan(a) else f"{a:.5f}"
    fb = "  nan  " if math.isnan(b) else f"{b:.5f}"
    fd = "  nan  " if (math.isnan(a) or math.isnan(b)) else f"{b-a:+.5f}"
    print(f"  {g:<20} {fa:>10} {fb:>10} {fd:>10}")
print()

print("############ 4) fusion_gain_over_rgb 轨迹（rgb mask 是否伤了融合）############")
for tag in ("N0","S3"):
    s = series(tag, "metrics/fusion_gain_over_rgb")
    print(f"  -- {tag} --")
    for a0 in range(1, len(s)+1, 10):
        e0 = min(a0+9, len(s))
        print(f"     ep{a0:>2}-{e0:<3} 均值={blk(s,a0,e0):+.5f}")
    print(f"     末值={s[-1]:+.5f}  峰值={max(s):+.5f}@ep{s.index(max(s))+1}  最小值={min(s):+.5f}@ep{s.index(min(s))+1}")
    print()
PY

#!/bin/bash
# claim_recall3.sh —— 修正列名后的完整对照：
#   分支列真名 = metrics/{rgb|ir|fuse|fuse_ir}/metrics/{precision|recall|mAP50|mAP50-95}(B)
#   子集列真名 = metrics/subset/{br}/{both|only_rgb|only_ir}/metrics/{...}(B)
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys, math
ROOT = sys.argv[1]

def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)

C = {t: load(t) for t in ("N0", "S3")}

def series(tag, col):
    cols, rows = C[tag]
    if col not in cols: return []
    out = []
    for row in rows:
        try: out.append(float(row[col]))
        except Exception: out.append(float("nan"))
    return out

def g(tag, col, ep):
    """取 tag 的第 ep 轮（1-based），越界返回 nan"""
    s = series(tag, col)
    return s[ep-1] if 1 <= ep <= len(s) else float("nan")

def f(x):
    return "  nan  " if (x is None or (isinstance(x, float) and math.isnan(x))) else f"{x:.5f}"

EP = 40   # 用户口径的"40 轮"
N0N = len(C["N0"][1]); S3N = len(C["S3"][1])
print(f"轮数：N0={N0N}  S3={S3N}（对齐基准 ep{EP}）")
print()

BR = lambda b, m="mAP50-95(B)": f"metrics/{b}/metrics/{m}"
SB = lambda b, s, m="mAP50-95(B)": f"metrics/subset/{b}/{s}/metrics/{m}"

print("############ 1) 顶层总指标（mAP50-95 / mAP50 / recall）############")
for m in ("mAP50-95(B)", "mAP50(B)", "recall(B)"):
    col = f"metrics/{m}"
    a, b = g("N0", col, EP), g("S3", col, EP)
    sa, sb = series("N0", col), series("S3", col)
    print(f"  {m:<12} ep{EP}: N0={f(a)} S3={f(b)} Δ={b-a:+.5f}   |  "
          f"N0最优={max(sa):.5f}@ep{sa.index(max(sa))+1}  S3最优={max(sb):.5f}@ep{sb.index(max(sb))+1}")
print()

print("############ 2) 各分支 mAP50-95（顶层，末轮 / 峰值）############")
print(f"{'分支':<9} {'N0@ep'+str(EP):>10} {'S3@ep'+str(EP):>10} {'Δ':>9}   {'N0峰值@ep':>14} {'S3峰值@ep':>14}")
print("-" * 74)
for br in ("rgb", "ir", "fuse", "fuse_ir"):
    col = BR(br)
    a, b = g("N0", col, EP), g("S3", col, EP)
    sa, sb = series("N0", col), series("S3", col)
    if not sa and not sb:
        continue
    pk = lambda s: "无" if not s else f"{max(s):.5f}@{s.index(max(s))+1}"
    d = (b - a) if (not math.isnan(a) and not math.isnan(b)) else float("nan")
    print(f"{br:<9} {f(a):>10} {f(b):>10} {d:>+9.5f}   {pk(sa):>14} {pk(sb):>14}")
print()

print("############ 3) 融合增益（results.csv 自带列）############")
for col in ("metrics/fusion_gain_over_rgb", "metrics/fusion_gain_over_ir"):
    print(f"### {col}")
    for tag in ("N0", "S3"):
        s = series(tag, col)
        if not s:
            print(f"    {tag:<3} (无)")
            continue
        pk = max(s)
        print(f"    {tag:<3} ep{EP}={s[EP-1]:+.5f}  末值={s[-1]:+.5f}  峰值={pk:+.5f}@ep{s.index(pk)+1}  轮数={len(s)}")
    print()

print("############ 4) 决定性：困难子集 only_ir（论文主张）############")
print(f"{'指标':<26} {'N0@ep'+str(EP):>10} {'S3-ir@ep'+str(EP):>11} {'S3-fuse_ir@ep'+str(EP):>15} {'Δ(主张−N0)':>11}")
print("-" * 78)
rows = [
    ("only_ir  recall",    SB("ir", "only_ir", "recall(B)"),    SB("fuse_ir", "only_ir", "recall(B)")),
    ("only_ir  mAP50",     SB("ir", "only_ir", "mAP50(B)"),     SB("fuse_ir", "only_ir", "mAP50(B)")),
    ("only_ir  mAP50-95",  SB("ir", "only_ir", "mAP50-95(B)"),  SB("fuse_ir", "only_ir", "mAP50-95(B)")),
]
for name, c_n0, c_s3 in rows:
    a, b, c = g("N0", c_n0, EP), g("S3", c_n0, EP), g("S3", c_s3, EP)
    print(f"{name:<26} {f(a):>10} {f(b):>11} {f(c):>15} {c-a:>+11.5f}")
print()

print("    ---- 峰值对比（S3 fuse_ir 峰值 vs N0 ir 峰值 vs S3 ir 峰值）----")
for name, c_n0, c_s3 in rows:
    sa, sb, sc = series("N0", c_n0), series("S3", c_n0), series("S3", c_s3)
    pa = max(sa) if sa else float('nan')
    pb = max(sb) if sb else float('nan')
    pc = max(sc) if sc else float('nan')
    print(f"    {name:<22} N0峰={pa:.5f}(ep{sa.index(pa)+1})  S3-ir峰={pb:.5f}(ep{sb.index(pb)+1})  "
          f"S3-fuse_ir峰={pc:.5f}(ep{sc.index(pc)+1})  Δ峰={pc-pa:+.5f}")
print()

print("############ 5) 融合 vs 单模态（顶层 pct 差，逐轮实时）############")
pairs = [
    ("fuse − rgb",    BR("fuse"),    BR("rgb")),
    ("fuse − ir",     BR("fuse"),    BR("ir")),
    ("fuse_ir − ir",  BR("fuse_ir"), BR("ir")),
    ("fuse_ir − fuse",BR("fuse_ir"), BR("fuse")),
]
print(f"{'对比':<16} {'tag':<4} {'@ep'+str(EP):>9} {'末轮':>9} {'峰值':>9}")
print("-" * 52)
for name, ca, cb in pairs:
    for tag in ("N0", "S3"):
        sa, sb = series(tag, ca), series(tag, cb)
        if not sa or not sb: continue
        n = min(len(sa), len(sb))
        at_ep = (sa[EP-1] - sb[EP-1]) if (len(sa) >= EP and len(sb) >= EP) else float("nan")
        print(f"{name:<16} {tag:<4} {at_ep:>+9.5f} {sa[n-1]-sb[n-1]:>+9.5f} {max(sa)-max(sb):>+9.5f}")
    print()

print("############ 6) 主张 Δ = fuse_ir/only_ir − ir/only_ir（逐轮，S3）############")
ca = SB("fuse_ir", "only_ir", "recall(B)")
cb = SB("ir", "only_ir", "recall(B)")
sa, sb = series("S3", ca), series("S3", cb)
pos = []
for i in range(min(len(sa), len(sb))):
    d = sa[i] - sb[i]
    if d > 0: pos.append(i + 1)
    print(f"    ep{i+1:>3}  ir={sb[i]:.5f}  fuse_ir={sa[i]:.5f}  Δ={d:+.5f}" + ("   <= 转正" if d > 0 else ""))
print(f"    → 正 Δ 轮次: {pos}")
PY

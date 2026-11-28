#!/bin/bash
# claim_recall2.sh —— 补齐"融合是否跑赢单模态 + fusion_gain"的完整输出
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

def f(x):
    return "   nan  " if (x is None or (isinstance(x,float) and math.isnan(x))) else f"{x:.5f}"

print("############ 0) 探列：所有含 gain / fusion 的顶层列 ############")
for tag in ("N0", "S3"):
    cols, _ = C[tag]
    hits = [c for c in cols if ("gain" in c.lower()) or ("fusion" in c.lower())]
    print(f"-- {tag} ({len(cols)} 列) 命中 {len(hits)} 个:")
    for c in hits:
        print(f"     {c}")
    print()

print("############ 1) 融合增益列（若存在）逐轮末值/峰值 ############")
gain_cols = sorted({c for tag in ("N0","S3") for c in C[tag][0] if "gain" in c.lower()})
if not gain_cols:
    print("  (results.csv 中无 gain 列，改用 2) 的逐分支实测差计算)")
else:
    for col in gain_cols:
        print(f"### {col}")
        for tag in ("N0", "S3"):
            s = series(tag, col)
            if not s:
                print(f"    {tag:<3} (无此列)")
                continue
            pk = max(s); idx = s.index(pk)+1
            print(f"    {tag:<3} 峰值={pk:+.5f}@ep{idx}  末值={s[-1]:+.5f}  轮数={len(s)}")
        print()

print("############ 2) 融合 vs 单模态（顶层 mAP50-95，实测差）############")
print(f"{'分支对':<34} {'N0末值':>9} {'S3末值':>9}   {'N0峰值':>9} {'S3峰值':>9}")
print("-" * 78)

PAIRS = [
    ("fuse  - rgb   (mAP50-95)", "metrics/fuse/mAP50-95(B)",    "metrics/rgb/mAP50-95(B)"),
    ("fuse  - ir    (mAP50-95)", "metrics/fuse/mAP50-95(B)",    "metrics/ir/mAP50-95(B)"),
    ("fuse_ir - ir  (mAP50-95)", "metrics/fuse_ir/mAP50-95(B)", "metrics/ir/mAP50-95(B)"),
]
for name, ca, cb in PAIRS:
    for tag in ("N0", "S3"):
        sa, sb = series(tag, ca), series(tag, cb)
        if not sa or not sb:
            print(f"{name:<34} {tag:<3} (缺列)")
            continue
        print(f"{name:<34} {tag:<3} {sa[-1]-sb[-1]:>+9.5f}                "
              f"{max(sa)-max(sb):>+9.5f}")
    print()

print("############ 3) 各分支 mAP50-95 明细（末值 / 峰值@ep）############")
print(f"{'分支':<10} {'N0末值':>9} {'N0峰值':>9}@ep {'S3末值':>9} {'S3峰值':>9}@ep   {'Δ末值':>8}")
print("-" * 76)
for br in ("fuse", "fuse_ir", "rgb", "ir"):
    col = f"metrics/{br}/mAP50-95(B)"
    a, b = series("N0", col), series("S3", col)
    if not a and not b:
        continue
    def pk(s):
        if not s: return (float('nan'), 0)
        m = max(s); return (m, s.index(m)+1)
    pa, ia = pk(a); pb, ib = pk(b)
    dl = (b[-1]-a[-1]) if (a and b) else float('nan')
    print(f"{br:<10} {f(a[-1] if a else None):>9} {f(pa):>9}@{ia:<3} "
          f"{f(b[-1] if b else None):>9} {f(pb):>9}@{ib:<3} {f(dl):>8}")

print()
print("############ 4) 关键：S3 fuse_ir 相对 N0 fuse 的困难子集召回 ############")
def at(tag, col, ep):
    s = series(tag, col)
    return s[ep-1] if 1 <= ep <= len(s) else float('nan')

col_r = "metrics/subset/fuse_ir/only_ir/metrics/recall(B)"
col_rn0 = "metrics/subset/fuse/only_ir/metrics/recall(B)"
col_n0 = "metrics/subset/ir/only_ir/metrics/recall(B)"
s_fi, s_fn0, s_n0 = series("S3", col_r), series("N0", col_rn0), series("N0", col_n0)
print(f"  S3 fuse_ir/only_ir recall : 轮数={len(s_fi)} 峰值={max(s_fi):.5f}@ep{s_fi.index(max(s_fi))+1} 末值={s_fi[-1]:.5f}" if s_fi else "  (S3 无 fuse_ir/only_ir recall)")
print(f"  N0 fuse/only_ir   recall : 轮数={len(s_fn0)} 峰值={max(s_fn0):.5f}@ep{s_fn0.index(max(s_fn0))+1} 末值={s_fn0[-1]:.5f}" if s_fn0 else "  (N0 无 fuse/only_ir recall)")
print(f"  N0 ir/only_ir     recall : 轮数={len(s_n0)} 峰值={max(s_n0):.5f}@ep{s_n0.index(max(s_n0))+1} 末值={s_n0[-1]:.5f}" if s_n0 else "  (N0 无 ir/only_ir recall)")
if s_fi and s_fn0:
    print(f"  → 峰峰值差 (S3 fuse_ir − N0 fuse) = {max(s_fi)-max(s_fn0):+.5f}")
PY

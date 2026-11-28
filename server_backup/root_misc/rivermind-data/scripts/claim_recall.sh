#!/bin/bash
# claim_recall.sh —— 论文主张的决定性指标：困难子集 only_ir 的 recall / mAP50 / mAP50-95
set -u
ROOT=/root/rivermind-data/MutilModel_3485988898
/opt/conda/bin/python - "$ROOT" <<'PY'
import csv, os, sys
ROOT = sys.argv[1]
def load(tag):
    p = os.path.join(ROOT, "ResTest", f"v2_{tag}_s0", "results.csv")
    with open(p, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)
C = {}
for tag in ("N0", "S3"):
    C[tag] = load(tag)

def series(tag, col):
    cols, rows = C[tag]
    if col not in cols: return []
    out = []
    for row in rows:
        try: out.append(float(row[col]))
        except Exception: out.append(float("nan"))
    return out

GROUPS = ["ir/only_ir", "fuse_ir/only_ir", "fuse/both", "ir/both", "fuse/only_rgb", "rgb/only_rgb"]
METRICS = ["recall(B)", "mAP50(B)", "mAP50-95(B)"]

print("############ 困难子集各项：N0(100轮) vs S3(41轮) ############")
print()
for g in GROUPS:
    br = g.split("/")[0]          # ir / fuse_ir / fuse / rgb
    col_tmpl = f"metrics/subset/{g}/metrics/{{m}}"
    has_n0 = col_tmpl.format(m="recall(B)") in C["N0"][0]
    has_s3 = col_tmpl.format(m="recall(B)") in C["S3"][0]
    if not has_n0 and not has_s3:
        continue
    print(f"### {g}   （N0有: {has_n0} / S3有: {has_s3}）")
    for m in METRICS:
        col = col_tmpl.format(m=m)
        sn0, ss3 = series("N0", col), series("S3", col)
        if not sn0 and not ss3:
            print(f"    {m:<12} (无此列)")
            continue
        # 同轮次对齐（取 40 轮，覆盖双方）
        n = min(len(sn0), len(ss3), 41)
        if n >= 1:
            a40, b40 = sn0[n-1], ss3[n-1]
            print(f"    {m:<12} 同轮ep{n}:  N0={a40:.5f}  S3={b40:.5f}  Δ={b40-a40:+.5f}")
        if sn0:
            pk = max(sn0); print(f"    {'':<12} N0峰值={pk:.5f}@ep{sn0.index(pk)+1}  N0末值={sn0[-1]:.5f}")
        if ss3:
            pk = max(ss3); print(f"    {'':<12} S3峰值={pk:.5f}@ep{ss3.index(pk)+1}  S3末值={ss3[-1]:.5f}")
    print()

print("############ 决定性对比：主张分支 vs 基线（同轮 ep40）############")
print()
def at(tag, col, ep):
    s = series(tag, col)
    return s[ep-1] if 1 <= ep <= len(s) else float("nan")

rows = [
    ("only_ir  召回率 recall",    "metrics/subset/ir/only_ir/metrics/recall(B)",
                                  "metrics/subset/fuse_ir/only_ir/metrics/recall(B)"),
    ("only_ir  mAP50",            "metrics/subset/ir/only_ir/metrics/mAP50(B)",
                                  "metrics/subset/fuse_ir/only_ir/metrics/mAP50(B)"),
    ("only_ir  mAP50-95",         "metrics/subset/ir/only_ir/metrics/mAP50-95(B)",
                                  "metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)"),
    ("both     召回率 recall",    "metrics/subset/ir/both/metrics/recall(B)",
                                  "metrics/subset/fuse_ir/both/metrics/recall(B)"),
    ("both     mAP50-95",         "metrics/subset/ir/both/metrics/mAP50-95(B)",
                                  "metrics/subset/fuse_ir/both/metrics/mAP50-95(B)"),
]
print(f"{'指标':<24} {'N0@40':>9} {'S3-ir@40':>9} {'S3-fuse_ir@40':>14} {'Δ(主张-N0)':>11}")
print("-" * 74)
for name, col_n0, col_s3 in rows:
    a = at("N0", col_n0, 40)
    b = at("S3", col_n0, 40)
    c = at("S3", col_s3, 40)
    print(f"{name:<24} {a:>9.5f} {b:>9.5f} {c:>14.5f} {c-a:>+11.5f}")
print()

print("############ 融合是否跑赢单模态（总验证集）############")
print()
for tag in ("N0", "S3"):
    cols, _ = C[tag]
    for pfx, name in (("fuse/", "fuse"), ("fuse_ir/", "fuse_ir")):
        col = f"metrics/{pfx}mAP50-95(B)"
        if col in cols:
            s = series(tag, col)
            print(f"  {tag} {name:<8} 峰值={max(s):.5f}@ep{s.index(max(s))+1} 末值={s[-1]:.5f}")
    for br, name in (("rgb", "rgb"), ("ir", "ir")):
        col = f"metrics/{br}/mAP50-95(B)"
        if col in cols:
            s = series(tag, col)
            print(f"  {tag} {name:<8} 峰值={max(s):.5f}@ep{s.index(max(s))+1} 末值={s[-1]:.5f}")
    g = series(tag, "metrics/fusion_gain_over_rgb") or series(tag, "metrics/fusion_gain_over_ir")
    print()
PY

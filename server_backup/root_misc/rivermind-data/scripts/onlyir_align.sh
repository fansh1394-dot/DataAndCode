#!/bin/bash
# 论文核心：验证集内 only_ir / only_rgb 困难子集的对齐对比（N0 vs S3）
set -u
/opt/conda/bin/python - <<'PY'
import csv, os
R = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(name):
    p = f"{R}/{name}/results.csv"
    with open(p) as f:
        rd = csv.DictReader(f)
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rd]
    return {int(float(r["epoch"])): r for r in rows}

N0, S3 = load("v2_N0_s0"), load("v2_S3_s0")

def g(d, e, col):
    try: return float(d[e][col])
    except Exception: return None

print("===== only_ir 子集（验证集内，论文核心困难场景）mAP50-95 =====")
cols = [
    ("metrics/subset/ir/only_ir/metrics/mAP50-95(B)",     "ir头"),
    ("metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)","fuse_ir头"),
]
cols_n0 = [("metrics/subset/ir/only_ir/metrics/mAP50-95(B)","ir头")]
print(f"{'ep':<5}{'N0-ir':>10}{'S3-ir':>10}{'S3-fuse_ir':>12}{'fi-ir':>10}{'fi-N0ir':>10}")
for e in sorted(S3):
    n0ir = g(N0, e, cols_n0[0][0])
    s3ir = g(S3, e, cols[0][0])
    s3fi = g(S3, e, cols[1][0])
    if n0ir is None or s3ir is None: continue
    fi_ir = (s3fi - s3ir) if s3fi is not None else float('nan')
    fi_n0 = (s3fi - n0ir) if s3fi is not None else float('nan')
    if e % 3 == 0 or e >= 22:
        print(f"{e:<5}{n0ir:>10.4f}{s3ir:>10.4f}{s3fi:>12.4f}{fi_ir:>+10.4f}{fi_n0:>+10.4f}")

print()
print("===== only_ir 子集 召回率（论文主张的核心） =====")
print(f"{'ep':<5}{'N0-ir':>10}{'S3-ir':>10}{'S3-fuse_ir':>12}{'fi-ir':>10}")
for e in sorted(S3):
    if e % 3 == 0 or e >= 22:
        n0 = g(N0, e, "metrics/subset/ir/only_ir/metrics/recall(B)")
        s3 = g(S3, e, "metrics/subset/ir/only_ir/metrics/recall(B)")
        fi = g(S3, e, "metrics/subset/fuse_ir/only_ir/metrics/recall(B)")
        if n0 is None: continue
        print(f"{e:<5}{n0:>10.4f}{s3:>10.4f}{fi:>12.4f}{(fi-s3) if fi else 0:>+10.4f}")

print()
print("===== only_rgb 子集 mAP50-95 / 召回 =====")
print(f"{'ep':<5}{'N0-fuse':>10}{'S3-fuse':>10}{'N0召回':>10}{'S3召回':>10}")
for e in sorted(S3):
    if e % 4 == 0 or e >= 22:
        a = g(N0, e, "metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)")
        b = g(S3, e, "metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)")
        c = g(N0, e, "metrics/subset/fuse/only_rgb/metrics/recall(B)")
        d = g(S3, e, "metrics/subset/fuse/only_rgb/metrics/recall(B)")
        if a is None: continue
        print(f"{e:<5}{a:>10.4f}{b:>10.4f}{c:>10.4f}{d:>10.4f}")

print()
print("===== N0 在 ep24 与最终 ep100 的差值（判断后期空间）=====")
for col, nm in [("metrics/mAP50-95(B)","总"),("metrics/rgb/metrics/mAP50-95(B)","rgb"),
                ("metrics/ir/metrics/mAP50-95(B)","ir"),("metrics/fuse/metrics/mAP50-95(B)","fuse")]:
    a, b = g(N0,24,col), g(N0,100,col)
    print(f"  {nm:<6} ep24={a:.4f}  ep100={b:.4f}  Δ={b-a:+.4f}")
PY

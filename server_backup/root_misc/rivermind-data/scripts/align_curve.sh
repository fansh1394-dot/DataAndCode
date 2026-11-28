#!/bin/bash
# 同轮次对齐对比：N0(100ep) vs S3(24ep) 在相同 epoch 上的指标趋势
set -u
/opt/conda/bin/python - <<'PY'
import csv, os

R = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(name):
    p = f"{R}/{name}/results.csv"
    with open(p) as f:
        rd = csv.DictReader(f)
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rd]
    return {int(float(r["epoch"])): {k.strip(): v.strip() for k, v in r.items()} for r in rows}

N0 = load("v2_N0_s0")
S3 = load("v2_S3_s0")
print(f"N0 epochs={len(N0)}  S3 epochs={len(S3)}")
print()

# 关键对比指标（两者都有的列）
KEY = [
    ("metrics/mAP50-95(B)",        "总体 mAP50-95"),
    ("metrics/rgb/metrics/mAP50-95(B)", "rgb 分支"),
    ("metrics/ir/metrics/mAP50-95(B)",  "ir  分支"),
    ("metrics/fuse/metrics/mAP50-95(B)","fuse 分支"),
    ("metrics/fusion_gain_over_rgb",    "增益 vs RGB"),
    ("metrics/fusion_gain_over_ir",     "增益 vs IR"),
]

pts = [e for e in (1,5,10,15,20,23,24) if e in N0 and e in S3]
print("===== A. 同轮次对齐（N0 vs S3，验证集总体指标）=====")
hdr = f"{'指标':<12}" + "".join(f"{'ep'+str(e):>10}" for e in pts)
print(hdr)
for col, nm in KEY:
    row = f"{nm:<12}"
    for e in pts:
        v = float(S3[e][col]); row += f"{v:>10.4f}"
    print(row)
print()
print(f"{'指标(N0)':<12}" + "".join(f"{'ep'+str(e):>10}" for e in pts))
for col, nm in KEY:
    row = f"{nm:<12}"
    for e in pts:
        v = float(N0[e][col]); row += f"{v:>10.4f}"
    print(row)

print()
print("===== B. 逐 epoch 差值 (S3 - N0)，看是否在收敛 =====")
print(f"{'指标':<12}" + "".join(f"{'ep'+str(e):>10}" for e in pts))
for col, nm in KEY:
    row = f"{nm:<12}"
    for e in pts:
        d = float(S3[e][col]) - float(N0[e][col])
        row += f"{d:>+10.4f}"
    print(row)

print()
print("===== C. S3 独有：fuse_ir 分支 if 存在 =====")
if "metrics/fuse_ir/metrics/mAP50-95(B)" in S3[24]:
    print(f"{'epoch':<8}{'fuse_ir':>10}{'ir':>10}{'差值':>10}{'fuse_ir召回':>12}{'ir召回':>10}")
    for e in sorted(S3):
        if e > 24: break
        fi = float(S3[e]["metrics/fuse_ir/metrics/mAP50-95(B)"])
        ir = float(S3[e]["metrics/ir/metrics/mAP50-95(B)"])
        fir = float(S3[e]["metrics/fuse_ir/metrics/recall(B)"])
        irr = float(S3[e]["metrics/ir/metrics/recall(B)"])
        if e % 2 == 0 or e in (1,23,24):
            print(f"{e:<8}{fi:>10.4f}{ir:>10.4f}{fi-ir:>+10.4f}{fir:>12.4f}{irr:>10.4f}")
else:
    print("  S3 尚无 fuse_ir 列")

print()
print("===== D. N0 收敛曲线（后 30 epoch）看是否已平台 =====")
last = sorted(N0)[-30:]
print(f"{'epoch':<8}{'总mAP':>10}{'rgb':>10}{'ir':>10}{'fuse':>10}{'增益vR':>10}")
for e in last:
    r = N0[e]
    print(f"{e:<8}{float(r['metrics/mAP50-95(B)']):>10.4f}"
          f"{float(r['metrics/rgb/metrics/mAP50-95(B)']):>10.4f}"
          f"{float(r['metrics/ir/metrics/mAP50-95(B)']):>10.4f}"
          f"{float(r['metrics/fuse/metrics/mAP50-95(B)']):>10.4f}"
          f"{float(r['metrics/fusion_gain_over_rgb']):>+10.4f}")
PY

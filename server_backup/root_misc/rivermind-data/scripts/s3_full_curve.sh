#!/bin/bash
# S3 完整收敛曲线 + 与 N0 的差距收敛趋势 + 损失对比 + 外推判断
set -u
/opt/conda/bin/python - <<'PY'
import csv
R = "/root/rivermind-data/MutilModel_3485988898/ResTest"

def load(name):
    with open(f"{R}/{name}/results.csv") as f:
        rd = csv.DictReader(f)
        return {int(float(r["epoch"])): {k.strip(): v.strip() for k, v in r.items()} for r in rd}

N0, S3 = load("v2_N0_s0"), load("v2_S3_s0")
def g(d,e,c):
    try: return float(d[e][c])
    except Exception: return None

print("===== A. S3 全曲线（每 epoch，验证集）=====")
print(f"{'ep':>4}{'总/fuse':>10}{'rgb':>9}{'ir':>9}{'fuse_ir':>10}{'fi-ir':>9}{'增益vR':>9}{'box_loss':>10}")
for e in sorted(S3):
    r = S3[e]
    tot  = g(S3,e,"metrics/mAP50-95(B)")
    rgb  = g(S3,e,"metrics/rgb/metrics/mAP50-95(B)")
    ir   = g(S3,e,"metrics/ir/metrics/mAP50-95(B)")
    fi   = g(S3,e,"metrics/fuse_ir/metrics/mAP50-95(B)")
    gain = g(S3,e,"metrics/fusion_gain_over_rgb")
    bl   = g(S3,e,"train/box_loss_fuse")
    print(f"{e:>4}{tot:>10.4f}{rgb:>9.4f}{ir:>9.4f}{fi:>10.4f}{fi-ir:>+9.4f}{gain:>+9.4f}{bl:>10.4f}")

print()
print("===== B. N0 同期（ep1-27）对照 =====")
print(f"{'ep':>4}{'总/fuse':>10}{'rgb':>9}{'ir':>9}{'增益vR':>9}")
for e in sorted(S3):
    if e in N0:
        print(f"{e:>4}{g(N0,e,'metrics/mAP50-95(B)'):>10.4f}{g(N0,e,'metrics/rgb/metrics/mAP50-95(B)'):>9.4f}"
              f"{g(N0,e,'metrics/ir/metrics/mAP50-95(B)'):>9.4f}{g(N0,e,'metrics/fusion_gain_over_rgb'):>+9.4f}")

print()
print("===== C. 差距收敛趋势（S3-N0 总 mAP）+ 后期增量速度 =====")
ep_ok = sorted(set(S3) & set(N0))
gaps = [(e, g(S3,e,"metrics/mAP50-95(B)") - g(N0,e,"metrics/mAP50-95(B)")) for e in ep_ok]
print("  最近8轮差距:", " ".join(f"ep{e}:{d:+.4f}" for e,d in gaps[-8:]))
# 分段斜率
def slope(vals):
    n=len(vals)
    if n<2: return 0.0
    xs=[i for i in range(n)]; mx=sum(xs)/n; my=sum(vals)/n
    return sum((x-mx)*(y-my) for x,y in zip(xs,vals))/sum((x-mx)**2 for x in xs)
s3v=[g(S3,e,"metrics/mAP50-95(B)") for e in ep_ok]
n0v=[g(N0,e,"metrics/mAP50-95(B)") for e in ep_ok]
print(f"  S3 后10轮斜率 = {slope(s3v[-10:]):+.5f}/ep   N0 同期 = {slope(n0v[-10:]):+.5f}/ep")
# N0 在相同区间的斜率
print(f"  N0 在 ep18-27 斜率 = {slope([g(N0,e,'metrics/mAP50-95(B)') for e in ep_ok if 18<=e<=27]):+.5f}/ep")
print(f"  N0 全程 ep24->100 总增幅 = {g(N0,100,'metrics/mAP50-95(B)')-g(N0,24,'metrics/mAP50-95(B)'):+.4f}")

print()
print("===== D. 最近5轮是否还在提升（S3）=====")
last5 = sorted(S3)[-5:]
for e in last5:
    print(f"  ep{e}: 总={g(S3,e,'metrics/mAP50-95(B)'):.4f} rgb={g(S3,e,'metrics/rgb/metrics/mAP50-95(B)'):.4f}"
          f" ir={g(S3,e,'metrics/ir/metrics/mAP50-95(B)'):.4f} fuse_ir={g(S3,e,'metrics/fuse_ir/metrics/mAP50-95(B)'):.4f}")

print()
print("===== E. 训练损失对比（同期，看 S3 是否学到东西）=====")
print(f"{'ep':>4}{'S3 box':>10}{'N0 box':>10}{'S3 cls':>10}{'N0 cls':>10}")
for e in sorted(S3):
    if e % 5 == 0 or e >= 24:
        print(f"{e:>4}{g(S3,e,'train/box_loss_fuse'):>10.4f}{g(N0,e,'train/box_loss_fuse'):>10.4f}"
              f"{g(S3,e,'train/cls_loss_fuse'):>10.4f}{g(N0,e,'train/cls_loss_fuse'):>10.4f}")
PY

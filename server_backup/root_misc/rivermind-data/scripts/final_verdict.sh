#!/bin/bash
# 最终拼图：子集分解 + fusion_gain 全曲线 + 终值投影
set -u
/opt/conda/bin/python - <<'PY'
import csv
R = "/root/rivermind-data/MutilModel_3485988898/ResTest"
def load(n):
    with open(f"{R}/{n}/results.csv") as f:
        rd = csv.DictReader(f)
        return {int(float(r["epoch"])): {k.strip(): v.strip() for k, v in r.items()} for r in rd}
N0, S3 = load("v2_N0_s0"), load("v2_S3_s0")
def g(d,e,c):
    try: return float(d[e][c])
    except Exception: return None
def show(v, w=9, p=4):
    return f"{v:>{w}.{p}f}" if v is not None else f"{'--':>{w}}"

EP = [10,15,20,23,24,27]
print("===== A. subset/both（占绝对主导）mAP50-95 =====")
print(f"{'ep':>4}{'N0rgb':>9}{'S3rgb':>9}{'N0ir':>9}{'S3ir':>9}{'N0fuse':>9}{'S3fuse':>9}{'S3fi':>9}")
for e in EP:
    print(f"{e:>4}" + "".join(show(g(d,e,c)) for d,c in [
        (N0,"metrics/subset/rgb/both/metrics/mAP50-95(B)"),
        (S3,"metrics/subset/rgb/both/metrics/mAP50-95(B)"),
        (N0,"metrics/subset/ir/both/metrics/mAP50-95(B)"),
        (S3,"metrics/subset/ir/both/metrics/mAP50-95(B)"),
        (N0,"metrics/subset/fuse/both/metrics/mAP50-95(B)"),
        (S3,"metrics/subset/fuse/both/metrics/mAP50-95(B)"),
        (S3,"metrics/subset/fuse_ir/both/metrics/mAP50-95(B)")]))

print()
print("===== B. subset/only_ir（论文困难场景）mAP50-95 | 召回 =====")
print(f"{'ep':>4}{'N0ir':>9}{'S3ir':>9}{'S3fi':>9}{'fi-ir':>9}{'fi-N0ir':>9} |{'N0ir_R':>8}{'S3ir_R':>8}{'S3fi_R':>8}{'fi-ir_R':>9}")
for e in EP:
    a=g(N0,e,"metrics/subset/ir/only_ir/metrics/mAP50-95(B)")
    b=g(S3,e,"metrics/subset/ir/only_ir/metrics/mAP50-95(B)")
    c=g(S3,e,"metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)")
    ar=g(N0,e,"metrics/subset/ir/only_ir/metrics/recall(B)")
    br=g(S3,e,"metrics/subset/ir/only_ir/metrics/recall(B)")
    cr=g(S3,e,"metrics/subset/fuse_ir/only_ir/metrics/recall(B)")
    print(f"{e:>4}{show(a)}{show(b)}{show(c)}{show(c-b,'+',4) if c and b else '   --':>9}{show(c-a,'+',4) if c and a else '   --':>9} |"
          f"{show(ar,8)}{show(br,8)}{show(cr,8)}{show(cr-br,'+',4) if cr and br else '   --':>9}")

print()
print("===== C. subset/only_rgb mAP50-95 | 召回 =====")
print(f"{'ep':>4}{'N0fuse':>9}{'S3fuse':>9}{'N0_R':>8}{'S3_R':>8}")
for e in EP:
    print(f"{e:>4}{show(g(N0,e,'metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)'))}"
          f"{show(g(S3,e,'metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)'))}"
          f"{show(g(N0,e,'metrics/subset/fuse/only_rgb/metrics/recall(B)'),8)}"
          f"{show(g(S3,e,'metrics/subset/fuse/only_rgb/metrics/recall(B)'),8)}")

print()
print("===== D. fusion_gain 全曲线（论文招牌指标）=====")
print(f"{'ep':>4}{'N0_vsRGB':>10}{'S3_vsRGB':>10}{'差':>9}{'N0_vsIR':>10}{'S3_vsIR':>10}")
for e in sorted(S3):
    if e % 5 == 0 or e >= 22:
        a=g(N0,e,"metrics/fusion_gain_over_rgb"); b=g(S3,e,"metrics/fusion_gain_over_rgb")
        c=g(N0,e,"metrics/fusion_gain_over_ir");  d=g(S3,e,"metrics/fusion_gain_over_ir")
        print(f"{e:>4}{show(a,10)}{show(b,10)}{show(b-a,'+',4) if a is not None and b is not None else '   --':>9}{show(c,10)}{show(d,10)}")

print()
print("===== E. 终值投影（以 N0 的后期平台增益为参照）=====")
n0_27, n0_100 = g(N0,27,"metrics/mAP50-95(B)"), g(N0,100,"metrics/mAP50-95(B)")
inc = n0_100 - n0_27
s3_27 = g(S3,27,"metrics/mAP50-95(B)")
print(f"  N0: ep27={n0_27:.4f} -> ep100={n0_100:.4f}  (后期增量 {inc:+.4f})")
print(f"  S3: ep27={s3_27:.4f}  若套用同增幅 -> 预测终值 {s3_27+inc:.4f}  与 N0 终值差 {s3_27+inc-n0_100:+.4f}")
print(f"  当前同轮次差距(ep27) = {s3_27-n0_27:+.4f}")
gaps=[(e, g(S3,e,"metrics/mAP50-95(B)")-g(N0,e,"metrics/mAP50-95(B)")) for e in sorted(set(S3)&set(N0))]
print("  差距序列(每5轮):", " ".join(f"ep{e}:{d:+.4f}" for e,d in gaps if e%5==0 or e==27))
PY

#!/usr/bin/env python3
"""按列名读取 S8a_fix 的进度与关键指标 + 门控正则是否在起作用。"""
import csv
from pathlib import Path

RT = Path("/root/rivermind-data/MutilModel_3485988898/ResTest")
f = RT / "v2_S8a_fix_s0" / "results.csv"
if not f.exists():
    print("results.csv 尚未生成")
    raise SystemExit(0)

rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
print(f"已完成轮数: {len(rows)}")
print()
print("各轮关键指标（fuse loss 为加权后报告值，÷2 得原始值）:")
print(f"{'ep':>4} {'cls_fuse':>10} {'cls_fuse/2':>11} {'box_fuse':>10} {'fuse_map':>10} {'rgb_map':>9} {'ir_map':>9} {'fuse_ir_map':>12} {'gain_rgb':>10}")
for r in rows:
    cf = float(r["train/cls_loss_fuse"])
    print(f"{r['epoch']:>4} {cf:>10.4f} {cf/2:>11.4f} {float(r['train/box_loss_fuse']):>10.4f} "
          f"{float(r['metrics/fuse/metrics/mAP50-95(B)']):>10.5f} "
          f"{float(r['metrics/rgb/metrics/mAP50-95(B)']):>9.5f} "
          f"{float(r['metrics/ir/metrics/mAP50-95(B)']):>9.5f} "
          f"{float(r['metrics/fuse_ir/metrics/mAP50-95(B)']):>12.5f} "
          f"{float(r['metrics/fusion_gain_over_rgb']):>10.5f}")

print()
print("对照：S6a 同轮次（无 L_gate）")
f6 = RT / "v2_S6a_s0" / "results.csv"
r6 = {int(x["epoch"]): x for x in csv.DictReader(f6.open(encoding="utf-8-sig"))}
for r in rows:
    ep = int(r["epoch"])
    if ep in r6:
        print(f"  ep{ep}: S8a_fix fuse={float(r['metrics/fuse/metrics/mAP50-95(B)']):.5f}  "
              f"S6a fuse={float(r6[ep]['metrics/fuse/metrics/mAP50-95(B)']):.5f}")

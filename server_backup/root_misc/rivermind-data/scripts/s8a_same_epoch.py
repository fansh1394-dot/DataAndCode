#!/usr/bin/env python3
"""同轮次对比 S8a vs S6a：排除「缩放伪影」后是否还有真实差异。"""
import csv
from pathlib import Path

RT = Path("/root/rivermind-data/MutilModel_3485988898/ResTest")


def load(run):
    return {int(r["epoch"]): r for r in csv.DictReader((RT / run / "results.csv").open(encoding="utf-8-sig"))}


s8 = load("v2_S8a_s0")
s6 = load("v2_S6a_s0")

print("同轮次对比（S8a 的 fuse loss 已除以 w=2.0 还原为原始值）")
print(f"{'ep':>4} | {'S8a boxf(raw)':>14} {'S6a boxf':>9} | {'S8a clsf(raw)':>14} {'S6a clsf':>9} | "
      f"{'S8a fumap':>10} {'S6a fumap':>10} | {'S8a gain_rgb':>12} {'S6a gain_rgb':>12}")
for ep in (5, 10, 15, 20, 25, 30, 35, 40):
    if ep not in s8 or ep not in s6:
        continue
    a, b = s8[ep], s6[ep]
    print(f"{ep:>4} | {float(a['train/box_loss_fuse'])/2:>14.4f} {float(b['train/box_loss_fuse']):>9.4f} | "
          f"{float(a['train/cls_loss_fuse'])/2:>14.4f} {float(b['train/cls_loss_fuse']):>9.4f} | "
          f"{float(a['metrics/fuse/metrics/mAP50-95(B)']):>10.5f} {float(b['metrics/fuse/metrics/mAP50-95(B)']):>10.5f} | "
          f"{float(a['metrics/fusion_gain_over_rgb']):>12.5f} {float(b['metrics/fusion_gain_over_rgb']):>12.5f}")

print()
print("关键判据（同轮次 ep40）")
a, b = s8[40], s6[40]
print(f"  S8a fuse mAP50-95 = {float(a['metrics/fuse/metrics/mAP50-95(B)']):.5f}")
print(f"  S6a fuse mAP50-95 = {float(b['metrics/fuse/metrics/mAP50-95(B)']):.5f}")
print(f"  差 = {float(a['metrics/fuse/metrics/mAP50-95(B)']) - float(b['metrics/fuse/metrics/mAP50-95(B)']):+.5f}")
print()
print("  S8a fuse_ir/only_ir = {:.5f}".format(float(a['metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)'])))
print("  S6a fuse_ir/only_ir = {:.5f}".format(float(b['metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)'])))
print()
print("  S8a fuse/only_rgb  = {:.5f}".format(float(a['metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)'])))
print("  S6a fuse/only_rgb  = {:.5f}".format(float(b['metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)'])))
print()
print("S8a 原始(未除权) fuse mAP 与 S6a 同轮: 上面 fumap 列即真实 mAP（mAP 不受 w 影响）")

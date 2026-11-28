#!/usr/bin/env python3
"""S8a 根因定位：按列名精确读取 results.csv，横向对比各实验。"""
import csv, sys
from pathlib import Path

RT = Path("/root/rivermind-data/MutilModel_3485988898/ResTest")
RUNS = ["v2_N0_s0", "v2_S3_s0", "v2_S5_s0", "v2_S6a_s0", "v2_S7_s0", "v2_S8a_s0"]

LOSS_KEYS = [
    "train/box_loss_rgb", "train/cls_loss_rgb",
    "train/box_loss_ir", "train/cls_loss_ir",
    "train/box_loss_fuse", "train/cls_loss_fuse",
    "train/box_loss_fuse_ir", "train/cls_loss_fuse_ir",
]
MAP_KEYS = [
    "metrics/rgb/metrics/mAP50-95(B)",
    "metrics/ir/metrics/mAP50-95(B)",
    "metrics/fuse/metrics/mAP50-95(B)",
    "metrics/fuse_ir/metrics/mAP50-95(B)",
    "metrics/fusion_gain_over_rgb",
    "metrics/fusion_gain_over_ir",
    "metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)",
    "metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)",
]

print("=" * 100)
print("A. 各实验末轮 loss（train 端）—— 判断融合分支是否异常")
print("=" * 100)
hdr = ["run", "ep"] + [k.replace("train/", "") for k in LOSS_KEYS]
print("  ".join(f"{h:>13}" for h in hdr))
for r in RUNS:
    f = RT / r / "results.csv"
    if not f.exists():
        continue
    rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
    last = rows[-1]
    def gv(k):
        v = last.get(k)
        return f"{float(v):.4f}" if v not in (None, "") else "—"
    cells = [f"{r:>13}", f"{last['epoch']:>13}"] + [f"{gv(k):>13}" for k in LOSS_KEYS[:6]]
    print("  ".join(cells))

print()
print("=" * 100)
print("B. 各实验末轮 mAP（验证端）")
print("=" * 100)
hdr = ["run", "ep", "rgb", "ir", "fuse", "fuse_ir", "gain_rgb", "gain_ir", "fuse_ir/only_ir", "fuse/only_rgb"]
print("  ".join(f"{h:>15}" for h in hdr))
for r in RUNS:
    f = RT / r / "results.csv"
    if not f.exists():
        continue
    rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
    last = rows[-1]
    def gv(k):
        v = last.get(k)
        return f"{float(v):.5f}" if v not in (None, "") else "—"
    cells = [f"{r:>15}", f"{last['epoch']:>15}"] + [f"{gv(k):>15}" for k in MAP_KEYS]
    print("  ".join(cells))

print()
print("=" * 100)
print("C. S8a 完整 loss 轨迹（每 4 轮）")
print("=" * 100)
f = RT / "v2_S8a_s0" / "results.csv"
rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
print(f"{'ep':>4} {'cls_rgb':>9} {'cls_ir':>9} {'cls_fuse':>9} {'cls_fuse_ir':>11} {'box_fuse':>9} {'dfl_fuse':>9}")
for row in rows:
    ep = int(row["epoch"])
    if ep == 1 or ep % 4 == 0:
        print(f"{ep:>4} {float(row['train/cls_loss_rgb']):>9.4f} {float(row['train/cls_loss_ir']):>9.4f} "
              f"{float(row['train/cls_loss_fuse']):>9.4f} {float(row['train/cls_loss_fuse_ir']):>11.4f} "
              f"{float(row['train/box_loss_fuse']):>9.4f} {float(row['train/dfl_loss_fuse']):>9.4f}")

print()
print("=" * 100)
print("D. S8a 的 lr 调度（判断是否异常）")
print("=" * 100)
for row in rows[:3] + rows[-3:]:
    print(f"  ep={row['epoch']:>3}  lr/pg0={row.get('lr/pg0','?')}  lr/pg1={row.get('lr/pg1','?')}  lr/pg2={row.get('lr/pg2','?')}")

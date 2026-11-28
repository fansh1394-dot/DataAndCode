#!/usr/bin/env python3
"""判定 S8a fuse loss 异常是否为 w_fuse=2.0 的缩放伪影。"""
import csv
from pathlib import Path

RT = Path("/root/rivermind-data/MutilModel_3485988898/ResTest")


def last_row(run):
    rows = list(csv.DictReader((RT / run / "results.csv").open(encoding="utf-8-sig")))
    return rows[-1], len(rows)


s8, n8 = last_row("v2_S8a_s0")
s6, n6 = last_row("v2_S6a_s0")
s3, n3 = last_row("v2_S3_s0")
n0, n0n = last_row("v2_N0_s0")

print("S8a (w_fuse=2.0) 末轮 ep=%s:" % s8["epoch"])
for k in ("train/box_loss_fuse", "train/cls_loss_fuse", "train/dfl_loss_fuse"):
    raw = float(s8[k])
    print(f"  {k:24s} 报告值={raw:8.4f}  除以 w(2.0)={raw/2:8.4f}")

print()
print("对照组 fuse 原始 loss（w_fuse 均=1.0）：")
for name, row in (("S6a(gated,w=1)", s6), ("S3(reliable,w=1)", s3), ("N0(concat,w=1)", n0)):
    print(f"  {name:20s} box_fuse={float(row['train/box_loss_fuse']):.4f}  cls_fuse={float(row['train/cls_loss_fuse']):.4f}")

print()
diff = abs(float(s8["train/box_loss_fuse"]) / 2 - float(s6["train/box_loss_fuse"]))
print(f"判定：S8a/2 与 S6a 的 box_fuse 差 = {diff:.4f}")
print("结论：", "缩放伪影，非 bug（S8a 的 fuse loss 报告值 = 原始值 × 2.0）" if diff < 0.3 else "存在真实异常，需进一步排查")

print()
print(f"S8a 已完成轮数={n8}  S6a={n6}  S3={n3}  N0={n0n}")
print("S8a 未跑完 100 轮 →", n8 < 100)

#!/usr/bin/env python3
"""汇总所有实验的最终指标 + 配置摘要，为「待执行/可丢弃」清单提供依据。"""
import csv, json
from pathlib import Path

RT = Path("/root/rivermind-data/MutilModel_3485988898/ResTest")

RUNS = [
    "v2_N0_s0", "v2_S3_s0", "v2_A4_s0", "v2_S4_s0", "v2_S5_s0",
    "v2_S6a_s0", "v2_S7_s0", "v2_S8a_s0",
    "abl_A0-2_dual_head_dfs", "abl_B1-1_dual_ir_head", "abl_B1-2_modal_dropout",
    "_stopped_v2_N0_s0_ep3",
]
# 不同运行的关键配置差异
CONFIG = {
    "v2_N0_s0": "dual-fusion(Concat), dfs=0, mask=0 — 朴素三头基线",
    "v2_S3_s0": "reliable, dfs=0.1, mask=0.2 — 凸组合+屏蔽",
    "v2_A4_s0": "reliable, dfs=0.1, mask=0.1 — 中断ep40",
    "v2_S4_s0": "reliable, dfs=0.1, mask=0.5 — 中断ep60",
    "v2_S5_s0": "reliable, dfs=0.1, mask=0.3 — 完成100ep",
    "v2_S6a_s0": "gated, dfs=0.1, mask=0 — 门控残差",
    "v2_S7_s0": "gated, dfs=0.1, mask=0.2, distill=1.0 — 中断ep70",
    "v2_S8a_s0": "gated, dfs=0.1, mask=0.2, w_fuse=2.0 — 中断ep40",
    "abl_A0-2_dual_head_dfs": "Concat, dfs=0.5, ep150 — 中断ep50",
    "abl_B1-1_dual_ir_head": "b1(4头), dfs=0.5, ep150 — 中断ep90",
    "abl_B1-2_modal_dropout": "b1(4头), modal_dropout — 仅ep4",
    "_stopped_v2_N0_s0_ep3": "N0 早期试跑 — 仅ep3",
}


def last_row(run):
    f = RT / run / "results.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
    return rows[-1] if rows else None


print("=" * 130)
print("全部实验现状汇总（末轮）")
print("=" * 130)
print(f"{'run':<26}{'ep':>4}{'fuse':>9}{'rgb':>9}{'ir':>9}{'fuse_ir':>9}{'gain_rgb':>10}"
      f"{'onlyIR_fir':>11}{'onlyRGB_fuse':>13}{'final':>7}  配置")
for r in RUNS:
    row = last_row(r)
    if row is None:
        print(f"{r:<26} {'—':>4}  (无 results.csv)")
        continue
    fv = "Y" if (RT / r / "final_validation.json").exists() else "N"
    def g(k):
        v = row.get(k)
        return f"{float(v):.5f}" if v not in (None, "") else "—"
    print(f"{r:<26}{row['epoch']:>4}{g('metrics/fuse/metrics/mAP50-95(B)'):>9}"
          f"{g('metrics/rgb/metrics/mAP50-95(B)'):>9}{g('metrics/ir/metrics/mAP50-95(B)'):>9}"
          f"{g('metrics/fuse_ir/metrics/mAP50-95(B)'):>9}{g('metrics/fusion_gain_over_rgb'):>10}"
          f"{g('metrics/subset/fuse_ir/only_ir/metrics/mAP50-95(B)'):>11}"
          f"{g('metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)'):>13}{fv:>7}  {CONFIG.get(r,'')}")

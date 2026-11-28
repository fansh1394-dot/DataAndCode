"""Summarize v2 experiment runs and aggregate random seeds.

For each v2 experiment/seed run, select the epoch with the highest main
mAP50-95 and write both per-run and mean/std CSV tables.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUN_RE = re.compile(r"^v2_(?P<experiment>[A-Za-z]\d+)_s(?P<seed>\d+)$")
MAIN_METRIC = "metrics/mAP50-95(B)"

#: P0（C2）：论文主表并列报告的四列（缺列以 "—" 占位，不参与选优）。
#: 选优 epoch 仍用 MAIN_METRIC（fuse fitness 口径），保持与既有 best.pt 一致。
REPORT_METRICS = (
    "metrics/mAP50-95(B)",                        # fuse 主坐标
    "metrics/fuse_ir/metrics/mAP50-95(B)",        # 融合 IR 坐标
    "metrics/fusion_dual_coord_hm",               # 复合主指标（C2 新增）
    "metrics/hard/fuse_ir/only_ir_mAP50-95",      # 困难子集：融合 IR 坐标
    "metrics/hard/ir/only_ir_mAP50-95",           # 困难子集：IR 头
    "metrics/hard/fuse/only_rgb_mAP50-95",        # 困难子集：融合 RGB 坐标
)


def as_float(value):
    try:
        number = float(str(value).strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def read_best(path: Path) -> dict | None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    metric_key = MAIN_METRIC if MAIN_METRIC in rows[0] else next(
        (k for k in rows[0] if k.strip() == MAIN_METRIC), None
    )
    if metric_key is None:
        raise KeyError(f"{path}: missing {MAIN_METRIC}")
    valid = [(as_float(row.get(metric_key)), row) for row in rows]
    valid = [(score, row) for score, row in valid if score is not None]
    return max(valid, key=lambda item: item[0])[1] if valid else rows[-1]


def metric_columns(rows: list[dict]) -> list[str]:
    keys = set()
    for row in rows:
        for key, value in row.items():
            if key and key.strip().startswith("metrics/") and as_float(value) is not None:
                keys.add(key.strip())
    return sorted(keys)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "MutilModel_3485988898" / "ResTest"),
        help="directory containing v2 experiment/seed run folders",
    )
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "v2_results"))
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    per_run = []
    for result_csv in sorted(runs_root.glob("v2_*_s*/results.csv")):
        match = RUN_RE.match(result_csv.parent.name)
        if not match:
            continue
        best = read_best(result_csv)
        if best is None:
            continue
        row = {
            "experiment": match.group("experiment"),
            "seed": int(match.group("seed")),
            "run": result_csv.parent.name,
            "results_csv": str(result_csv.resolve()),
            **{(k.strip() if k else k): v for k, v in best.items()},
        }
        per_run.append(row)

    if not per_run:
        print(f"No v2 runs found under {runs_root}")
        return 1

    metrics = metric_columns(per_run)
    per_run_columns = ["experiment", "seed", "run", "results_csv", "epoch", *metrics]
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "per_run_best.csv", per_run, per_run_columns)

    aggregate = []
    for experiment in sorted({r["experiment"] for r in per_run}):
        group = [r for r in per_run if r["experiment"] == experiment]
        summary = {"experiment": experiment, "n_seeds": len(group)}
        for metric in metrics:
            values = [as_float(r.get(metric)) for r in group]
            values = [v for v in values if v is not None]
            if not values:
                continue
            summary[f"{metric} mean"] = statistics.fmean(values)
            summary[f"{metric} std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate.append(summary)

    aggregate_columns = ["experiment", "n_seeds"]
    for metric in metrics:
        aggregate_columns.extend((f"{metric} mean", f"{metric} std"))
    write_csv(out_dir / "aggregate_mean_std.csv", aggregate, aggregate_columns)

    print(f"Wrote {len(per_run)} run summaries to {out_dir / 'per_run_best.csv'}")
    print(f"Wrote {len(aggregate)} experiment aggregates to {out_dir / 'aggregate_mean_std.csv'}")
    print("\nMain metric:")
    for row in aggregate:
        mean = row.get(f"{MAIN_METRIC} mean")
        std = row.get(f"{MAIN_METRIC} std")
        if mean is not None:
            print(f"  {row['experiment']}: {mean:.5f} ± {std:.5f} (n={row['n_seeds']})")

    # P0（C2）：论文主表口径 —— 复合主指标 + 困难子集并列。
    # 注意：results.csv 未必包含 C2 新增列（旧 run 无此键），缺失时打 "—" 而非 0。
    print("\n论文主表（并列口径，缺列显示 —）:")
    header = ["experiment", *[m.split("/")[-1].replace("metrics/", "") for m in REPORT_METRICS]]
    print("  " + "  ".join(f"{h:>22}" for h in header))
    for row in aggregate:
        cells = [f"{row['experiment']:>22}"]
        for metric in REPORT_METRICS:
            mean = row.get(f"{metric} mean")
            cells.append(f"{mean:>22.5f}" if mean is not None else f"{'—':>22}")
        print("  " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

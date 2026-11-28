"""Print or launch the reproducible Anti-UAV300 v2 experiment matrix.

The script intentionally does not start long GPU jobs by default.  Use
``--print-only`` for a dry run, then pass ``--launch`` in a GPU environment.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "MutilModel_3485988898" / "train_full.py"


def experiments(data: str, epochs: int, batch: int, imgsz: int, workers: int, seed: int):
    common = [sys.executable, str(TRAIN), "--route", "A", "--label-from", "dual",
              "--data", data, "--epochs", str(epochs), "--batch", str(batch),
              "--imgsz", str(imgsz), "--workers", str(workers), "--seed", str(seed),
              "--safe-augment"]
    suffix = f"_s{seed}"
    return [
        ("N0", common + ["--config", "dual-fusion", "--name", "v2_N0" + suffix]),
        ("N1", common + ["--config", "dual-fusion", "--name", "v2_N1" + suffix, "--mm-modal-dropout", "0.3"]),
        ("N2", common + ["--config", "dual-fusion", "--name", "v2_N2" + suffix, "--mm-fusion-rgb-mask", "0.3"]),
        ("N3", common + ["--config", "dual-fusion", "--name", "v2_N3" + suffix, "--mm-modal-dropout", "0.3", "--mm-fusion-rgb-mask", "0.3"]),
        ("S1", common + ["--config", "dual-fusion-b1", "--name", "v2_S1" + suffix]),
        ("S2", common + ["--config", "dual-fusion-b1", "--name", "v2_S2" + suffix, "--mm-dfs-weight", "0.1"]),
        ("S3", common + ["--config", "dual-fusion-reliable", "--name", "v2_S3" + suffix, "--mm-dfs-weight", "0.1", "--mm-fusion-rgb-mask", "0.2"]),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="v2 data.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0],
                    help="random seeds; formal paper runs should use: --seeds 0 1 2")
    ap.add_argument("--only", nargs="*", help="only run selected IDs, e.g. N0 S3")
    ap.add_argument("--print-only", action="store_true", help="only print commands (default)")
    ap.add_argument("--launch", action="store_true", help="launch commands sequentially")
    args = ap.parse_args()
    if args.launch and args.print_only:
        ap.error("--launch and --print-only are mutually exclusive")
    selected = set(args.only or [])
    jobs = []
    for seed in args.seeds:
        for name, cmd in experiments(args.data, args.epochs, args.batch, args.imgsz, args.workers, seed):
            if not selected or name in selected:
                jobs.append((name, seed, cmd))
    for name, seed, cmd in jobs:
        print(f"[{name}/seed={seed}] {shlex.join(cmd)}")
    if not args.launch:
        return 0
    for name, seed, cmd in jobs:
        print(f"\n=== launching {name} seed={seed} ===", flush=True)
        result = subprocess.run(cmd, cwd=str(ROOT))
        if result.returncode:
            print(f"[{name}/seed={seed}] failed with exit code {result.returncode}; stopping matrix", file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

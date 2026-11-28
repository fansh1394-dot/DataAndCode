"""One-command gate before launching Anti-UAV300 v2 experiments.

This script stops at the first failed stage.  It does not start training.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = ROOT / "MutilModel_3485988898"


def run(title: str, command: list[str], cwd: Path = ROOT) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(" ".join(str(x) for x in command), flush=True)
    result = subprocess.run(command, cwd=str(cwd))
    if result.returncode:
        raise SystemExit(f"FAILED: {title} (exit={result.returncode})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, help="exported v2 dataset root")
    ap.add_argument("--data", default=None, help="data.yaml; defaults to <data-root>/data.yaml")
    ap.add_argument("--pair-samples", type=int, default=50)
    ap.add_argument("--skip-model-build", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    data_yaml = Path(args.data) if args.data else data_root / "data.yaml"

    run(
        "1/4 Dataset metadata contract",
        [sys.executable, str(ROOT / "scripts/test_non_aligned_contract.py"), "--data-root", str(data_root)],
    )
    run(
        "2/4 RGB/IR/dual-label preflight",
        [
            sys.executable,
            str(MODEL_ROOT / "tools/preflight_train.py"),
            "--data",
            str(data_yaml),
            "--skip-weights",
            "--pair-samples",
            str(args.pair_samples),
        ],
        cwd=MODEL_ROOT,
    )
    runtime_cmd = [sys.executable, str(MODEL_ROOT / "scripts/test_v2_non_aligned_runtime.py")]
    if args.skip_model_build:
        runtime_cmd.append("--skip-model-build")
    run("3/4 Runtime loss/validator/model smoke tests", runtime_cmd, cwd=MODEL_ROOT)
    run(
        "4/4 Experiment matrix dry run",
        [
            sys.executable,
            str(ROOT / "scripts/run_experiment_matrix.py"),
            "--data",
            str(data_yaml),
            "--epochs",
            "2",
            "--batch",
            "2",
            "--workers",
            "2",
            "--only",
            "N0",
            "S3",
            "--print-only",
        ],
    )
    print("\nPASS: v2 dataset and code contracts are ready for a 2-epoch GPU smoke run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

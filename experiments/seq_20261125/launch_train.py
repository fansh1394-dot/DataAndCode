"""新协议训练入口：构建模型前固定种子，原 YOLO26 工程及历史权重不改动。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--seq-method", choices=("baseline", "scale-v2", "selective-distill", "joint"), default="baseline")
    method, remaining = ap.parse_known_args()
    proj = Path(os.environ["MM_PROJ"])
    os.chdir(proj)
    sys.path.insert(0, str(proj))
    from ultralytics.utils.torch_utils import init_seeds

    seed = int(remaining[remaining.index("--seed") + 1])
    init_seeds(seed, deterministic=True)
    print(f"[seq-v1] before-model initialization seed={seed}; method={method.seq_method}", flush=True)
    from seq_data_contract import install as install_data_contract

    install_data_contract()
    if "--mm-async-geo-p" in remaining and float(remaining[remaining.index("--mm-async-geo-p") + 1]) > 0:
        from seq_geo import install as install_geo

        install_geo()
    if method.seq_method != "baseline":
        from seq_methods import install

        install(method.seq_method)
    import train_v26

    sys.argv = [str(proj / "train_v26.py"), *remaining]
    return train_v26.main()


if __name__ == "__main__":
    raise SystemExit(main())

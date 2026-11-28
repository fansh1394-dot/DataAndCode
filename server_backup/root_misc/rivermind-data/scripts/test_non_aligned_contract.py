"""Dependency-light checks for the v2 data contract.

This script validates exported metadata without importing torch/Ultralytics, so
it can run on a workstation before a GPU environment is prepared.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def check_split(root: Path, split: str) -> tuple[int, dict[str, int]]:
    rgb = {p.stem for p in (root / "images" / split).glob("*") if p.is_file()}
    ir = {p.stem for p in (root / "images_ir" / split).glob("*") if p.is_file()}
    lr = {p.stem for p in (root / "labels" / split).glob("*.txt")}
    li = {p.stem for p in (root / "labels_ir" / split).glob("*.txt")}
    if not rgb:
        raise AssertionError(f"{split}: no RGB images")
    if rgb != ir:
        raise AssertionError(f"{split}: RGB/IR stems differ: rgb-only={len(rgb-ir)}, ir-only={len(ir-rgb)}")
    if not rgb <= lr or not rgb <= li:
        raise AssertionError(f"{split}: missing label files rgb={len(rgb-lr)} ir={len(rgb-li)}")
    payload = json.loads((root / "metadata" / f"{split}.json").read_text(encoding="utf-8"))
    frames = payload.get("frames", payload)
    if set(frames) != rgb:
        raise AssertionError(f"{split}: metadata/image stems differ")
    counts = {k: 0 for k in ("both", "only_rgb", "only_ir", "background")}
    for stem, rec in frames.items():
        vr, vi = bool(rec.get("valid_rgb", True)), bool(rec.get("valid_ir", True))
        kind = rec.get("kind")
        expected = "both" if vr and vi else "only_rgb" if vr else "only_ir" if vi else "background"
        if kind != expected:
            raise AssertionError(f"{split}/{stem}: kind={kind!r}, expected={expected!r}")
        counts[expected] += 1
    return len(rgb), counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    root = Path(args.data_root)
    total = 0
    for split in ("train", "val", "test"):
        n, counts = check_split(root, split)
        total += n
        print(f"{split}: {n} frames; {counts}")
    print(f"PASS: {total} frames satisfy RGB/IR/metadata contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

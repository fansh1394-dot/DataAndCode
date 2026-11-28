"""Check graph compatibility, pretrained mapping, and zero-residual identity."""

import argparse
from pathlib import Path

import torch
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    detection = root / "source/RGB-T OD"
    import sys
    sys.path.insert(0, str(detection))
    from models.yolo_test import Model
    from utils.torch_utils import intersect_dicts

    fixed = detection / "models/p2_variants/m3fd_p2_fixed.yaml"
    gate = detection / "models/p2_variants/m3fd_p2_gate.yaml"
    stock = detection / "models/ssf/M3FD/yolov5l_share_SSF_M3FD.yaml"
    with fixed.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config.get("p2_detail_mode") != "fixed":
        raise RuntimeError("Fixed P2 config mode mismatch")

    device = torch.device("cuda:0")
    torch.manual_seed(3407)
    base = Model(str(stock), ch=3, nc=6).to(device).eval()
    torch.manual_seed(3407)
    variant = Model(str(fixed), ch=3, nc=6).to(device).eval()
    base_state, variant_state = base.state_dict(), variant.state_dict()
    shared = set(base_state) & set(variant_state)
    if not shared or any(base_state[k].shape != variant_state[k].shape for k in shared):
        raise RuntimeError("Stock checkpoint tensor mapping changed")
    if any(not torch.equal(base_state[k], variant_state[k]) for k in shared):
        raise RuntimeError("Stock initialization changed outside the P2 residual")

    weights = root / "weights/yolov5l.pt"
    checkpoint = torch.load(weights, map_location="cpu")
    source_state = checkpoint["model"].float().state_dict()
    transferred = intersect_dicts(source_state, variant_state, exclude=("anchor",))
    shifted = dict(transferred)
    for key, value in transferred.items():
        shifted[key[:6] + str(int(key[6]) + 10) + key[7:]] = value
    p2_only = [k for k in variant_state if ".p2_detail." in k]
    if not p2_only or any(k in shifted for k in p2_only):
        raise RuntimeError("Pretrained transfer boundary is not explicit")
    if not transferred:
        raise RuntimeError("No pretrained tensors were transferred")
    rgb_backbone = [key for key in transferred if key.startswith(tuple(f"model.{i}." for i in range(10)))]
    expected_ir = [key[:6] + str(int(key[6]) + 10) + key[7:] for key in rgb_backbone]
    if not rgb_backbone or not all(key in variant_state for key in expected_ir):
        raise RuntimeError("RGB-to-IR pretrained key mapping changed")

    torch.manual_seed(3407)
    rgb = torch.rand(1, 3, 64, 64, device=device)
    ir = torch.rand_like(rgb)
    with torch.inference_mode():
        expected = base(rgb, ir)
        actual = variant(rgb, ir)
    for left, right in zip(expected[:2], actual[:2]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    print(f"P2 smoke passed: {len(shared)} shared tensors identical; "
          f"{len(transferred)} pretrained tensors map; zero-residual outputs identical.")


if __name__ == "__main__":
    main()

"""Run one CUDA training step on a paired image and its original labels."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("LLVIP", "M3FD"), default="M3FD")
    parser.add_argument("--variant", choices=("stock", "center", "spatial", "match"), default="stock")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this one-batch smoke check")
    torch.cuda.set_device(0)
    free_mib = torch.cuda.mem_get_info()[0] // 2**20
    print("GPU:", torch.cuda.get_device_name(0), "free MiB:", free_mib, flush=True)
    if free_mib < 4096:
        raise RuntimeError("At least 4096 MiB of free GPU memory is required for this check")

    sys.path.insert(0, str(root / "source/RGB-T OD"))
    from models.yolo_test import Model
    from models import yolo_test
    from utils.loss import ComputeLoss
    yolo_test.Model.info = lambda self, *a, **k: None

    base = {"LLVIP": "models/ssf/LLVIP/yolov5l_share_SSF_FLIR.yaml", "M3FD": "models/ssf/M3FD/yolov5l_share_SSF_M3FD.yaml"}[args.dataset]
    cfg = root / "source/RGB-T OD" / base
    if args.variant != "stock":
        cfg = root / "source/RGB-T OD" / f"models/p3_variants/{args.dataset.lower()}_p3_{args.variant}.yaml"
    model = Model(str(cfg)).to("cuda").train()
    model.hyp = yaml.safe_load((root / "source/RGB-T OD/data/hyp.scratch.yaml").read_text())
    model.gr = 1.0
    criterion = ComputeLoss(model)
    side = 64
    data = root / "data" / args.dataset
    label = next(path for path in sorted((data / "labels/train").glob("*.txt")) if path.stat().st_size)
    suffix = ".jpg" if args.dataset == "LLVIP" else ".png"

    def load(modality):
        with Image.open(data / modality / "train" / label.with_suffix(suffix).name) as image:
            pixels = np.array(image.convert("RGB").resize((side, side), Image.Resampling.BILINEAR))
        return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=torch.float32) / 255

    rgb, ir = load("visible"), load("infrared")
    targets = torch.tensor([[0.0, *map(float, line.split())] for line in label.read_text().splitlines()], dtype=torch.float32, device="cuda")
    outputs = model(rgb, ir)
    loss, components = criterion(outputs, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("Detector loss is non-finite")
    loss.backward()
    torch.cuda.synchronize()
    if args.variant != "stock":
        layer = model.model[20]
        if layer.local.out_project.weight.grad is None or not layer.local.out_project.weight.grad.abs().sum():
            raise RuntimeError("P3 residual received no gradient")
    print({"dataset": args.dataset, "variant": args.variant, "side": side, "loss": float(loss.detach()), "loss_components": components.detach().cpu().tolist(), "allocated_mib": torch.cuda.max_memory_allocated() // 2**20, "reserved_mib": torch.cuda.max_memory_reserved() // 2**20}, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""门控诊断（只读，不训练）：直接加载 S6a best.pt，在真实 val 前向里统计
每层 GatedReliabilityFusion 的门控 g 统计量，判定门控是否退化（g→0）。

判据：
  - gate_mean ≈ 0.5            -> 门控中性，未偏置
  - gate_mean << 0.5（如 <0.2）-> 门控塌缩到"关闭 IR"，fused≈rgb（退化）
  - gate_mean >> 0.5（如 >0.8）-> 门控偏向 IR
同时给出 g 的分位数，区分「整体偏低」还是「个别像素拉低」。
"""
import sys, os, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import types

PROJ = "/root/rivermind-data/MutilModel_3485988898"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-batches", type=int, default=80)
    args = ap.parse_args()

    sys.path.insert(0, PROJ)
    os.chdir(PROJ)

    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLOMultiModalImageDataset
    from ultralytics.nn.mm.gated_fusion import GatedReliabilityFusion
    from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator
    from ultralytics.utils.patches import torch_load
    import pathlib, yaml
    from pathlib import Path

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    # PosixPath 兼容（Linux 侧权重）
    _ow = getattr(pathlib, "WindowsPath", None)
    if hasattr(pathlib, "WindowsPath"):
        pathlib.WindowsPath = pathlib.PosixPath
    try:
        ckpt = torch_load(str(args.weights), map_location="cpu", weights_only=False)
    finally:
        if _ow is not None:
            pathlib.WindowsPath = _ow
    model = ckpt.get("model") or ckpt.get("ema")
    model = model.to(device).float().eval()
    inner = model.model

    # 找到所有 GatedReliabilityFusion 层，挂 hook 抓 gate
    layers = [i for i, m in enumerate(inner) if isinstance(m, GatedReliabilityFusion)]
    print("GatedReliabilityFusion 层:", layers)

    stats = {i: [] for i in layers}

    def make_hook(idx):
        def hook(module, inp, out):
            # 重算 gate 以获取逐像素分布（forward 内的 self.last_gate_mean 已被 detach 汇总）
            with torch.no_grad():
                xs = inp[0]
                rgb, ir = xs
                rgb2, ir2 = module.rgb_proj(rgb), module.ir_proj(ir)
                pair = torch.cat((rgb2, ir2), dim=1)
                raw = module.offset(pair).tanh() * module.max_offset
                b, _, h, w = raw.shape
                base = module._base_grid(b, h, w, pair.device, pair.dtype)
                rg = (base + raw[:, 0:2].permute(0, 2, 3, 1)).clamp(-1, 1)
                ig = (base + raw[:, 2:4].permute(0, 2, 3, 1)).clamp(-1, 1)
                rw = F.grid_sample(rgb2, rg, mode="bilinear", align_corners=True, padding_mode="border")
                iw = F.grid_sample(ir2, ig, mode="bilinear", align_corners=True, padding_mode="border")
                g = torch.sigmoid(module.gate(torch.cat((rw, iw), dim=1)))
                stats[idx].append(g.flatten().float().cpu())
        return hook

    handles = [inner[i].register_forward_hook(make_hook(i)) for i in layers]

    # 数据
    data_path = Path(args.data)
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_path.parent)
    val_sub = str(cfg.get("val", "images/val"))
    hyp = get_cfg()
    for k, v in (("mosaic", 0.0), ("mixup", 0.0), ("cutmix", 0.0), ("copy_paste", 0.0),
                 ("mm_rgb_albu_enable", False), ("mm_x_non_geo_enable", False)):
        setattr(hyp, k, v)
    for _k in ("cache", "cache_ir"):
        cfg.pop(_k, None)
    ds = YOLOMultiModalImageDataset(
        img_path=str(root / "images" / val_sub.split("/")[-1]),
        data=cfg, x_modality="ir", imgsz=args.imgsz,
        augment=False, hyp=hyp, rect=False, cache=False,
    )
    loader = build_dataloader(ds, batch=args.batch, workers=args.workers, shuffle=False, rank=-1)

    # 复用验证器的 preprocess，确保喂给模型的多模态输入与评测路径一致
    v = DualHeadDetectionValidator(
        dataloader=None, save_dir=Path("/root/rivermind-data/logs"),
        args=get_cfg(), _callbacks={},
    )

    nb = 0
    for batch in loader:
        batch = v.preprocess(batch)
        x = batch["img"]
        # 输入可能是 list/tuple [rgb, ir] 或单个张量，统一搬到 device 并转 float
        if isinstance(x, (list, tuple)):
            x = [t.to(device).float() if torch.is_tensor(t) else t for t in x]
        elif torch.is_tensor(x):
            x = x.to(device).float()
        with torch.no_grad():
            model(x)
        nb += 1
        if nb >= args.max_batches:
            break
    for h in handles:
        h.remove()

    print("\n" + "=" * 70)
    print("门控 g 统计（基准前向，真实 val 图像）")
    print("=" * 70)
    print(f"  {'layer':<8}{'n_pix':>12}{'mean':>9}{'std':>8}{'p10':>8}{'p50':>8}{'p90':>8}")
    for i in layers:
        if not stats[i]:
            print(f"  L{i:<6} (无数据)")
            continue
        g = torch.cat(stats[i])
        # 逐像素张量可能上亿，quantile 会 OOM；随机子采样 100 万个足够刻画分布
        if g.numel() > 1_000_000:
            idx = torch.randint(0, g.numel(), (1_000_000,))
            gs = g[idx]
        else:
            gs = g
        q = torch.quantile(gs, torch.tensor([0.1, 0.5, 0.9]))
        print(f"  L{i:<6}{g.numel():>12d}{g.mean().item():>9.4f}{g.std().item():>8.4f}"
              f"{q[0].item():>8.4f}{q[1].item():>8.4f}{q[2].item():>8.4f}")
    print("\n判读：gate_mean≈0.5 为中性；<<0.5 表示门控塌缩到关闭 IR（退化）")


if __name__ == "__main__":
    main()

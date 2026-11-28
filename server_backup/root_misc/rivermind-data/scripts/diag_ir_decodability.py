# -*- coding: utf-8 -*-
"""融合颈「可解码性」探针：区分伪融合根因是 (a) 监督问题 还是 (b) 特征问题。

问题背景
--------
S6a 探针证明：融合头在 drop_rgb_term / ir_only 下都塌到 ~0（IR 半边不可用）。
这有两种可能根因：
  (a) 监督问题：融合颈的 IR 半支路**仍携带**目标信息，只是 fuse 头没被监督去用它
      -> 方案 B（加 IR 一致性/drop-RGB 监督）有望奏效
  (b) 特征问题：融合颈的 IR 半支路**已丢失**可解码的目标信息（对齐/特征本身坏了）
      -> 加监督也没用，得先修对齐/特征

判别方法（零训练、只推理 + 一个线性探针）
----------------------------------------
在真实 val 图像上前向，抽取融合颈的三组特征并做全局平均池化(GAP)：
  F_rgb : 融合节点输入列表的索引0（RGB 半边，融合前）
  F_ir  : 融合节点输入列表的索引1（IR  半边，融合前）
  F_out : 融合节点输出（融合后）
对每个位置构造二值标签 y = 「该 GAP 网格点是否落在任一 GT 框内」。

然后各训一个**线性**分类器（逻辑回归）预测 y，比较三者 AUC：
  - 若 F_ir 的 AUC 明显 > 0.5（且接近 F_rgb）-> IR 半边**可解码** -> 根因(a) 监督问题
  - 若 F_ir 的 AUC ≈ 0.5（接近随机）      -> IR 半边**不可解码** -> 根因(b) 特征问题

补充对照：也用 ir 头（对 IR 标签）的 neck 特征 F_ir_neck 作参考——
若它可解码而融合颈的 F_ir 不可解码，则说明问题出在「融合颈把 IR 搅坏了」。

用法：
  python diag_ir_decodability.py \
      --weights ResTest/v2_S6a_s0/weights/best.pt \
      --data /root/rivermind-data/uav_data_v2/data.yaml \
      --max-batches 60 --out /root/rivermind-data/logs/ir_decode.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main() -> int:
    ap = argparse.ArgumentParser(description="融合颈 IR 半支路可解码性探针")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-batches", type=int, default=60)
    ap.add_argument("--grid", type=int, default=8, help="把特征图切成 grid×grid 区域，每个区域一个样本")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    root = None
    for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (p / "train_full.py").exists() and (p / "ultralytics").is_dir():
            root = p
            break
    if root is None:
        root = Path("/root/rivermind-data/MutilModel_3485988898")
    sys.path.insert(0, str(root))
    import os
    os.chdir(root)

    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLOMultiModalImageDataset
    from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator
    from ultralytics.utils.patches import torch_load
    import pathlib, yaml
    from pathlib import Path as P

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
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
    stride = int(model.stride.max()) if hasattr(model, "stride") else 32

    # 融合节点层（与 diag_fusion_attribution 一致）
    from ultralytics.nn.mm.reliable_fusion import ReliabilityAwareFusion
    try:
        from ultralytics.nn.mm.gated_fusion import GatedReliabilityFusion
    except Exception:
        GatedReliabilityFusion = None
    FUSE_LAYERS = [i for i, m in enumerate(inner)
                   if isinstance(m, ReliabilityAwareFusion)
                   or (GatedReliabilityFusion is not None and isinstance(m, GatedReliabilityFusion))]
    if not FUSE_LAYERS:
        print("[错误] 未找到 ReliabilityAwareFusion / GatedReliabilityFusion 层")
        return 1
    L = FUSE_LAYERS[0]                      # 用 P3 级（最细）融合节点做探针
    print(f"融合节点层: {FUSE_LAYERS}；可解码性探针使用 L{L}（P3，最高分辨率）")

    # 抓取：融合节点的输入([rgb_half, ir_half]) 与 输出
    feat = {"rgb": None, "ir": None, "out": None}

    def hook(module, inputs, output):
        xs = inputs[0]
        if isinstance(xs, (list, tuple)) and len(xs) == 2 and all(torch.is_tensor(t) for t in xs):
            feat["rgb"] = xs[0].detach()
            feat["ir"] = xs[1].detach()
        feat["out"] = output.detach() if torch.is_tensor(output) else None
        return output

    h = inner[L].register_forward_hook(hook)

    # 数据
    data_path = P(args.data)
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    droot = P(cfg.get("path") or data_path.parent)
    val_sub = str(cfg.get("val", "images/val"))
    hyp = get_cfg()
    for k, v in (("mosaic", 0.0), ("mixup", 0.0), ("cutmix", 0.0), ("copy_paste", 0.0),
                 ("mm_rgb_albu_enable", False), ("mm_x_non_geo_enable", False)):
        setattr(hyp, k, v)
    for _k in ("cache", "cache_ir"):
        cfg.pop(_k, None)
    ds = YOLOMultiModalImageDataset(
        img_path=str(droot / "images" / val_sub.split("/")[-1]),
        data=cfg, x_modality="ir", imgsz=args.imgsz,
        augment=False, hyp=hyp, rect=False, cache=False,
    )
    loader = build_dataloader(ds, batch=args.batch, workers=args.workers, shuffle=False, rank=-1)
    v = DualHeadDetectionValidator(dataloader=None, save_dir=P("/root/rivermind-data/logs"),
                                   args=get_cfg(), _callbacks={})

    def gap_grid(t):
        """[B,C,H,W] -> [B*G*G, C] 的网格池化特征，并返回每格的归一化中心(x,y)。"""
        B, C, H, W = t.shape
        G = args.grid
        g = F.adaptive_avg_pool2d(t, (G, G))        # [B,C,G,G]
        feat_vec = g.permute(0, 2, 3, 1).reshape(B, G * G, C).reshape(-1, C)  # [B*G*G, C]
        ys = (torch.arange(G, device=t.device) + 0.5) / G
        xs = (torch.arange(G, device=t.device) + 0.5) / G
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        centers = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1)        # [G*G, 2] 归一化
        centers = centers.unsqueeze(0).expand(B, -1, -1).reshape(-1, 2)        # [B*G*G, 2]
        return feat_vec.float().cpu().numpy(), centers.cpu().numpy()

    X = {"rgb": [], "ir": [], "out": []}
    Y = []
    nb = 0
    for batch in loader:
        batch_v = v.preprocess(batch)
        x = batch_v["img"]
        if isinstance(x, (list, tuple)):
            x = [t.to(device).float() if torch.is_tensor(t) else t for t in x]
        elif torch.is_tensor(x):
            x = x.to(device).float()
        with torch.no_grad():
            model(x)
        # GT 框（归一化 xywh），collate 后为 [N,4] + batch_idx [N]
        bi = batch_v.get("batch_idx")
        bx = batch_v.get("bboxes")
        if bi is None or bx is None or len(bx) == 0:
            nb += 1
            if nb >= args.max_batches:
                break
            continue
        bi = bi.view(-1).cpu().numpy()
        bx = bx.view(-1, 4).cpu().numpy()          # 归一化 cx,cy,w,h
        for name, t in (("rgb", feat["rgb"]), ("ir", feat["ir"]), ("out", feat["out"])):
            if t is None:
                continue
            fv, centers = gap_grid(t)              # [B*G*G, C], [B*G*G, 2]
            B = t.shape[0]
            # 每格的 GT 标签：该格中心是否落在任一 GT 框内
            lab = np.zeros((B * args.grid * args.grid,), dtype=np.int64)
            for b in range(B):
                mask = (bi == b)
                if not mask.any():
                    continue
                boxes = bx[mask]                   # [n,4] norm cx,cy,w,h
                cb = centers[b * args.grid * args.grid:(b + 1) * args.grid * args.grid]
                for (cx, cy, w, hh) in boxes:
                    x0, y0 = cx - w / 2, cy - hh / 2
                    x1, y1 = cx + w / 2, cy + hh / 2
                    inside = ((cb[:, 0] >= x0) & (cb[:, 0] <= x1) &
                              (cb[:, 1] >= y0) & (cb[:, 1] <= y1))
                    lab[b * args.grid * args.grid:(b + 1) * args.grid * args.grid][inside] = 1
            X[name].append(fv)
            if name == "rgb":
                Y.append(lab)
        nb += 1
        if nb >= args.max_batches:
            break
    h.remove()

    if not Y:
        print("[错误] 未采集到任何样本")
        return 1

    Y = np.concatenate(Y)
    print(f"\n采集 {Y.shape[0]} 个网格样本，正样本(GT 框内)占比 = {Y.mean():.3f}")
    if Y.mean() < 1e-3 or Y.mean() > 1 - 1e-3:
        print("[警告] 正负样本极度不均衡，探针 AUC 可能不稳")

    # 简单线性探针：闭式最小二乘（带 L2 正则）-> 用 AUC 评估
    from numpy.linalg import lstsq

    def auc(y, s):
        """计算 AUC（Mann-Whitney U）。"""
        y = y.astype(np.float64); s = s.astype(np.float64)
        pos, neg = s[y == 1], s[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        # 秩和法
        order = np.argsort(np.concatenate([pos, neg]))
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(pos) + len(neg) + 1)
        r_pos = ranks[:len(pos)].sum()
        return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

    def probe(fv):
        # 标准化 + L2 正则最小二乘二分类
        mu, sd = fv.mean(0, keepdims=True), fv.std(0, keepdims=True) + 1e-6
        Z = (fv - mu) / sd
        Za = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
        target = np.where(Y == 1, 1.0, -1.0).astype(np.float64)
        lam = 1e-2
        A = Za.T @ Za + lam * np.eye(Za.shape[1])
        b = Za.T @ target
        w = lstsq(A, b, rcond=None)[0]
        score = Za @ w
        return auc(Y, score)

    res = {name: probe(np.concatenate(X[name])) for name in ("rgb", "ir", "out") if X[name]}
    print("\n" + "=" * 70)
    print("融合颈特征「目标存在性」线性可解码性（AUC，0.5=随机）")
    print("=" * 70)
    for name in ("rgb", "ir", "out"):
        if name in res:
            tag = {"rgb": "RGB 半边(融合前)", "ir": "IR  半边(融合前)", "out": "融合输出(融合后)"}[name]
            print(f"  {tag:<20} AUC = {res[name]:.4f}")
    print("\n判读：")
    if "ir" in res:
        if res["ir"] > 0.65 and ("rgb" not in res or res["ir"] > res["rgb"] - 0.10):
            print("  IR 半边 AUC 明显 > 0.5 且接近 RGB -> 根因(a) 监督问题；方案 B 有望奏效")
        elif res["ir"] < 0.55:
            print("  IR 半边 AUC ≈ 0.5 -> 根因(b) 特征问题；加监督作用有限，需先修对齐/特征")
        else:
            print("  IR 半边 AUC 介于两者之间 -> 部分可解码，方案 B 或部分有效")

    if args.out:
        out = P(args.out)
        try:
            out.write_text(json.dumps({"AUC": res, "n_samples": int(Y.shape[0]),
                                       "pos_ratio": float(Y.mean()), "fuse_layer": L},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n  结果已保存: {out}")
        except OSError as e:
            print(f"\n  [提示] 无法写入 {out}：{e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""跨域评估：把在 D:/uav_data（Anti-UAV300）上训练的模型放到 UAV-CB 上评测，
量化「域内指标 vs 跨域指标」的落差，并按背景场景拆解失效模式。

为什么不直接复用 eval_hard_subset.py
------------------------------------
``eval_hard_subset.py`` 面向「单模态可见的困难帧」，它的报数口径与结论形态
是为「模态失效时融合是否更稳」设计的。本脚本面向「换了一个数据集」，需要额外产出：

  1) 域内 / 跨域两张表 + 两者的差值（泛化落差），这是毕设里的一个发现点
  2) 跨域集内按背景场景拆解（UAV-CB 的 building/cloud/ground/powerline/vegetation）
  3) 多 split 合并评测（UAV-CB 整块未参与训练，val+test 可合起来当测试集用）

batch 切片等共用逻辑直接从 ``eval_hard_subset`` 导入，避免两份实现漂移。

数据前提
--------
跨域集必须与训练集**物理隔离**（本脚本默认用 D:/uav_data_ucb）。
若把 UAV-CB 的 train 混进训练，它的 val/test 就不再是「没见过的域」，
跨域评估会失真。

用法
----
    # 只做跨域（UAV-CB 的 val+test 合并）
    python scripts/eval_cross_domain.py --weights ResTest/best.pt

    # 域内 + 跨域一起跑，直接得到落差表
    python scripts/eval_cross_domain.py --weights ResTest/best.pt \
        --indomain-data D:/uav_data/data.yaml

    # 指定输出
    python scripts/eval_cross_domain.py --weights ResTest/best.pt \
        --out ResTest/cross_domain_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_hard_subset import _subset_batch, find_repo_root  # noqa: E402

# 评测口径：与 eval_hard_subset.py 保持一致，便于两份结果互相参照
VAL_ARGS = {
    "conf": 0.001, "iou": 0.7, "max_det": 300, "single_cls": False,
    "agnostic_nms": False, "task": "detect", "split": "val", "half": False,
    "plots": False, "save_json": False, "val": True, "verbose": False,
    "mode": "val",
}

# 分组键 = 文件名主干的第一段。
#   UAV-CB      building_1_000001 -> building      （5 类背景场景）
#   Anti-UAV300 20190925_..._0001 -> 20190925      （拍摄日期）
GROUP_TOKEN_INDEX = 0


def allow_readonly_dataset_cache() -> None:
    """把数据集缓存写入降级为「尽力而为」，让只读挂载的数据集也能评测。

    ultralytics 扫完标签后会无条件把 ``*.cache`` / ``*.cache_ir`` 写回标签目录。
    当数据集位于只读挂载点或受限目录时，这一步抛 ``PermissionError`` 会直接中断
    评测；但扫描结果此时已在内存里，写缓存失败不该影响指标计算。
    """
    import ultralytics.data.dataset as ds
    from ultralytics.utils import LOGGER

    orig = ds.save_dataset_cache_file
    if getattr(orig, "_cd_safe", False):
        return

    def _safe(prefix, path, x, version):
        try:
            return orig(prefix, path, x, version)
        except (PermissionError, OSError) as e:
            LOGGER.warning(
                f"数据集缓存写入失败（{type(e).__name__}），已跳过，不影响本次评测：{path}")

    _safe._cd_safe = True
    ds.save_dataset_cache_file = _safe


def load_model(weights: Path, device: torch.device):
    """加载 ckpt 得到可前向的模型。

    两个已知坑（与 eval_hard_subset.py 同源）：
      - ultralytics ckpt 里 ``ckpt["model"]`` 常为 None，真实权重在 ``ckpt["ema"]``
      - Linux 保存的 ckpt 含 PosixPath，Windows 加载需临时替换
    """
    import pathlib

    from ultralytics.utils.patches import torch_load

    orig_posix = pathlib.PosixPath
    pathlib.PosixPath = getattr(pathlib, "WindowsPath", orig_posix)
    try:
        try:
            ckpt = torch_load(str(weights), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch_load(str(weights), map_location="cpu")
    finally:
        pathlib.PosixPath = orig_posix

    model = ckpt.get("model") or ckpt.get("ema")
    if model is None:
        raise SystemExit(f"[错误] {weights} 中既无 'model' 也无 'ema'，取不到权重")
    if not hasattr(model, "model"):
        raise SystemExit(f"[错误] 取到的对象无 .model 属性（{type(model).__name__}），不是检测模型")
    return model.to(device).float().eval(), ckpt.get("epoch")


def read_data_yaml(data_path: Path):
    """读 data.yaml，返回 (cfg, root)。"""
    import yaml

    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_path.parent)
    if not root.exists():
        raise SystemExit(f"[错误] data.yaml 里的 path 不存在：{root}")
    return cfg, root


def build_loader(cfg: dict, root: Path, split: str, imgsz: int, batch: int, workers: int):
    """按 split 构建多模态验证集与 dataloader（关掉全部增强，保证评测可复现）。"""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLOMultiModalImageDataset

    img_dir = root / "images" / split
    if not img_dir.is_dir():
        raise SystemExit(f"[错误] 找不到图像目录：{img_dir}")

    hyp = get_cfg()
    for k, v in (("mosaic", 0.0), ("mixup", 0.0), ("cutmix", 0.0), ("copy_paste", 0.0),
                 ("mm_rgb_albu_enable", False), ("mm_x_non_geo_enable", False)):
        setattr(hyp, k, v)

    ds = YOLOMultiModalImageDataset(
        img_path=str(img_dir), data=cfg, x_modality="ir", imgsz=imgsz,
        augment=False, hyp=hyp, rect=False, cache=False,
    )
    loader = build_dataloader(ds, batch=batch, workers=workers, shuffle=False, rank=-1)
    return ds, loader


def new_validator(args_dict: dict, cfg: dict, device: torch.device, model, dataloader=None):
    """建一个分模态评测器（每个分组需要独立一套指标累加器）。"""
    from ultralytics.nn.mm.dual_val import DualHeadDetectionValidator

    v = DualHeadDetectionValidator(dataloader=dataloader, save_dir=None, args=dict(args_dict))
    v.data = cfg
    v.device = device
    v.training = False
    v.args.plots = False
    v.init_metrics(model)
    v.jdict = []
    return v


def run_domain(model, device, cfg: dict, root: Path, splits, imgsz: int, batch: int,
               workers: int, tag: str, limit_batches: int = 0):
    """在一个数据集上评测，返回 (每分支总体指标, 每分组每分支 mAP50-95, 总帧数)。

    ``limit_batches`` > 0 时每个 split 只跑前若干批（调试用，结果不完整）。
    """
    from ultralytics.nn.mm.dual_val import BRANCH_LABEL_KEYS

    vargs = dict(VAL_ARGS)
    vargs.update({"imgsz": imgsz, "batch": batch, "workers": workers,
                  "device": str(device), "data": str(root / "data.yaml")})

    v = None
    group_v: dict = {}
    n_total = 0

    for split in splits:
        ds, loader = build_loader(cfg, root, split, imgsz, batch, workers)
        print(f"  [{tag}] split={split}  帧数 {len(ds)}")
        if v is None:
            v = new_validator(vargs, cfg, device, model, dataloader=loader)

        for bi, batch_data in enumerate(loader):
            batch_data = v.preprocess(batch_data)
            n_total += len(batch_data.get("im_file", []))
            with torch.no_grad():
                preds_raw = model(batch_data["img"])
            if not isinstance(preds_raw, dict):
                raise SystemExit(
                    f"[错误] 模型输出非 dict（{type(preds_raw).__name__}）——"
                    f"该权重不是双头/融合架构，无法分模态评测")

            branch_preds = {
                name: v.postprocess(v._unwrap_branch_preds(preds_raw[name]))
                for name in v.branch_names if name in preds_raw
            }
            if not branch_preds:
                raise SystemExit("[错误] 模型输出里没有任何已知分支（rgb/ir/fuse）")

            main_key = "fuse" if "fuse" in branch_preds else next(iter(branch_preds))
            v.update_metrics(branch_preds[main_key], batch_data)
            for name, preds in branch_preds.items():
                box_key, cls_key = BRANCH_LABEL_KEYS.get(name, ("bboxes", "cls"))
                v._accumulate(branch_metrics=v.branch_metrics[name], preds=preds,
                              batch=v._swap_labels(batch_data, box_key, cls_key))

            # ---- 按分组累加（每组独立指标累加器）----
            im_files = batch_data.get("im_file", [])
            per_group = defaultdict(list)
            for si, f in enumerate(im_files):
                toks = Path(str(f)).stem.split("_")
                if len(toks) > GROUP_TOKEN_INDEX:
                    per_group[toks[GROUP_TOKEN_INDEX]].append(si)

            for gname, idxs in per_group.items():
                if not idxs:
                    continue
                if gname not in group_v:
                    group_v[gname] = new_validator(vargs, cfg, device, model, dataloader=loader)
                gv = group_v[gname]
                sub_batch = _subset_batch(batch_data, idxs)
                gv.update_metrics([branch_preds[main_key][si] for si in idxs], sub_batch)
                for name, preds in branch_preds.items():
                    box_key, cls_key = BRANCH_LABEL_KEYS.get(name, ("bboxes", "cls"))
                    gv._accumulate(branch_metrics=gv.branch_metrics[name],
                                   preds=[preds[si] for si in idxs],
                                   batch=gv._swap_labels(sub_batch, box_key, cls_key))

            if limit_batches and (bi + 1) >= limit_batches:
                print(f"    [调试] 达到 limit_batches={limit_batches}，提前结束 split={split}（结果不完整）")
                break
            if (bi + 1) % 20 == 0:
                print(f"    {bi + 1} 批 ...", end="\r")
        print()

    overall = _branch_metrics(v._branch_stats())
    grouped = {g: _branch_metrics(gv._branch_stats()) for g, gv in group_v.items()}
    return overall, grouped, n_total


def _branch_metrics(flat: dict) -> dict:
    """把 _branch_stats() 的扁平字典整理成 {分支: {指标名: 值}}。

    键形如 ``metrics/<branch>/metrics/<指标名>``（4 段），
    故第 1 段是分支名、第 3 段才是指标名。``fusion_gain_*`` 只有 2 段，跳过。
    """
    out: dict = {}
    for key, val in flat.items():
        parts = key.split("/")
        if len(parts) == 4 and parts[0] == "metrics":
            out.setdefault(parts[1], {})[parts[3]] = float(val)
    return out


def print_table(title: str, table: dict, n_frames: int | None = None):
    head = f"{title}" + (f"   （帧数 {n_frames}）" if n_frames else "")
    print("\n" + "=" * 74)
    print(head)
    print("=" * 74)
    if not table:
        print("  （无数据）")
        return
    print(f"{'分支':<8}{'mAP50-95':>12}{'mAP50':>10}{'precision':>12}{'recall':>10}")
    print("-" * 74)
    for name in ("rgb", "ir", "fuse"):
        m = table.get(name)
        if not m:
            continue
        print(f"{name:<8}{m.get('mAP50-95(B)', 0):>12.5f}{m.get('mAP50(B)', 0):>10.5f}"
              f"{m.get('precision(B)', 0):>12.5f}{m.get('recall(B)', 0):>10.5f}")


def main() -> int:
    here = Path(__file__).resolve()
    repo = find_repo_root(here.parent)
    sys.path.insert(0, str(repo))
    allow_readonly_dataset_cache()

    ap = argparse.ArgumentParser(description="跨域评估（域内 vs 跨域）")
    ap.add_argument("--weights", required=True, help="训练好的 .pt")
    ap.add_argument("--cross-data", default="D:/uav_data_ucb/data.yaml",
                    help="跨域测试集 data.yaml（默认 D:/uav_data_ucb/data.yaml）")
    ap.add_argument("--cross-splits", nargs="+", default=["val", "test"],
                    help="跨域集用哪些 split（默认 val test，合并评测）")
    ap.add_argument("--indomain-data", default=None,
                    help="可选：域内验证集 data.yaml（如 D:/uav_data/data.yaml）")
    ap.add_argument("--indomain-splits", nargs="+", default=["val"],
                    help="域内集用哪些 split（默认 val）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit-batches", type=int, default=0,
                    help="每个 split 最多跑前 N 批（0=全量；调试用，结果不完整）")
    ap.add_argument("--out", default=None, help="结果 JSON 输出路径")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"[错误] 权重不存在：{weights}")

    print("=" * 74)
    print("跨域评估")
    print("=" * 74)
    print(f"  权重   : {weights}")
    print(f"  设备   : {device}")
    print(f"  口径   : imgsz={args.imgsz} conf={VAL_ARGS['conf']} iou={VAL_ARGS['iou']}")

    model, epoch = load_model(weights, device)
    print(f"  ckpt epoch : {epoch}")
    print(f"  末层       : {type(model.model[-1]).__name__}")

    cross_cfg, cross_root = read_data_yaml(Path(args.cross_data))
    print(f"  跨域集 : {args.cross_data}  ->  {cross_root}")
    overall_cross, grouped_cross, n_cross = run_domain(
        model, device, cross_cfg, cross_root, args.cross_splits,
        args.imgsz, args.batch, args.workers, tag="跨域",
        limit_batches=args.limit_batches)
    print_table("【跨域】" + str(cross_root), overall_cross, n_cross)

    overall_in, grouped_in, n_in = {}, {}, 0
    if args.indomain_data:
        in_cfg, in_root = read_data_yaml(Path(args.indomain_data))
        print(f"\n  域内集 : {args.indomain_data}  ->  {in_root}")
        overall_in, grouped_in, n_in = run_domain(
            model, device, in_cfg, in_root, args.indomain_splits,
            args.imgsz, args.batch, args.workers, tag="域内",
            limit_batches=args.limit_batches)
        print_table("【域内】" + str(in_root), overall_in, n_in)

        print("\n" + "=" * 74)
        print("【落差】跨域 − 域内（负值 = 跨域掉点）")
        print("=" * 74)
        print(f"{'分支':<8}{'ΔmAP50-95':>14}{'ΔmAP50':>12}{'Δprecision':>14}{'Δrecall':>12}")
        print("-" * 74)
        for name in ("rgb", "ir", "fuse"):
            a, b = overall_in.get(name), overall_cross.get(name)
            if not (a and b):
                continue
            print(f"{name:<8}"
                  f"{b.get('mAP50-95(B)', 0) - a.get('mAP50-95(B)', 0):>+14.5f}"
                  f"{b.get('mAP50(B)', 0) - a.get('mAP50(B)', 0):>+12.5f}"
                  f"{b.get('precision(B)', 0) - a.get('precision(B)', 0):>+14.5f}"
                  f"{b.get('recall(B)', 0) - a.get('recall(B)', 0):>+12.5f}")

    # ---- 跨域按场景/日期拆解 ----
    if grouped_cross:
        print("\n" + "=" * 74)
        print("【跨域 · 按分组拆解】mAP50-95(B)")
        print("=" * 74)
        print(f"{'分组':<14}{'rgb':>12}{'ir':>12}{'fuse':>12}")
        print("-" * 74)
        for g in sorted(grouped_cross):
            t = grouped_cross[g]
            row = f"{g:<14}"
            for name in ("rgb", "ir", "fuse"):
                row += f"{t.get(name, {}).get('mAP50-95(B)', 0):>12.5f}"
            print(row)

    # ---- 落盘 ----
    payload = {
        "weights": str(weights), "epoch": epoch, "imgsz": args.imgsz,
        "conf": VAL_ARGS["conf"], "iou": VAL_ARGS["iou"],
        "cross": {"data": str(args.cross_data), "splits": args.cross_splits,
                  "n_frames": n_cross, "branch_metrics": overall_cross,
                  "by_group": grouped_cross},
        "indomain": ({"data": str(args.indomain_data), "splits": args.indomain_splits,
                      "n_frames": n_in, "branch_metrics": overall_in,
                      "by_group": grouped_in} if args.indomain_data else None),
    }
    if args.indomain_data and overall_in and overall_cross:
        payload["gap_cross_minus_indomain"] = {
            name: {k: overall_cross[name].get(k, 0) - overall_in[name].get(k, 0)
                   for k in overall_cross[name]}
            for name in overall_cross if name in overall_in
        }

    out = Path(args.out) if args.out else Path("cross_domain_eval.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  结果已保存: {out}")
    except (PermissionError, OSError) as e:
        print(f"\n  [提示] 无法写入 {out}（{type(e).__name__}），结果仅打印在终端。")

    print("\n" + "=" * 74)
    print("报数口径提醒")
    print("=" * 74)
    print("  跨域集的指标低是正常现象，绝对值本身不是结论；")
    print("  有意义的是【域内 vs 跨域的落差大小】以及【按分组拆解出的失效场景】。")
    print("  若跨域 mAP50-95 与域内接近，优先怀疑：跨域集是否混入过训练数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
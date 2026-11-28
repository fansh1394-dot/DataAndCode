# -*- coding: utf-8 -*-
"""在困难子集上评测双头模型：回答「一个模态失效时，融合还有价值吗？」

背景
----
主验证集（``uav_data/val``）只含「两个模态都看得见」的简单帧，
mAP50 冲到 99.4%，回避了双模态最该证明价值的场景。

``make_hard_subset.py`` 从原始视频重建了「单模态可见」的困难帧。
本脚本用训练好的 ``best.pt`` 在该子集上跑分模态评测，
对比 rgb / ir / fuse 三路表现。

预期结论形态
------------
- 若某帧只有 IR 有目标：rgb 头应当明显劣化，而 fuse 头仍保持可用
- 这正是「融合的鲁棒性价值」的直接证据，比简单集上的 +0.006 增益有说服力得多

用法
----
    python scripts/eval_hard_subset.py \
        --weights /root/rivermind-data/MutilModel_3485988898/ResTest/abl_A0-2_dual_head_dfs/weights/best.pt \
        --data /root/rivermind-data/uav_hard/data.yaml \
        --imgsz 640 --batch 48 --device 0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

def _subset_batch(batch: dict, idxs) -> dict:
    """按帧索引抽出子 batch，供分组评测复用父类 update_metrics。

    需要同源处理的关键字段：
      - 张量按 batch_idx 过滤（bboxes/cls/bboxes_ir/cls_ir/batch_idx/batch_idx_ir）
      - 每帧列表（im_file/ori_shape/ratio_pad）按 si 取
      - 张量里的 batch_idx 需重映射为子集内的连续编号（0..len(idxs)-1）
      - img 保留全部（_prepare_batch 只按 si 取 ori_shape/ratio_pad，不依赖 img 长度）
    """
    out = dict(batch)
    keep = list(idxs)
    remap = {old: new for new, old in enumerate(keep)}

    for bi_key, box_key, cls_key in (
        ("batch_idx", "bboxes", "cls"),
        ("batch_idx_ir", "bboxes_ir", "cls_ir"),
    ):
        bi = batch.get(bi_key)
        if not isinstance(bi, torch.Tensor):
            continue
        mask = torch.zeros_like(bi, dtype=torch.bool)
        for old in keep:
            mask |= bi.long() == old
        new_bi = bi[mask].clone()
        for old, new in remap.items():
            new_bi[new_bi.long() == old] = new
        out[bi_key] = new_bi
        for k in (box_key, cls_key):
            t = batch.get(k)
            if isinstance(t, torch.Tensor):
                out[k] = t[mask]

    for key in ("im_file", "ori_shape", "ratio_pad", "resized_shape"):
        v = batch.get(key)
        if isinstance(v, (list, tuple)):
            out[key] = [v[i] for i in keep]
    return out


def find_repo_root(start: Path) -> Path:
    """定位仓库根：含 train_full.py 与 ultralytics/ 的目录。

    先沿上级目录找；找不到再检查 start 下的直接子目录
    （本项目结构：双光谱毕设/scripts 与 双光谱毕设/MutilModel_3485988898 平级）。
    """
    for p in [start, *start.parents]:
        if (p / "train_full.py").exists() and (p / "ultralytics").is_dir():
            return p
    # 回退：在 start 及其父目录下找直接子目录
    for p in [start, *start.parents]:
        if not p.is_dir():
            continue
        for sub in p.iterdir():
            if sub.is_dir() and (sub / "train_full.py").exists() and (sub / "ultralytics").is_dir():
                return sub
        # 再深入一层（如 双光谱毕设/ResTest 之类的不需要，但保险）
    raise FileNotFoundError(
        "未找到仓库根（需含 train_full.py 与 ultralytics/）。"
        "请用 --repo 显式指定，或在仓库根目录下运行。")


def main() -> int:
    here = Path(__file__).resolve()
    repo = find_repo_root(here.parent)
    sys.path.insert(0, str(repo))

    ap = argparse.ArgumentParser(description="困难子集分模态评测")
    ap.add_argument("--weights", required=True, help="训练好的 .pt（如 best.pt）")
    ap.add_argument("--data", required=True, help="困难子集的 data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None, help="结果 JSON 输出路径（默认与 data.yaml 同目录）")
    ap.add_argument("--groups", action="store_true",
                    help="按 only_ir / only_vis 分组分别评测（需要 frame_kinds.json）")
    ap.add_argument("--kinds", default=None,
                    help="逐帧类别清单路径（默认 <data.yaml 同目录>/frame_kinds.json）")
    args = ap.parse_args()

    from ultralytics import YOLOMM
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLOMultiModalImageDataset
    from ultralytics.nn.mm.dual_val import BRANCH_LABEL_KEYS, DualHeadDetectionValidator
    from ultralytics.utils import LOGGER

    import yaml

    data_path = Path(args.data)
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_path.parent)
    val_sub = str(cfg.get("val", "images/val"))

    print("=" * 74)
    print("困难子集评测")
    print("=" * 74)
    print(f"  权重     : {args.weights}")
    print(f"  数据     : {data_path}")
    print(f"  根目录   : {root}")
    print(f"  验证子目录: {val_sub}")

    # ---- 构建模型并加载权重 ----
    # 注意：ultralytics 的 ckpt 里 ckpt["model"] 常为 None，真实权重在 ckpt["ema"]。
    # 跨平台 ckpt 里 pickle 会记录保存机的 Path 子类：
    #   Linux 保存 -> PosixPath；Windows 保存 -> WindowsPath
    # 因此两个方向都要兼容，否则在异平台加载时抛
    #   NotImplementedError: cannot instantiate 'WindowsPath' on your system
    import pathlib

    from ultralytics.utils.patches import torch_load

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    orig_posix = pathlib.PosixPath
    # WindowsPath 在 Linux 上不存在，需注册替身类，让 pickle 能构造
    has_win = hasattr(pathlib, "WindowsPath")
    orig_win = getattr(pathlib, "WindowsPath", None)
    if not has_win:
        class _WinPathShim(pathlib.PureWindowsPath):
            """Linux 上的 WindowsPath 替身：仅用于反序列化跨平台 ckpt。"""
            def __new__(cls, *args, **kwargs):
                return super().__new__(cls, *args, **kwargs)
        pathlib.WindowsPath = _WinPathShim
    # 本机是 Linux 时，PosixPath 保持原样；仅当 pickle 记录的是 WindowsPath 才会用到替身。
    if not has_win:
        pathlib.PosixPath = orig_posix
    try:
        try:
            ckpt = torch_load(str(args.weights), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch_load(str(args.weights), map_location="cpu")
    finally:
        pathlib.PosixPath = orig_posix
        if not has_win and orig_win is None:
            delattr(pathlib, "WindowsPath")

    model = ckpt.get("model") or ckpt.get("ema")
    if model is None:
        print("[错误] ckpt 中既无 'model' 也无 'ema'，无法取权重")
        return 1
    if not hasattr(model, "model"):
        print(f"[错误] 取到的对象无 .model 属性（{type(model).__name__}），不是检测模型")
        return 1

    print(f"  ckpt epoch : {ckpt.get('epoch')}")
    print(f"  末层       : {type(model.model[-1]).__name__}")
    model = model.to(device).float().eval()

    # ---- 构建多模态验证集 ----
    hyp = get_cfg()
    for k, v in (("mosaic", 0.0), ("mixup", 0.0), ("cutmix", 0.0), ("copy_paste", 0.0),
                 ("mm_rgb_albu_enable", False), ("mm_x_non_geo_enable", False)):
        setattr(hyp, k, v)

    # 关闭标签缓存：避免在只读/受限目录下写 .cache 失败。
    # 556 帧规模下扫描代价可忽略。
    for _k in ("cache", "cache_ir"):
        cfg.pop(_k, None)
    ds = YOLOMultiModalImageDataset(
        img_path=str(root / "images" / val_sub.split("/")[-1]),
        data=cfg, x_modality="ir", imgsz=args.imgsz,
        augment=False, hyp=hyp, rect=False, cache=False,
    )
    print(f"\n  困难子集样本数: {len(ds)}")

    loader = build_dataloader(ds, batch=args.batch, workers=args.workers, shuffle=False, rank=-1)

    # ---- 逐模态显示用的评测参数 ----
    vargs = {
        "conf": 0.001, "iou": 0.7, "max_det": 300, "single_cls": False,
        "agnostic_nms": False, "task": "detect", "split": "val", "half": False,
        "plots": False, "save_json": False, "val": True, "verbose": False,
        "data": str(data_path), "mode": "val", "imgsz": args.imgsz,
        "batch": args.batch, "workers": args.workers, "device": args.device,
    }

    v = DualHeadDetectionValidator(dataloader=loader, save_dir=None, args=vargs)
    v.data = cfg
    v.device = device
    v.training = False
    v.args.plots = False

    # ---- 逐帧类别清单（分组诊断用）----
    # 查找顺序：显式 --kinds > <data.yaml 同目录> > 脚本自身所在目录 > 仓库 scripts/
    # 第二项是本脚本的原始约定；第三项兜底，避免清单只跟着 scripts.zip 上传、
    # 没进 uav_hard.tar 时 --groups 直接失效。
    if args.kinds:
        kinds_cands = [Path(args.kinds)]
    else:
        kinds_cands = [
            data_path.parent / "frame_kinds.json",
            Path(__file__).resolve().parent / "frame_kinds.json",
            repo / "scripts" / "frame_kinds.json",
        ]
    kinds_path = next((p for p in kinds_cands if p.exists()), kinds_cands[0])
    frame_kind = {}
    if kinds_path.exists():
        raw = json.loads(kinds_path.read_text(encoding="utf-8"))
        # raw 形如 {"val": {stem: kind}}；取第一个 split
        frame_kind = next(iter(raw.values())) if raw else {}
    if args.groups and not frame_kind:
        print("\n[警告] 未找到逐帧清单，无法分组。已查找以下位置：")
        for p in kinds_cands:
            print(f"         {'[有]' if p.exists() else '[无]'} {p}")
        print("       解决办法（任一）：")
        print("         1) 把 frame_kinds.json 放到 <data.yaml 同目录>，即 uav_hard/ 下")
        print("         2) 显式指定: --kinds /root/rivermind-data/scripts/frame_kinds.json")
        print("         3) 重新生成: python make_hard_subset.py --out <dir> --splits val")
        return 2
    if frame_kind:
        n_ir = sum(1 for k in frame_kind.values() if k == "only_ir")
        n_vis = sum(1 for k in frame_kind.values() if k == "only_vis")
        print(f"\n  逐帧清单: {kinds_path.name}  仅IR={n_ir}  仅RGB={n_vis}")

    # ---- 指标累加器 ----
    # 全集 + 两个分组，各建一套 validator 指标（复用 _accumulate 的切换机制）
    def new_metrics_group():
        gg = DualHeadDetectionValidator(dataloader=loader, save_dir=None, args=vargs)
        gg.data, gg.device, gg.training = cfg, device, False
        gg.args.plots = False
        gg.init_metrics(model)
        gg.jdict = []
        return gg

    v.init_metrics(model)
    v.jdict = []

    groups = {}
    if frame_kind:
        for g in ("only_ir", "only_vis"):
            groups[g] = new_metrics_group()
        groups["ALL"] = v

    def frame_kind_of(im_file) -> str:
        return frame_kind.get(Path(str(im_file)).stem, "")

    # ---- 一次前向，三套指标（全集 + 分组）----
    for bi, batch in enumerate(loader):
        batch = v.preprocess(batch)
        with torch.no_grad():
            preds_raw = model(batch["img"])

        if not isinstance(preds_raw, dict):
            print(f"  [错误] 模型输出非 dict（{type(preds_raw).__name__}）—— "
                  f"该权重不是双头架构？")
            return 1

        branch_preds = {}
        for name in v.branch_names:
            if name in preds_raw:
                branch_preds[name] = v.postprocess(v._unwrap_branch_preds(preds_raw[name]))

        main_key = "fuse" if "fuse" in branch_preds else next(iter(branch_preds))
        v.update_metrics(branch_preds[main_key], batch)

        for name, preds in branch_preds.items():
            box_key, cls_key = BRANCH_LABEL_KEYS.get(name, ("bboxes", "cls"))
            swapped = v._swap_labels(batch, box_key, cls_key)
            v._accumulate(branch_metrics=v.branch_metrics[name], preds=preds, batch=swapped)

        # ---- 分组累加：按每帧类别把该帧的预测/标签送进对应组 ----
        if groups:
            im_files = batch.get("im_file", [])
            per_group_idx = defaultdict(list)
            for si, f in enumerate(im_files):
                k = frame_kind_of(f)
                if k in groups:
                    per_group_idx[k].append(si)

            for gname, idxs in per_group_idx.items():
                if not idxs:
                    continue
                gv = groups[gname]
                sub_preds = [branch_preds[main_key][si] for si in idxs]
                sub_batch = _subset_batch(batch, idxs)
                gv.update_metrics(sub_preds, sub_batch)
                for name, preds in branch_preds.items():
                    box_key, cls_key = BRANCH_LABEL_KEYS.get(name, ("bboxes", "cls"))
                    swapped = gv._swap_labels(sub_batch, box_key, cls_key)
                    gv._accumulate(branch_metrics=gv.branch_metrics[name],
                                   preds=[preds[si] for si in idxs], batch=swapped)

        if (bi + 1) % 10 == 0:
            print(f"    已处理 {bi + 1} 批 ...", end="\r")

    print()
    stats = v._branch_stats()

    # ---- 汇总：按分组分别报告 ----
    def report_group(title: str, gv, n_frames: int):
        """打印一组的四行表格 + 增益，返回 {branch: mAP50-95}。"""
        print("\n" + "=" * 74)
        print(f"{title}   （帧数 {n_frames}）")
        print("=" * 74)
        print(f"{'分支':<8}{'mAP50-95':>12}{'mAP50':>10}{'precision':>12}{'recall':>10}")
        print("-" * 74)
        kvl = {}
        for name in gv.branch_names:
            m = gv.branch_metrics.get(name)
            if m is None:
                continue
            try:
                m.process(save_dir=None, plot=False, on_plot=None)
                r = m.results_dict
            except Exception as e:
                print(f"{name:<8} 指标不可用: {e}")
                continue
            k = float(r.get("metrics/mAP50-95(B)", 0.0))
            kvl[name] = k
            print(f"{name:<8}{k:>12.5f}{float(r.get('metrics/mAP50(B)', 0)):>10.5f}"
                  f"{float(r.get('metrics/precision(B)', 0)):>12.5f}"
                  f"{float(r.get('metrics/recall(B)', 0)):>10.5f}")
        if "fuse" in kvl and "rgb" in kvl:
            d = kvl["fuse"] - kvl["rgb"]
            print(f"  融合增益(vs RGB) = {d:+.5f}  {'✔ 融合更优' if d > 0 else '✘ 未超过'}")
        if "fuse" in kvl and "ir" in kvl:
            d = kvl["fuse"] - kvl["ir"]
            print(f"  融合增益(vs IR ) = {d:+.5f}  {'✔ 融合更优' if d > 0 else '✘ 未超过'}")
        return kvl

    # 全集
    kv = report_group("困难子集 · 全集", v, len(ds))

    # 分组
    group_kv = {}
    if groups:
        n_ir = sum(1 for k in frame_kind.values() if k == "only_ir")
        n_vis = sum(1 for k in frame_kind.values() if k == "only_vis")
        group_kv["only_ir"] = report_group(
            "分组 A · 仅 IR 可见（RGB 失效）", groups["only_ir"], n_ir)
        group_kv["only_vis"] = report_group(
            "分组 B · 仅 RGB 可见（IR 失效）", groups["only_vis"], n_vis)

        # ---- 方向性校验：若分组结果出现预期反转，说明评测口径可信 ----
        print("\n" + "=" * 74)
        print("分组方向性校验（判断测量是否可信）")
        print("=" * 74)
        a, b = group_kv.get("only_ir", {}), group_kv.get("only_vis", {})
        if a and b:
            # A 组：RGB 失效 -> 预期 ir > rgb
            ok_a = a.get("ir", 0) > a.get("rgb", 0)
            # B 组：IR 失效 -> 预期 rgb > ir
            ok_b = b.get("rgb", 0) > b.get("ir", 0)
            print(f"  A组(仅IR可见)  ir={a.get('ir', 0):.4f}  vs  rgb={a.get('rgb', 0):.4f}"
                  f"   -> ir 更强: {ok_a}")
            print(f"  B组(仅RGB可见) rgb={b.get('rgb', 0):.4f}  vs  ir={b.get('ir', 0):.4f}"
                  f"   -> rgb 更强: {ok_b}")
            if ok_a and ok_b:
                print("\n  两组均出现预期的模态反转 -> 评测口径可信，")
                print("  因此全集里 fuse 未超过 ir 的结论可以采信。")
            else:
                print("\n  [警告] 未出现预期反转，评测口径可能有问题，")
                print("         应先排查脚本而非据此判断模型。")

    # ---- 落盘（失败不阻断：受限目录下可能无写权限，结果已打印在 stdout）----
    out = Path(args.out) if args.out else data_path.parent / "hard_subset_eval.json"
    payload = {
        "weights": str(args.weights), "data": str(data_path),
        "n_samples": len(ds), "imgsz": args.imgsz, "batch": args.batch,
        "branch_map50_95_ALL": kv,
        "branch_map50_95_by_group": group_kv,
        "group_frame_counts": ({g: sum(1 for k in frame_kind.values() if k == g)
                                for g in ("only_ir", "only_vis")} if frame_kind else {}),
        "full_stats": {k: float(vv) for k, vv in stats.items()},
    }
    try:
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  结果已保存: {out}")
    except (PermissionError, OSError) as e:
        print(f"\n  [提示] 无法写入 {out}（{type(e).__name__}），结果仅打印在终端。")
        print(f"         如需保存，请用 --out 指定可写路径。")
        # 退回打印 JSON，便于手工留存
        print("\n  ---- JSON ----")
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    print("\n" + "=" * 74)
    print("报数口径提醒")
    print("=" * 74)
    print("  本子集只含「单模态可见」帧，标签取自唯一的真值源（有目标那一侧）。")
    print("  因此 rgb / ir / fuse 三路在此的绝对值不可与主验证集直接比较，")
    print("  有意义的是**三者在本子集内的相对关系**：")
    print("     模态失效时，融合头是否比失效侧的单模态头更稳。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

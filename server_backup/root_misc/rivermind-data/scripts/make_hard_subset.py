# -*- coding: utf-8 -*-
"""困难子集评估：从 Anti-UAV300 原始视频重建「单模态可见」困难帧，再用 best.pt 评测。

为什么需要这个脚本
------------------
``prepare_mm_dataset.py`` 第 225-230 行会把**只有一个模态标到目标**的帧直接丢弃::

    if vb is None or ib is None:
        if vb is None and ib is not None:   stat['drop_vis'] += 1   # 丢弃
        elif ib is None and vb is not None: stat['drop_ir']  += 1   # 丢弃

训练日志显示 val 因此丢了 569 帧（缺可见光 511 + 缺红外 58）。

这些被丢掉的帧恰恰是**双模态最该证明价值的场景**：一个镜头看不见目标，
必须靠另一个模态。把它们排除后，验证集只剩「两个模态都看得见」的简单样本，
于是 mAP50 冲到 99.4% —— 数字好看，但回避了核心问题。

本脚本做什么
------------
1. 按与 ``prepare_mm_dataset.py`` **完全相同**的抽帧参数（step/size）重新扫描原始视频
2. 挑出 ``vb is None XOR ib is None`` 的帧（单模态可见）
3. 落盘成一份独立数据集 ``uav_hard``，标签按「有目标那一侧」的坐标系写
4. 让你可以用 best.pt 在该子集上评测，回答："一个模态失效时，融合还有用吗？"

设计要点
--------
- **不改动**原 ``uav_data``，输出到独立目录
- 标签坐标系：某帧只有 IR 有目标 -> ``labels/`` 与 ``labels_ir/`` 都写 IR 框
  （因为该帧 RGB 无真值，只能用 IR 真值评；这是评估口径而非训练口径）
- 同时记录每条序列的困难帧统计，便于报告

用法
----
    python scripts/make_hard_subset.py --out D:/uav_hard --splits val
    python scripts/make_hard_subset.py --out D:/uav_hard --splits val test --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

try:
    import config
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config

# 与原数据集生成脚本保持一致的常量
JPEG_QUALITY = 95
DEFAULT_SIZE = (640, 512)


def _safe_rect(rect, exist, idx):
    """取出第 idx 帧的有效框 [x,y,w,h]；无效返回 None。与原脚本逐字一致。"""
    if exist is not None and idx < len(exist) and not exist[idx]:
        return None
    if rect is None or idx >= len(rect):
        return None
    r = rect[idx]
    if not r or len(r) < 4:
        return None
    return r


def _save_img(path: Path, img) -> bool:
    """写图并返回是否成功（cv2.imwrite 在中文路径下会静默失败，必须显式检查）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))


def _write_label(path: Path, box, src_w: int, src_h: int) -> None:
    """写 YOLO 标注。box 为该模态源图像素坐标；box=None 写空文件（背景）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if box is None:
            return
        x, y, w, h = box
        cx = min(max((x + w / 2.0) / src_w, 0.0), 1.0)
        cy = min(max((y + h / 2.0) / src_h, 0.0), 1.0)
        nw = min(max(w / src_w, 0.0), 1.0)
        nh = min(max(h / src_h, 0.0), 1.0)
        f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")


def write_data_yaml(out_root: Path, splits) -> None:
    """写出困难子集的 data.yaml（结构与主数据集一致，双标签映射保留）。

    ``val`` 必须指向实际落盘的 split 目录：早先这里硬编码 ``images/val``，
    于是 ``--splits test`` 时图片写进 ``images/test``、data.yaml 却仍指向
    ``images/val``，评测会静默拿到空数据集（docstring 宣传的多 split 支持
    实际上不成立）。
    """
    split_dir = f"images/{splits[0]}"
    if len(splits) > 1:
        print(f"  [提示] 指定了多个 split {list(splits)}，data.yaml 的 val 仅指向 {split_dir}")
    lines = [
        "# ============================================================",
        "# 困难子集（单模态可见帧）—— 由 scripts/make_hard_subset.py 生成",
        "# 用途：评估「一个模态失效时，融合是否仍有价值」",
        "# 注意：这些帧在两个模态的可见性上不对等，标签口径见脚本说明",
        "# ============================================================",
        "",
        # 注释前必须显式留空白：早先用 ".ljust(40) + '# ...'"，路径短时 ljust 会补
        # 空格、YAML 正常剥离注释；但服务器上 path 长达 36 字符，ljust(40) 不再补，
        # '#' 紧贴路径，YAML 便把它当成标量内容，解析出
        #   /root/rivermind-data/uav_hard_test# 数据集根目录（须为纯 ASCII 路径）
        f"path: {out_root.resolve().as_posix()}  # 数据集根目录（须为纯 ASCII 路径）",
        "",
        f"train: {split_dir}        # 困难子集不做训练，train 指向同一目录仅为兼容",
        f"val: {split_dir}          # 验证集（困难帧）",
        "",
        "modality:",
        "  rgb: images",
        "  ir: images_ir",
        "",
        "modality_used:",
        "  - rgb",
        "  - ir",
        "",
        "labels:",
        "  rgb: labels",
        "  ir: labels_ir",
        "",
        "channels: 3",
        "Xch: 3",
        "nc: 1",
        "",
        "names:",
        "  0: UAV",
        "",
    ]
    (out_root / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def build_hard_subset(splits, out_root: Path, step: int, size, limit_seq=None, dry_run=False):
    """扫描原始视频，导出「单模态可见」的困难帧。"""
    src_root = config.ANTI_UAV300
    if not src_root.exists():
        raise FileNotFoundError(
            f"找不到 Anti-UAV300 原始数据集：{src_root}\n"
            f"请检查 scripts/config.py 中的 ANTI_UAV300 配置。"
        )

    tw, th = int(size[0]), int(size[1])
    stat = {
        s: {"seq": 0, "only_ir": 0, "only_vis": 0, "both": 0, "neither": 0, "fail": 0, "pairs": 0}
        for s in splits
    }
    per_seq = {}
    # 逐帧清单：{split: {stem: "only_ir"|"only_vis"}}，供分组诊断使用
    frame_kind = {}
    t0 = time.time()

    for split in splits:
        seq_root = src_root / split
        if not seq_root.exists():
            print(f"[跳过] 原始 split 不存在: {seq_root}")
            continue
        for d in (out_root / "images" / split, out_root / "images_ir" / split,
                  out_root / "labels" / split, out_root / "labels_ir" / split):
            d.mkdir(parents=True, exist_ok=True)

        seqs = sorted(p for p in seq_root.iterdir() if p.is_dir())
        if limit_seq:
            seqs = seqs[:limit_seq]
        print(f"\n[{split}] 序列数 {len(seqs)}，抽帧步长 {step}，画布 {tw}x{th}")

        for si, seq in enumerate(seqs, 1):
            vis_video, ir_video = seq / "visible.mp4", seq / "infrared.mp4"
            vis_json, ir_json = seq / "visible.json", seq / "infrared.json"
            if not (vis_video.exists() and ir_video.exists()
                    and vis_json.exists() and ir_json.exists()):
                continue

            vis_anno = json.loads(vis_json.read_text(encoding="utf-8"))
            ir_anno = json.loads(ir_json.read_text(encoding="utf-8"))
            vis_exist, vis_rect = vis_anno.get("exist"), vis_anno.get("gt_rect")
            ir_exist, ir_rect = ir_anno.get("exist"), ir_anno.get("gt_rect")

            cap_v = cv2.VideoCapture(str(vis_video))
            cap_i = cv2.VideoCapture(str(ir_video))
            if not (cap_v.isOpened() and cap_i.isOpened()):
                cap_v.release(); cap_i.release()
                print(f"  [跳过] 视频打不开: {seq.name}")
                continue

            vis_w = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            vis_h = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
            ir_w = int(cap_i.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            ir_h = int(cap_i.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 512

            stat[split]["seq"] += 1
            seq_key = f"{split}/{seq.name}"
            per_seq[seq_key] = {"only_ir": 0, "only_vis": 0, "both": 0}

            idx = 0
            while True:
                ok_v, ok_i = cap_v.grab(), cap_i.grab()
                if not (ok_v and ok_i):
                    break
                if idx % step != 0:
                    idx += 1
                    continue

                vb = _safe_rect(vis_rect, vis_exist, idx)
                ib = _safe_rect(ir_rect, ir_exist, idx)

                if vb is not None and ib is not None:
                    stat[split]["both"] += 1
                    per_seq[seq_key]["both"] += 1
                elif vb is None and ib is None:
                    stat[split]["neither"] += 1
                else:
                    # ---- 困难帧：只有一个模态可见 ----
                    only_ir = vb is None and ib is not None
                    stat[split]["only_ir" if only_ir else "only_vis"] += 1
                    per_seq[seq_key]["only_ir" if only_ir else "only_vis"] += 1

                    stem = f"{seq.name}_{idx:05d}"
                    frame_kind.setdefault(split, {})[stem] = "only_ir" if only_ir else "only_vis"

                    if not dry_run:
                        ok_rv, f_v = cap_v.retrieve()
                        ok_ri, f_i = cap_i.retrieve()
                        if ok_rv and ok_ri:
                            w1 = _save_img(out_root / "images" / split / f"{stem}.jpg",
                                           cv2.resize(f_v, (tw, th)))
                            w2 = _save_img(out_root / "images_ir" / split / f"{stem}.jpg",
                                           cv2.resize(f_i, (tw, th)))
                            if w1 and w2:
                                # 标签用「有目标那一侧」的坐标系 —— 该帧只有一个真值源
                                if only_ir:
                                    box, bw, bh = ib, ir_w, ir_h
                                else:
                                    box, bw, bh = vb, vis_w, vis_h
                                _write_label(out_root / "labels" / split / f"{stem}.txt", box, bw, bh)
                                _write_label(out_root / "labels_ir" / split / f"{stem}.txt", box, bw, bh)
                                stat[split]["pairs"] += 1
                            else:
                                stat[split]["fail"] += 1
                idx += 1

            cap_v.release()
            cap_i.release()
            if si % 10 == 0 or si == len(seqs):
                print(f"  {si}/{len(seqs)} 序列  已导出 {stat[split]['pairs']} 帧  "
                      f"耗时 {(time.time() - t0) / 60:.1f} min")

    return stat, per_seq, frame_kind


def main() -> int:
    ap = argparse.ArgumentParser(
        description="构建「单模态可见」困难子集，用于评估融合在模态失效时的价值",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python scripts/make_hard_subset.py --out D:/uav_hard --splits val --dry-run\n"
               "  python scripts/make_hard_subset.py --out D:/uav_hard --splits val\n")
    ap.add_argument("--out", default="D:/uav_hard", help="输出根目录（默认 D:/uav_hard）")
    ap.add_argument("--splits", nargs="+", default=["val"], help="要处理的 split（默认 val）")
    ap.add_argument("--step", type=int, default=config.FRAME_STEP,
                    help=f"抽帧步长，须与主数据集生成时一致（默认 {config.FRAME_STEP}）")
    ap.add_argument("--size", nargs=2, type=int, default=list(DEFAULT_SIZE),
                    help=f"画布 宽 高，须与主数据集一致（默认 {DEFAULT_SIZE[0]} {DEFAULT_SIZE[1]}）")
    ap.add_argument("--limit-seq", type=int, default=None, help="每个 split 最多处理多少序列（试跑）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不落盘")
    args = ap.parse_args()

    out_root = Path(args.out)
    if not str(out_root.resolve()).isascii():
        raise SystemExit(f"输出路径含非 ASCII 字符，OpenCV 写图会静默失败：{out_root}\n"
                         f"请改用纯英文路径，例如 D:/uav_hard")
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"原始数据集 : {config.ANTI_UAV300}")
    print(f"输出目录   : {out_root}")
    print(f"参数       : step={args.step}  size={args.size[0]}x{args.size[1]}  "
          f"splits={args.splits}  dry_run={args.dry_run}")
    print("=" * 72)

    stat, per_seq, frame_kind = build_hard_subset(args.splits, out_root, args.step, args.size,
                                                  args.limit_seq, args.dry_run)

    print("\n" + "=" * 72)
    print("困难帧统计（单模态可见 = only_ir + only_vis）")
    print("=" * 72)
    print(f"{'split':<8}{'序列':>6}{'双模态可见':>12}{'仅IR可见':>10}{'仅RGB可见':>11}"
          f"{'均不可见':>10}{'已导出':>9}{'写盘失败':>9}")
    for s in args.splits:
        d = stat[s]
        print(f"{s:<8}{d['seq']:>6}{d['both']:>12}{d['only_ir']:>10}{d['only_vis']:>11}"
              f"{d['neither']:>10}{d['pairs']:>9}{d['fail']:>9}")

    total_hard = sum(stat[s]["only_ir"] + stat[s]["only_vis"] for s in args.splits)
    total_both = sum(stat[s]["both"] for s in args.splits)
    print(f"\n  困难帧合计 = {total_hard}    双模态可见帧 = {total_both}")
    if total_hard + total_both > 0:
        print(f"  困难帧占比 = {total_hard / (total_hard + total_both) * 100:.2f}%")

    if not args.dry_run:
        write_data_yaml(out_root, args.splits)
        # 逐帧类别清单（分组诊断必需：区分 only_ir / only_vis）
        manifest = out_root / "frame_kinds.json"
        manifest.write_text(json.dumps(frame_kind, ensure_ascii=False, indent=2), encoding="utf-8")
        # 落盘逐序列统计，便于论文报告
        rep = out_root / "hard_subset_report.json"
        rep.write_text(json.dumps(
            {"step": args.step, "size": list(args.size), "splits": args.splits,
             "summary": stat, "per_sequence": per_seq},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  data.yaml : {out_root / 'data.yaml'}")
        print(f"  逐帧清单   : {manifest}")
        print(f"  明细报告   : {rep}")

        # 自检：四路文件数必须一致
        print("\n" + "=" * 72)
        print("自检")
        print("=" * 72)
        ok = True
        for s in args.splits:
            n = {d: len(list((out_root / d / s).glob("*"))) for d in
                 ("images", "images_ir", "labels", "labels_ir")}
            flag = "OK " if len(set(n.values())) == 1 else "!! "
            print(f"  [{flag}] {s}: {n}")
            ok &= len(set(n.values())) == 1
        print("\n  四路一致" if ok else "\n  [警告] 四路文件数不一致，请检查")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

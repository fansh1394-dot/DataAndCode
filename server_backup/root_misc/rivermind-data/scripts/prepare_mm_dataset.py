# -*- coding: utf-8 -*-
"""把 Anti-UAV300 双光谱视频对转换成 MutilModel 多模态检测数据集。

输出结构严格遵循 MutilModel_3485988898/新手指南.txt 第 2 章，根目录为 config.OUT_ROOT
（即 D:/uav_data）：

    D:/uav_data/
    ├── images/{train,val,test}/<seq>_<idx>.jpg      主模态 RGB（可见光）
    ├── images_ir/{train,val,test}/<seq>_<idx>.jpg   X 模态 IR（红外，与 RGB 同名）
    ├── labels/{train,val,test}/<seq>_<idx>.txt      RGB 标签（来自 visible.json）
    ├── labels_ir/{train,val,test}/<seq>_<idx>.txt   IR  标签（来自 infrared.json）
    └── data.yaml                                    路径 / 模态 / 标签 / 类别配置

与 preprocess.py 的区别（互不影响，可同时存在）：
    preprocess.py  产出 rgb/ ir/ fused/ ir_small/ 四个独立单模态数据集 + pairs.txt，
                   供 finetune.py / train_dualyolo.py 使用；
    本脚本         产出 images/ + images_ir/ + 双标签多模态数据集，
                   供 MutilModel 的 trainMM.py（YOLOMM，双头+融合）使用。

关键约定与取舍：
  1) RGB/IR 图片始终按帧配对落盘，但目标是否存在由 ``--pair-policy`` 决定：
     ``both`` 只保留双侧有目标的帧（旧行为），``any`` 保留至少一侧有目标的帧，
     ``all`` 连纯背景帧也保留。每帧的 ``valid_rgb``/``valid_ir`` 写入 metadata，
     训练损失据此跳过无效模态，不能把缺失标注误当成背景。
  2) 两模态原始分辨率不同（可见光 1920x1080、红外 640x512），统一缩放到 --size
     指定画布后再落盘；两模态共用同一套几何增强（letterbox/mosaic），坐标因此保持同步。
  3) 默认（--label-from dual）为双头独立标签：可见光标签取 visible.json 的 gt_rect
     （归一化坐标系 = 可见光原尺寸），红外标签取 infrared.json 的 gt_rect（归一化坐标系 =
     红外原尺寸）。这样每个模态都用【自己镜头的真实框】，彻底避免此前“用可见光标签套红外图”
     因视场差异导致的错位（人工配准误差过大，方案已废弃）。
     兼容旧行为：--label-from vis|ir 时只写一份共用 labels/（只推荐单模态训练时使用）。
  4) train/val/test 沿用数据集官方的序列划分，不做 val+test 合并。

用法（PyCharm 或命令行，工作目录 = 项目根目录）：
    python scripts\\prepare_mm_dataset.py                     # 全量导出（默认双标签）
    python scripts\\prepare_mm_dataset.py --step 10           # 抽帧更稀疏
    python scripts\\prepare_mm_dataset.py --size 1280 720     # 更大画布
    python scripts\\prepare_mm_dataset.py --limit-seq 2       # 每 split 只跑 2 个序列（试跑）
    python scripts\\prepare_mm_dataset.py --pair-policy any   # 推荐：保留单模态可见帧
    python scripts\\prepare_mm_dataset.py --pair-policy all   # 包含纯背景帧
    python scripts\\prepare_mm_dataset.py --label-from vis    # 兼容：只写一份共用标签
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

try:
    import config
except ImportError:  # 直接双击/从其它目录运行时兜底
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config

# 默认画布尺寸 (宽, 高)：640x512 与红外原生分辨率一致，也是 YOLO 训练边长量级
DEFAULT_SIZE = (640, 512)
# JPEG 落盘质量
JPEG_QUALITY = 95
# 是否额外导出“无目标帧”（存在=0）作为空标签负样本，有助于压低虚警
INCLUDE_NEGATIVE = False


def _safe_rect(rect, exist, idx):
    """取出第 idx 帧的有效框 [x,y,w,h]；无效返回 None。"""
    if exist is not None and idx < len(exist) and not exist[idx]:
        return None
    if rect is None or idx >= len(rect):
        return None
    r = rect[idx]
    if not r or len(r) < 4:
        return None
    x, y, w, h = [float(v) for v in r[:4]]
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _save_img(path: Path, img) -> bool:
    """写图并返回是否成功（cv2.imwrite 在中文路径下会静默失败，必须显式检查）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))


def _write_label(path: Path, box, src_w: int, src_h: int):
    """写 YOLO 标注。box 为源图（可见光）像素坐标；归一化坐标与缩放无关。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        if box is None:
            return  # 空文件 = 纯背景负样本
        x, y, w, h = box
        cx = min(max((x + w / 2.0) / src_w, 0.0), 1.0)
        cy = min(max((y + h / 2.0) / src_h, 0.0), 1.0)
        nw = min(max(w / src_w, 0.0), 1.0)
        nh = min(max(h / src_h, 0.0), 1.0)
        f.write(f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n')


def write_data_yaml(out_root: Path, pair_policy: str = 'both'):
    """按第 2.2 节写出 data.yaml（幂等，重复运行只覆盖不追加）。"""
    # 注意：path 值可能长于 40 字符，ljust 不会补空格，会与 '#' 粘连导致注释被
    # YAML 当成路径的一部分（服务器长路径必现）。这里保证至少有两个空格分隔。
    _p = f'path: {out_root.resolve().as_posix()}'
    path_line = _p + ' ' * max(2, 40 - len(_p)) + '# 数据集根目录（只能绝对路径；须为纯 ASCII 路径）'
    lines = [
        '# ============================================================',
        '# 双光谱（可见光 RGB + 红外 IR）多模态无人机检测 数据集配置',
        '# 目录结构遵循 MutilModel_3485988898/新手指南.txt 第 2 章',
        '# 由 scripts/prepare_mm_dataset.py 自动生成',
        '# ============================================================',
        '',
        path_line,
        '',
        'train: images/train        # 训练集 主模态(RGB) 子目录（相对 path）',
        'val: images/val            # 验证集 主模态(RGB) 子目录',
        'test: images/test          # 测试集 主模态(RGB) 子目录',
        '',
        'modality:                  # 模态名 -> 图像目录名 映射（新版字段名，旧名 modalities 已弃用）',
        '  rgb: images              # 可见光图目录',
        '  ir: images_ir            # 红外图目录（与 RGB 同名配对）',
        '  # depth: images_depth    # 如需深度模态，先用 depthGen.py 生成后取消本行注释',
        '',
        'modality_used:             # 本次训练选用的模态组合（顺序：[主模态, 次模态 X]）',
        '  - rgb',
        '  - ir',
        '',
        'labels:                    # 标签目录映射（双头独立标签模式）',
        '  rgb: labels              # 可见光标签（来自 visible.json）',
        '  ir: labels_ir            # 红外标签（来自 infrared.json）',
        '  # 空标签不代表该模态真实背景；请读取 frame_metadata 中的 valid_*',
        '',
        'frame_metadata: metadata  # 每帧有效模态与序列信息',
        f'pair_policy: {pair_policy}',
        '',
        '# ---- 通道与类别（数据层构造多通道图像时必需，缺失会在 dataset 初始化时报 KeyError）----',
        'channels: 3                # 主模态(RGB) 通道数',
        'Xch: 3                     # 次模态(IR) 通道数（红外按 3 通道读取）',
        'nc: 1                      # 类别数（与下方 names 条目数一致）',
        '',
        'names:                     # 类别名（nc 由条目数自动推断）',
        '  0: UAV',
        '',
    ]
    (out_root / 'data.yaml').write_text('\n'.join(lines), encoding='utf-8')


def convert(splits, out_root: Path, step: int, size, limit_seq=None,
            include_negative: bool = INCLUDE_NEGATIVE, label_from: str = 'dual',
            pair_policy: str = 'both'):
    """遍历 Anti-UAV300 的 train/val/test，抽帧导出多模态配对数据集。

    label_from: 'dual'（默认）同时产出 labels/（可见光 json）与 labels_ir/（红外 json）
                两套独立标签；'vis'/'ir' 兼容旧行为，只写一份共用 labels/。
                详见模块开头说明第 3 条。
    """
    src_root = config.ANTI_UAV300
    if not src_root.exists():
        raise FileNotFoundError(
            f'找不到 Anti-UAV300 原始数据集：{src_root}\n'
            f'请检查 scripts/config.py 中的 ANTI_UAV300 配置。')

    tw, th = int(size[0]), int(size[1])
    if pair_policy not in {'both', 'any', 'all'}:
        raise ValueError(f'pair_policy 必须为 both/any/all，实得 {pair_policy}')

    stat = {s: {'pairs': 0, 'neg': 0, 'seq': 0, 'drop_vis': 0, 'drop_ir': 0,
                'drop_both': 0, 'fail': 0, 'kinds': {'both': 0, 'only_rgb': 0,
                'only_ir': 0, 'background': 0}}
            for s in splits}
    metadata = {s: {} for s in splits}
    t0 = time.time()

    for split in splits:
        seq_root = src_root / split
        if not seq_root.exists():
            print(f'[跳过] 原始 split 不存在: {seq_root}')
            continue
        # 预建输出目录（双头模式同时产出 labels=RGB 与 labels_ir=IR 两套独立标签）
        for d in (out_root / 'images' / split,
                  out_root / 'images_ir' / split,
                  out_root / 'labels' / split,
                  out_root / 'labels_ir' / split):
            d.mkdir(parents=True, exist_ok=True)
        (out_root / 'metadata').mkdir(parents=True, exist_ok=True)

        seqs = sorted(p for p in seq_root.iterdir() if p.is_dir())
        if limit_seq:
            seqs = seqs[:limit_seq]
        print(f'\n[{split}] 序列数 {len(seqs)}，抽帧步长 {step}，画布 {tw}x{th}')

        for si, seq in enumerate(seqs, 1):
            vis_video = seq / 'visible.mp4'
            ir_video = seq / 'infrared.mp4'
            vis_json = seq / 'visible.json'
            ir_json = seq / 'infrared.json'
            if not (vis_video.exists() and ir_video.exists()
                    and vis_json.exists() and ir_json.exists()):
                continue

            vis_anno = json.loads(vis_json.read_text(encoding='utf-8'))
            ir_anno = json.loads(ir_json.read_text(encoding='utf-8'))
            vis_exist = vis_anno.get('exist')
            vis_rect = vis_anno.get('gt_rect')
            ir_exist = ir_anno.get('exist')
            ir_rect = ir_anno.get('gt_rect')

            cap_v = cv2.VideoCapture(str(vis_video))
            cap_i = cv2.VideoCapture(str(ir_video))
            if not (cap_v.isOpened() and cap_i.isOpened()):
                cap_v.release()
                cap_i.release()
                print(f'  [跳过] 视频打不开: {seq.name}')
                continue

            vis_w = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            vis_h = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
            ir_w = int(cap_i.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            ir_h = int(cap_i.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 512
            # 双头模式（默认 label_from='dual'）产出两套独立标签：
            #   labels/     <- visible.json（RGB，源尺寸 vis_w x vis_h）
            #   labels_ir/  <- infrared.json（IR，源尺寸 ir_w x ir_h）
            # 兼容旧行为：label_from='vis'|'ir' 时只写一份共用 labels/（对应单一模态源尺寸）
            if label_from == 'ir':
                lbl_w, lbl_h = ir_w, ir_h
            else:
                lbl_w, lbl_h = vis_w, vis_h
            stat[split]['seq'] += 1

            idx = 0
            while True:
                # grab 只取帧不解码返回，比 read 快，跳过帧几乎零成本
                ok_v = cap_v.grab()
                ok_i = cap_i.grab()
                if not (ok_v and ok_i):
                    break
                if idx % step != 0:
                    idx += 1
                    continue

                vb = _safe_rect(vis_rect, vis_exist, idx)
                ib = _safe_rect(ir_rect, ir_exist, idx)
                valid_rgb = vb is not None
                valid_ir = ib is not None
                if valid_rgb and valid_ir:
                    kind = 'both'
                elif valid_rgb:
                    kind = 'only_rgb'
                elif valid_ir:
                    kind = 'only_ir'
                else:
                    kind = 'background'

                keep = (pair_policy == 'all'
                        or (pair_policy == 'any' and (valid_rgb or valid_ir))
                        or (pair_policy == 'both' and valid_rgb and valid_ir))
                if not keep:
                    if kind == 'only_rgb':
                        stat[split]['drop_ir'] += 1
                    elif kind == 'only_ir':
                        stat[split]['drop_vis'] += 1
                    elif kind == 'background':
                        stat[split]['drop_both'] += 1
                    idx += 1
                    continue

                ok_rv, f_v = cap_v.retrieve()
                ok_ri, f_i = cap_i.retrieve()
                if not (ok_rv and ok_ri):
                    break

                stem = f'{seq.name}_{idx:05d}'
                w1 = _save_img(out_root / 'images' / split / f'{stem}.jpg',
                               cv2.resize(f_v, (tw, th)))
                w2 = _save_img(out_root / 'images_ir' / split / f'{stem}.jpg',
                               cv2.resize(f_i, (tw, th)))
                if not (w1 and w2):
                    stat[split]['fail'] += 1
                    idx += 1
                    continue
                # 双头模式：RGB 标签用 visible 框 + vis 尺寸；IR 标签用 infrared 框 + ir 尺寸
                if label_from == 'dual':
                    _write_label(out_root / 'labels' / split / f'{stem}.txt', vb, vis_w, vis_h)
                    _write_label(out_root / 'labels_ir' / split / f'{stem}.txt', ib, ir_w, ir_h)
                else:
                    lbl_box = ib if label_from == 'ir' else vb
                    _write_label(out_root / 'labels' / split / f'{stem}.txt', lbl_box, lbl_w, lbl_h)
                metadata[split][stem] = {
                    'valid_rgb': bool(valid_rgb),
                    'valid_ir': bool(valid_ir),
                    'kind': kind,
                    'sequence': seq.name,
                    'frame_index': int(idx),
                }
                stat[split]['pairs'] += 1
                stat[split]['kinds'][kind] += 1
                if kind == 'background':
                    stat[split]['neg'] += 1
                idx += 1

            cap_v.release()
            cap_i.release()
            if si % 10 == 0 or si == len(seqs):
                el = time.time() - t0
                print(f'  {si}/{len(seqs)} 序列  当前配对 {stat[split]["pairs"]}  '
                      f'已耗时 {el/60:.1f} min')

    for split, frames in metadata.items():
        (out_root / 'metadata' / f'{split}.json').write_text(
            json.dumps({'version': 1, 'split': split, 'frames': frames},
                       ensure_ascii=False, indent=2), encoding='utf-8')
    write_data_yaml(out_root, pair_policy=pair_policy)
    return stat


def main():
    parser = argparse.ArgumentParser(description='Anti-UAV300 -> MutilModel 多模态数据集')
    parser.add_argument('--out', default=str(config.OUT_ROOT),
                        help=f'输出根目录（默认 {config.OUT_ROOT}）')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                        help='要处理的 split（默认 train val test）')
    parser.add_argument('--step', type=int, default=config.FRAME_STEP,
                        help=f'抽帧步长，每 step 帧取 1 帧（默认 {config.FRAME_STEP}）')
    parser.add_argument('--size', nargs=2, type=int, default=list(DEFAULT_SIZE),
                        help=f'统一画布 宽 高（默认 {DEFAULT_SIZE[0]} {DEFAULT_SIZE[1]}）')
    parser.add_argument('--limit-seq', type=int, default=None,
                        help='每个 split 最多处理多少个序列（试跑用）')
    parser.add_argument('--negatives', action='store_true',
                        help='兼容旧参数：等价于 --pair-policy all（仅在未显式指定时生效）')
    parser.add_argument('--pair-policy', choices=['both', 'any', 'all'], default='both',
                        help='帧保留策略：both=旧行为；any=任一模态有目标（推荐）；all=含纯背景')
    parser.add_argument('--label-from', choices=['vis', 'ir', 'dual'], default='dual',
                        help='标注来源：dual=两套独立标签(labels/ + labels_ir/，默认)；'
                             'vis/ir=仅一份共用 labels/（分别取自可见光/红外）')
    args = parser.parse_args()

    out_root = Path(args.out)
    # OpenCV 在 Windows 下无法向含中文的路径写图（且静默失败），提前拦截
    if not str(out_root.resolve()).isascii():
        raise SystemExit(f'输出路径含非 ASCII 字符，OpenCV 写图会静默失败：{out_root}\n'
                         f'请改用纯英文路径，例如 D:/uav_data')
    out_root.mkdir(parents=True, exist_ok=True)

    print('=' * 68)
    print(f'原始数据集 : {config.ANTI_UAV300}')
    print(f'输出数据集 : {out_root}')
    print(f'抽帧步长   : {args.step}      画布: {args.size[0]}x{args.size[1]}  '
          f'标注来源: {args.label_from}')
    print('=' * 68)

    pair_policy = 'all' if args.negatives and args.pair_policy == 'both' else args.pair_policy
    stat = convert(args.splits, out_root, args.step, args.size,
                   args.limit_seq, args.negatives, args.label_from, pair_policy)

    print('\n' + '=' * 68)
    total = 0
    fail_total = 0
    for split in args.splits:
        s = stat[split]
        n = len(list((out_root / 'images' / split).glob('*.jpg')))
        total += n
        fail_total += s['fail']
        print(f'  {split:5s} 序列 {s["seq"]:4d}  图像 {n:7d}  负样本 {s["neg"]:6d}  '
              f'(丢弃: 缺红外 {s["drop_ir"]}, 缺可见光 {s["drop_vis"]}, '
              f'双侧无目标 {s["drop_both"]})  类型={s["kinds"]}')
    print(f'  合计图像数: {total}')
    print(f'  data.yaml : {out_root / "data.yaml"}')
    print('=' * 68)
    if fail_total:
        print(f'[警告] 有 {fail_total} 帧图片写盘失败，请确认输出目录为纯英文路径！')


if __name__ == '__main__':
    main()

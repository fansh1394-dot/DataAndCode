# -*- coding: utf-8 -*-
"""把 UAV-CB 双光谱检测数据集转换成 MutilModel 多模态检测数据集。

输出结构与 prepare_mm_dataset.py 完全一致，根目录默认 config.OUT_ROOT_UCB
（即 D:/uav_data_ucb），可直接被 trainMM.py（YOLOMM 双头+融合）读取：

    D:/uav_data_ucb/
    ├── images/{train,val,test}/<scene>_<grp>_<idx>.jpg      主模态 RGB（可见光）
    ├── images_ir/{train,val,test}/<scene>_<grp>_<idx>.jpg   X 模态 IR（红外，同名）
    ├── labels/{train,val,test}/<scene>_<grp>_<idx>.txt      RGB 标签（visible.json）
    ├── labels_ir/{train,val,test}/<scene>_<grp>_<idx>.txt   IR  标签（thermal.json）
    └── data.yaml

原始数据组织（数据集/UAV-CB）：
    <scene>/visible/<scene>_visible_<grp>_<idx>.jpg + 同名 .json
    <scene>/thermal/<scene>_thermal_<grp>_<idx>.jpg + 同名 .json
    scene ∈ {building, cloud, ground, powerline, vegetation}，grp ∈ {1, 2}
    标注为 LabelMe 格式，shape_type=rectangle，单类 drone。

与 prepare_mm_dataset.py 一致的关键约定：
  1) 两个模态文件名主干严格一致（本脚本统一改用 <scene>_<grp>_<idx>，
     剥掉 visible/thermal 字样，满足 images/ 与 images_ir/ 同名要求）。
  2) 两模态原始分辨率不同（可见光 1920x1080、红外 640x512），统一缩放到 --size
     画布后落盘；标签按各自源尺寸归一化，因此缩放不影响坐标正确性。
  3) 双头独立标签：labels/ 取 visible.json 的框（归一化于 1920x1080），
     labels_ir/ 取 thermal.json 的框（归一化于 640x512）。两模态视场不同，
     各用自己镜头的真实框，不做跨模态标签复用。

划分策略（--split-mode group，默认）：
    帧号索引是乱序抽样序号，同组帧来自同一次飞行，因此按「组」切分以防泄漏：
      train ← 全部 grp=1（5 个场景）
      val   ← 各场景 grp=2 的前一半
      test  ← 各场景 grp=2 的后一半
    这样 train/val/test 都覆盖全部 5 类背景。

用法（工作目录 = 项目根目录）：
    python scripts\\prepare_ucb_dataset.py                 # 默认输出 D:/uav_data_ucb
    python scripts\\prepare_ucb_dataset.py --size 1280 720 # 换画布
    python scripts\\prepare_ucb_dataset.py --out D:/uav_data   # 并入主数据集（谨慎）
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import config
except ImportError:  # 从其它目录运行时兜底
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config

# 默认画布 (宽, 高)：与 prepare_mm_dataset.py 保持一致，便于与 Anti-UAV300 混训
DEFAULT_SIZE = (640, 512)
JPEG_QUALITY = 95

SCENES = ('building', 'cloud', 'ground', 'powerline', 'vegetation')


def imread_unicode(path: Path):
    """读图。源数据位于中文路径下，cv2.imread 会静默失败，必须走 fromfile+imdecode。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def save_img(path: Path, img) -> bool:
    """写图并返回是否成功（cv2.imwrite 在非 ASCII 路径下会静默失败）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))


def read_box(json_path: Path):
    """从 LabelMe JSON 读第一个 rectangle 框，返回 ([x,y,w,h] 或 None, 图宽, 图高)。"""
    try:
        anno = json.loads(json_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None, None, None
    w = anno.get('imageWidth')
    h = anno.get('imageHeight')
    shapes = anno.get('shapes') or []
    if not shapes:
        return None, w, h
    pts = np.asarray(shapes[0]['points'], dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return None, w, h
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    if x1 <= x0 or y1 <= y0:
        return None, w, h
    return [x0, y0, x1 - x0, y1 - y0], w, h


def write_label(path: Path, box, src_w: int, src_h: int):
    """写 YOLO 标注。box 为该模态自身源图的像素框；归一化后与画布缩放无关。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        if box is None:
            return
        x, y, w, h = box
        cx = min(max((x + w / 2.0) / src_w, 0.0), 1.0)
        cy = min(max((y + h / 2.0) / src_h, 0.0), 1.0)
        nw = min(max(w / src_w, 0.0), 1.0)
        nh = min(max(h / src_h, 0.0), 1.0)
        f.write(f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n')


def write_data_yaml(out_root: Path):
    """写出 data.yaml，字段与 prepare_mm_dataset.py 完全一致（幂等）。"""
    lines = [
        '# ============================================================',
        '# 双光谱（可见光 RGB + 红外 IR）多模态无人机检测 数据集配置',
        '# 目录结构遵循 MutilModel_3485988898/新手指南.txt 第 2 章',
        '# 由 scripts/prepare_ucb_dataset.py 自动生成（数据源：UAV-CB）',
        '# ============================================================',
        '',
        f'path: {out_root.resolve().as_posix()}'.ljust(40) +
        '# 数据集根目录（只能绝对路径；须为纯 ASCII 路径）',
        '',
        'train: images/train        # 训练集 主模态(RGB) 子目录（相对 path）',
        'val: images/val            # 验证集 主模态(RGB) 子目录',
        'test: images/test          # 测试集 主模态(RGB) 子目录',
        '',
        'modality:                  # 模态名 -> 图像目录名 映射（新版字段名，旧名 modalities 已弃用）',
        '  rgb: images              # 可见光图目录',
        '  ir: images_ir            # 红外图目录（与 RGB 同名配对）',
        '',
        'modality_used:             # 本次训练选用的模态组合（顺序：[主模态, 次模态 X]）',
        '  - rgb',
        '  - ir',
        '',
        'labels:                    # 标签目录映射（双头独立标签模式）',
        '  rgb: labels              # 可见光标签（来自 visible.json）',
        '  ir: labels_ir            # 红外标签（来自 thermal.json）',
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


def collect_pairs(src_root: Path):
    """扫描源数据，返回 (scene, grp, idx, vis_jpg, vis_json, tir_jpg, tir_json) 列表。"""
    items = []
    for scene in SCENES:
        vis_dir = src_root / scene / 'visible'
        tir_dir = src_root / scene / 'thermal'
        if not vis_dir.is_dir() or not tir_dir.is_dir():
            print(f'  [跳过] 场景目录缺失: {scene}')
            continue
        for vis_jpg in sorted(vis_dir.glob('*.jpg')):
            # building_visible_1_000001 -> grp=1 idx=000001
            parts = vis_jpg.stem.split('_')
            if len(parts) < 4:
                continue
            grp, idx = parts[-2], parts[-1]
            tir_jpg = tir_dir / f'{scene}_thermal_{grp}_{idx}.jpg'
            vis_json = vis_jpg.with_suffix('.json')
            tir_json = tir_jpg.with_suffix('.json')
            if not (tir_jpg.exists() and vis_json.exists() and tir_json.exists()):
                continue
            items.append((scene, grp, idx, vis_jpg, vis_json, tir_jpg, tir_json))
    return items


def assign_split(grp: str, order: int, total_in_group: int) -> str:
    """决定样本归属的 split。按组切分，杜绝同一次飞行的帧跨集泄漏。"""
    if grp == '1':
        return 'train'
    return 'val' if order < total_in_group / 2.0 else 'test'


def convert(out_root: Path, size):
    src_root = config.UAV_CB
    if not src_root.exists():
        raise FileNotFoundError(
            f'找不到 UAV-CB 原始数据集：{src_root}\n'
            f'请检查 scripts/config.py 中的 UAV_CB 配置。')

    tw, th = int(size[0]), int(size[1])
    items = collect_pairs(src_root)
    if not items:
        raise SystemExit(f'未在 {src_root} 下扫描到任何有效配对，请检查目录结构。')

    # 统计每个 (scene, grp) 组的规模，用于 group 模式切分
    group_total = {}
    for scene, grp, *_ in items:
        group_total[(scene, grp)] = group_total.get((scene, grp), 0) + 1
    group_seen = {}

    for d in ('images', 'images_ir', 'labels', 'labels_ir'):
        for sp in ('train', 'val', 'test'):
            (out_root / d / sp).mkdir(parents=True, exist_ok=True)

    stat = {sp: {'pairs': 0, 'fail': 0, 'no_box': 0} for sp in ('train', 'val', 'test')}
    for scene, grp, idx, vis_jpg, vis_json, tir_jpg, tir_json in items:
        key = (scene, grp)
        order = group_seen.get(key, 0)
        group_seen[key] = order + 1
        split = assign_split(grp, order, group_total[key])

        vbox, vw, vh = read_box(vis_json)
        tbox, tw_src, th_src = read_box(tir_json)
        if vbox is None or tbox is None:
            stat[split]['no_box'] += 1
            continue

        img_v = imread_unicode(vis_jpg)
        img_t = imread_unicode(tir_jpg)
        if img_v is None or img_t is None:
            stat[split]['fail'] += 1
            continue
        # JSON 里记录的尺寸优先（个别文件缺失时回退到实际读到的尺寸）
        vw = int(vw or img_v.shape[1])
        vh = int(vh or img_v.shape[0])
        tw_src = int(tw_src or img_t.shape[1])
        th_src = int(th_src or img_t.shape[0])

        stem = f'{scene}_{grp}_{idx}'
        ok_v = save_img(out_root / 'images' / split / f'{stem}.jpg',
                        cv2.resize(img_v, (tw, th)))
        ok_t = save_img(out_root / 'images_ir' / split / f'{stem}.jpg',
                        cv2.resize(img_t, (tw, th)))
        if not (ok_v and ok_t):
            stat[split]['fail'] += 1
            continue

        write_label(out_root / 'labels' / split / f'{stem}.txt', vbox, vw, vh)
        write_label(out_root / 'labels_ir' / split / f'{stem}.txt', tbox, tw_src, th_src)
        stat[split]['pairs'] += 1

    write_data_yaml(out_root)
    return stat


def main():
    parser = argparse.ArgumentParser(description='UAV-CB -> MutilModel 多模态数据集')
    parser.add_argument('--out', default=str(config.OUT_ROOT_UCB),
                        help=f'输出根目录（默认 {config.OUT_ROOT_UCB}）')
    parser.add_argument('--size', nargs=2, type=int, default=list(DEFAULT_SIZE),
                        help=f'统一画布 宽 高（默认 {DEFAULT_SIZE[0]} {DEFAULT_SIZE[1]}）')
    args = parser.parse_args()

    out_root = Path(args.out)
    if not str(out_root.resolve()).isascii():
        raise SystemExit(f'输出路径含非 ASCII 字符，OpenCV 写图会静默失败：{out_root}\n'
                         f'请改用纯英文路径，例如 D:/uav_data_ucb')
    out_root.mkdir(parents=True, exist_ok=True)

    print('=' * 68)
    print(f'原始数据集 : {config.UAV_CB}')
    print(f'输出数据集 : {out_root}')
    print(f'画布       : {args.size[0]}x{args.size[1]}')
    print('=' * 68)

    stat = convert(out_root, args.size)

    print('\n' + '=' * 68)
    total = 0
    for sp in ('train', 'val', 'test'):
        n = len(list((out_root / 'images' / sp).glob('*.jpg')))
        total += n
        print(f'  {sp:5s} 图像 {n:6d}   (无框丢弃 {stat[sp]["no_box"]}, 读图失败 {stat[sp]["fail"]})')
    print(f'  合计图像数: {total}')
    print(f'  data.yaml : {out_root / "data.yaml"}')
    print('=' * 68)


if __name__ == '__main__':
    main()
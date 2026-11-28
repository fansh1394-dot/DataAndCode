# -*- coding: utf-8 -*-
r"""为既有双模态数据集补出 ``labels_ir/``（红外坐标系标签），并在 data.yaml 写入双标签映射。

为什么需要这个脚本
------------------
``scripts/prepare_mm_dataset.py`` 早期版本只产出 ``labels/``（来自 visible.json），
不含 ``labels_ir/``。但「双头 + 融合分支」架构要求：

    rgb  头 ← labels/      （visible.json，RGB 坐标系）
    ir   头 ← labels_ir/   （infrared.json，IR 坐标系）
    fuse 头 ← labels/      （融合主坐标系为 RGB）

缺 ``labels_ir/`` 时数据层会**静默降级**（``dual_labels_configured=False``），
IR 头拿不到监督、红外图上框系统性偏移，而训练**不会报任何错**。

与 prepare_mm_dataset.py 的区别
-------------------------------
本脚本**不重新抽帧、不重写图片**，只补标签。理由：

1. 图片已经定盘（28381/11601/15874 张），重抽帧会引入不确定性；
2. 文件名已编码足够信息：``{序列名}_{帧号:05d}.jpg``，
   例如 ``20190925_101846_1_4_00060.jpg`` → 序列 ``20190925_101846_1_4``、帧号 60；
3. 因此可直接按文件名回查 ``infrared.json`` 的第 60 个 ``gt_rect``，
   按 IR 源尺寸归一化后写出标签。**无需碰视频，速度极快。**

归一化坐标的正确性
------------------
YOLO 标签是归一化坐标，与图像被缩放到什么尺寸无关。
本脚本用 **IR 源尺寸**（``infrared.mp4`` 的宽高）归一化，与
``prepare_mm_dataset.py`` 双头模式完全一致，因此两套标签在同一坐标系语义下可比。

用法
----
    # 预览（不写盘）：确认序列名能对上、统计将写出多少标签
    python scripts/gen_labels_ir.py --root D:/uav_data --dry-run

    # 实际生成
    python scripts/gen_labels_ir.py --root D:/uav_data

    # 只处理某个 split
    python scripts/gen_labels_ir.py --root D:/uav_data --splits val

    # 覆盖已有 labels_ir（默认跳过已存在的文件）
    python scripts/gen_labels_ir.py --root D:/uav_data --overwrite

    # 顺带把 data.yaml 的 labels 映射写成双标签
    python scripts/gen_labels_ir.py --root D:/uav_data --fix-yaml

注意
----
- 输出根目录必须是**纯 ASCII 绝对路径**（OpenCV/Python 在中文路径下有历史坑）；
- 脚本会校验 ``labels_ir`` 与 ``images`` 的 **1:1 对齐**，不齐会明确报错；
- 若某帧在 infrared.json 中无有效框，会写出**空文件**（= 背景负样本），
  而不是跳过该样本 —— 这与训练侧 ``_load_ir_labels`` 的处理一致，保证 1:1。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
#: 从 ``{seq}_{idx:05d}.jpg`` 提取序列名与帧号
STEM_RE = re.compile(r'^(?P<seq>.+)_(?P<idx>\d{5})$')

#: 允许的图片后缀
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')

#: labels_ir 写出格式：与 prepare_mm_dataset._write_label 完全一致
LABEL_FMT = '0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n'


def _safe_rect(rect, exist, idx):
    """取出第 idx 帧的有效框 [x, y, w, h]；无效返回 None。

    与 prepare_mm_dataset._safe_rect 保持完全一致，避免两处逻辑漂移。
    """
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


def _rect_to_norm(box, src_w: int, src_h: int):
    """像素框 [x, y, w, h] -> 归一化 (cx, cy, nw, nh)，带裁剪。

    与 prepare_mm_dataset._write_label 的换算完全一致。
    """
    x, y, w, h = box
    cx = min(max((x + w / 2.0) / src_w, 0.0), 1.0)
    cy = min(max((y + h / 2.0) / src_h, 0.0), 1.0)
    nw = min(max(w / src_w, 0.0), 1.0)
    nh = min(max(h / src_h, 0.0), 1.0)
    return cx, cy, nw, nh


def _load_json(p: Path):
    """读 json，失败返回 None（不抛异常，便于批量跳过坏序列）。"""
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


def _probe_video_size(video: Path):
    """读取视频宽高（像素）。返回 (w, h) 或 None。

    为什么需要它：``infrared.json`` 只给像素框，归一化必须知道 IR 源尺寸。
    优先用 OpenCV 读元数据；若 cv2 不可用则回退到 json 自带的 height/width。
    """
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        return None
    return w, h


def _resolve_ir_size(seq_dir: Path, ir_anno: dict, cache: dict):
    """确定某个序列的 IR 源尺寸，带缓存。

    取值优先级：
      1. OpenCV 读 infrared.mp4 的真实宽高（最可靠）
      2. infrared.json 里的 height/width 字段
      3. 全部失败 -> 返回 None，该序列跳过并计入错误
    """
    key = str(seq_dir)
    if key in cache:
        return cache[key]

    size = None
    video = seq_dir / 'infrared.mp4'
    if video.exists():
        size = _probe_video_size(video)

    if size is None:
        w = ir_anno.get('width')
        h = ir_anno.get('height')
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
            size = (int(w), int(h))

    cache[key] = size
    return size


def build_index(images_split_dir: Path):
    """扫描某 split 的图片，按序列名聚合 -> {seq_name: [(idx, stem), ...]}。"""
    index: dict[str, list[tuple[int, str]]] = {}
    bad_names = []
    for p in sorted(images_split_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        m = STEM_RE.match(p.stem)
        if not m:
            bad_names.append(p.name)
            continue
        index.setdefault(m.group('seq'), []).append((int(m.group('idx')), p.stem))
    return index, bad_names


def process_split(split: str, root: Path, src_root: Path, overwrite: bool, dry_run: bool):
    """处理单个 split，返回统计 dict。"""
    images_split = root / 'images' / split
    labels_ir_split = root / 'labels_ir' / split
    seq_root = src_root / split

    stat = {'seq_ok': 0, 'seq_missing': 0, 'seq_nosize': 0,
            'written': 0, 'empty': 0, 'skipped': 0, 'stale': 0, 'nojson': 0}

    if not images_split.exists():
        print(f'  [跳过] 图片目录不存在: {images_split}')
        return stat

    index, bad_names = build_index(images_split)
    if bad_names:
        print(f'  [警告] {len(bad_names)} 个文件名不符合 "序列_5位帧号" 规范，已忽略')
        for n in bad_names[:3]:
            print(f'        例: {n}')

    if not dry_run:
        labels_ir_split.mkdir(parents=True, exist_ok=True)

    size_cache: dict = {}
    n_seq = len(index)
    print(f'  发现 {n_seq} 个序列、{sum(len(v) for v in index.values())} 张图片')

    for si, (seq_name, items) in enumerate(sorted(index.items()), 1):
        seq_dir = seq_root / seq_name
        ir_json = seq_dir / 'infrared.json'

        if not seq_dir.exists() or not ir_json.exists():
            stat['seq_missing'] += 1
            print(f'  [警告] 源序列或 infrared.json 缺失: {seq_name}')
            continue

        ir_anno = _load_json(ir_json)
        if ir_anno is None:
            stat['nojson'] += 1
            print(f'  [警告] infrared.json 解析失败: {seq_name}')
            continue

        ir_size = _resolve_ir_size(seq_dir, ir_anno, size_cache)
        if ir_size is None:
            stat['seq_nosize'] += 1
            print(f'  [警告] 无法确定 IR 源尺寸，跳过: {seq_name}')
            continue

        ir_w, ir_h = ir_size
        ir_exist = ir_anno.get('exist')
        ir_rect = ir_anno.get('gt_rect')
        stat['seq_ok'] += 1

        for idx, stem in items:
            out_path = labels_ir_split / f'{stem}.txt'
            if out_path.exists() and not overwrite:
                stat['skipped'] += 1
                continue

            box = _safe_rect(ir_rect, ir_exist, idx)
            if box is None:
                content = ''
                stat['empty'] += 1
            else:
                cx, cy, nw, nh = _rect_to_norm(box, ir_w, ir_h)
                content = LABEL_FMT.format(cx=cx, cy=cy, nw=nw, nh=nh)
                stat['written'] += 1

            if not dry_run:
                out_path.write_text(content, encoding='utf-8')

        if si % 20 == 0 or si == n_seq:
            print(f'    {si}/{n_seq} 序列  已写 {stat["written"]}  空 {stat["empty"]}')

    # ---- 1:1 对齐校验（核心安全网）----
    n_img = sum(len(v) for v in index.values())
    if not dry_run:
        n_lbl = len(list(labels_ir_split.glob('*.txt')))
        if n_lbl != n_img:
            stat['stale'] = n_img - n_lbl
            print(f'  [错误] 1:1 校验失败：images={n_img}  labels_ir={n_lbl}  '
                  f'差值={n_img - n_lbl}')
            print(f'         训练侧要求严格 1:1，请检查上面的警告序列。')
        else:
            print(f'  [OK] 1:1 对齐校验通过：{n_lbl} 条标签 == {n_img} 张图片')
    else:
        print(f'  [dry-run] 将写出 {stat["written"]} 条有效标签、{stat["empty"]} 条空标签，'
              f'共 {n_img} 条（与图片数一致）')

    return stat


def fix_data_yaml(root: Path, dry_run: bool):
    """在 data.yaml 中写入双标签映射；同时补齐缺失的 channels/Xch/nc。

    为什么要做这一步：数据层通过 ``labels`` 映射判断是否启用双标签。
    映射缺失时 ``dual_labels_configured=False``，IR 头静默失去监督。
    """
    yaml_path = root / 'data.yaml'
    if not yaml_path.exists():
        print(f'[错误] data.yaml 不存在: {yaml_path}')
        return False

    try:
        import yaml
    except ImportError:
        print('[错误] 需要 PyYAML 才能改写 data.yaml：pip install pyyaml')
        return False

    data = yaml.safe_load(yaml_path.read_text(encoding='utf-8')) or {}
    changed = []

    if not isinstance(data.get('labels'), dict):
        data['labels'] = {'rgb': 'labels', 'ir': 'labels_ir'}
        changed.append('labels 映射（双标签）')
    else:
        lm = data['labels']
        if lm.get('rgb') != 'labels' or lm.get('ir') != 'labels_ir':
            data['labels'] = {'rgb': 'labels', 'ir': 'labels_ir'}
            changed.append('labels 映射（已修正为 labels / labels_ir）')

    for k, v in (('channels', 3), ('Xch', 3), ('nc', 1)):
        if k not in data:
            data[k] = v
            changed.append(k)

    if not changed:
        print('[data.yaml] 已含双标签映射与通道字段，无需修改')
        return True

    print(f'[data.yaml] 将写入: {", ".join(changed)}')
    if dry_run:
        print('           (dry-run，未写盘)')
        return True

    bak = yaml_path.with_suffix('.yaml.bak_irgen')
    if not bak.exists():
        bak.write_text(yaml_path.read_text(encoding='utf-8'), encoding='utf-8')
        print(f'           已备份原文件 -> {bak.name}')

    yaml_path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    print(f'           已更新 {yaml_path}')
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description='为既有双模态数据集补出 labels_ir/（红外坐标系标签）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='示例：\n'
               '  python scripts/gen_labels_ir.py --root D:/uav_data --dry-run\n'
               '  python scripts/gen_labels_ir.py --root D:/uav_data\n')
    ap.add_argument('--root', required=True,
                    help='数据集根目录（含 images/ images_ir/ labels/ data.yaml）')
    ap.add_argument('--src', default=None,
                    help='Anti-UAV300 源目录（默认读 scripts/config.py 的 ANTI_UAV300）')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                    help='要处理的 split（默认 train val test）')
    ap.add_argument('--overwrite', action='store_true',
                    help='覆盖已存在的 labels_ir 文件（默认跳过）')
    ap.add_argument('--fix-yaml', action='store_true',
                    help='顺带把 data.yaml 的 labels 映射改为双标签并补通道字段')
    ap.add_argument('--dry-run', action='store_true',
                    help='只扫描与统计，不写任何文件')
    args = ap.parse_args()

    root = Path(args.root)
    # OpenCV 在 Windows 下向含中文的路径写文件会静默失败，提前拦截
    if not str(root.resolve()).isascii():
        print(f'[错误] 数据集路径含非 ASCII 字符：{root}')
        print('       请改用纯英文路径，例如 D:/uav_data')
        return 2
    if not root.exists():
        print(f'[错误] 数据集根目录不存在：{root}')
        return 2

    # 解析源数据集位置
    if args.src:
        src_root = Path(args.src)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import config as _cfg
            src_root = Path(_cfg.ANTI_UAV300)
        except Exception as e:
            print(f'[错误] 无法从 scripts/config.py 读取 ANTI_UAV300：{e}')
            print('       请用 --src 显式指定源数据集路径')
            return 2

    if not src_root.exists():
        print(f'[错误] 源数据集不存在：{src_root}')
        print('       请用 --src 指定正确路径')
        return 2

    print('=' * 74)
    print('补出 labels_ir/（红外坐标系标签）')
    print('=' * 74)
    print(f'  数据集根目录 : {root}')
    print(f'  源数据集     : {src_root}')
    print(f'  处理 split   : {", ".join(args.splits)}')
    print(f'  模式         : {"dry-run（不写盘）" if args.dry_run else "写入"}'
          f'{"，覆盖已存在" if args.overwrite else "，跳过已存在"}')
    print('=' * 74)

    t0 = time.time()
    totals = {'written': 0, 'empty': 0, 'skipped': 0, 'seq_ok': 0,
              'seq_missing': 0, 'seq_nosize': 0, 'nojson': 0, 'stale': 0}

    for split in args.splits:
        print(f'\n[{split}]')
        st = process_split(split, root, src_root, args.overwrite, args.dry_run)
        for k in totals:
            totals[k] += st.get(k, 0)

    # ---- data.yaml ----
    if args.fix_yaml:
        print('\n[data.yaml]')
        fix_data_yaml(root, args.dry_run)

    # ---- 汇总 ----
    print('\n' + '=' * 74)
    print('汇总')
    print('=' * 74)
    print(f'  成功处理序列   : {totals["seq_ok"]}')
    print(f'  写出有效标签   : {totals["written"]}')
    print(f'  写出空标签     : {totals["empty"]}（背景负样本，保证 1:1）')
    print(f'  跳过（已存在） : {totals["skipped"]}')
    if totals['seq_missing']:
        print(f'  [警告] 源序列缺失 : {totals["seq_missing"]}')
    if totals['seq_nosize']:
        print(f'  [警告] 源尺寸未知 : {totals["seq_nosize"]}')
    if totals['nojson']:
        print(f'  [警告] json 解析失败 : {totals["nojson"]}')
    print(f'  耗时           : {(time.time() - t0) / 60:.1f} min')
    print('=' * 74)

    if args.dry_run:
        print('\n这是 dry-run，未写任何文件。去掉 --dry-run 即实际生成。')
        return 0

    if totals['seq_missing'] or totals['seq_nosize'] or totals['nojson']:
        print('\n[注意] 存在被跳过的序列，1:1 校验可能不通过。')
        print('       若校验失败，训练侧 _load_ir_labels 会把缺失样本记为背景（不丢弃样本），')
        print('       但那些样本的 IR 监督信号会丢失，建议先修复源数据。')

    print('\n下一步：')
    print(f'  1) 确认 data.yaml 含双标签映射（若上面未用 --fix-yaml，请手动补）：')
    print(f'       labels:')
    print(f'         rgb: labels')
    print(f'         ir: labels_ir')
    print(f'  2) 启动训练（训练日志应出现 "IR labels: N images ... dir=labels_ir"）：')
    print(f'       python train_full.py --route A --config dual-fusion '
          f'--data {root / "data.yaml"} --label-from keep')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

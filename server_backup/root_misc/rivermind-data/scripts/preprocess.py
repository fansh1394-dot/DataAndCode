# -*- coding: utf-8 -*-
"""双光谱反无人机数据集预处理脚本。

将本地目录中的异构反无人机数据集统一转换为 YOLO 检测格式，并生成
双光谱配对清单，供后续单模态微调、图像级融合微调与特征级融合使用。

统一输出目录结构（见 config.OUT_ROOT = <项目>/data）：
    rgb/        可见光单模态检测（DUT Anti-UAV + Anti-UAV300 可见光帧）
    ir/         红外单模态检测（Anti-UAV410 + Anti-UAV300 红外帧）
    fused/      双光谱图像级融合检测（由 Anti-UAV300 配对帧加权融合得到）
    ir_small/   红外小目标检测（SIRST-UAVB + IRSTD-1k，标签转自掩码/官方标注）
    pairs.txt   双光谱像素配对清单：visible 路径  infrared 路径  （空格分隔）

用法示例（在项目根目录执行）：
    cd c:\\Users\\不如喝茶去\\Desktop\\双光谱毕设
    python scripts\\preprocess.py --task all
    python scripts\\preprocess.py --task dut            # 仅处理可见光
    python scripts\\preprocess.py --task anti_uav300    # 仅处理双光谱视频对
"""
import argparse
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

import config

# 是否把“目标不存在（exist=0）”的帧导出为空标签负样本（有助于降低虚警）
INCLUDE_NEGATIVE = False


def extract_zip(zip_path: Path, dest: Path, overwrite: bool = False):
    """解压 zip 到 dest，已存在且非覆盖时跳过。"""
    if (dest / zip_path.stem).exists() and not overwrite:
        return dest / zip_path.stem
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return dest / zip_path.stem


def write_label(label_path: Path, boxes_xywh, img_w: int, img_h: int) -> bool:
    """将像素坐标 [x,y,w,h] 列表写入 YOLO 标注，返回是否有有效框。"""
    valid = False
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, 'w', encoding='utf-8') as f:
        for x, y, w, h in boxes_xywh:
            if w <= 0 or h <= 0:
                continue
            cx = (x + w / 2.0) / img_w
            cy = (y + h / 2.0) / img_h
            nw = w / img_w
            nh = h / img_h
            # 裁剪到 [0,1] 防止浮点越界
            cx, cy, nw, nh = [min(max(v, 0.0), 1.0) for v in (cx, cy, nw, nh)]
            f.write(f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n')
            valid = True
    return valid


def write_data_yaml(ds_dir: Path, name: str):
    """为一个 YOLO 数据集目录生成 ultralytics 所需的 data yaml。"""
    lines = [
        f'path: {ds_dir.resolve().as_posix()}',
        'train: images/train',
        'val: images/val',
        'names:',
        '  0: UAV',
    ]
    (ds_dir / f'{name}.yaml').write_text('\n'.join(lines), encoding='utf-8')


# ---------------------------------------------------------------- DUT 可见光
def process_dut():
    """DUT Anti-UAV（VOC 格式，可见光）——转 YOLO。"""
    out = config.OUT_ROOT / 'rgb'
    for split in ('train', 'val'):
        img_src = config.DUT_DET / split / 'img'
        xml_src = config.DUT_DET / split / 'xml'
        out_img = out / 'images' / split
        out_lbl = out / 'labels' / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        n = 0
        for xml_file in sorted(xml_src.glob('*.xml')):
            tree = ET.parse(xml_file)
            root = tree.getroot()
            size = root.find('size')
            w = int(float(size.find('width').text))
            h = int(float(size.find('height').text))
            boxes = []
            for obj in root.findall('object'):
                b = obj.find('bndbox')
                xmin = float(b.find('xmin').text)
                ymin = float(b.find('ymin').text)
                xmax = float(b.find('xmax').text)
                ymax = float(b.find('ymax').text)
                boxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
            src_img = img_src / (xml_file.stem + '.jpg')
            if not src_img.exists():
                continue
            shutil.copy(src_img, out_img / src_img.name)
            write_label(out_lbl / (xml_file.stem + '.txt'), boxes, w, h)
            n += 1
    write_data_yaml(out, 'rgb')
    return {'数据集': 'DUT Anti-UAV(可见光)', '图像数': n}


# ---------------------------------------------------------- Anti-UAV410 红外
def process_anti_uav410():
    """Anti-UAV410（红外帧 + IR_label.json）——转 YOLO。"""
    unzipped = extract_zip(config.ANTI_UAV410_ZIP, config.TMP_ROOT)
    out = config.OUT_ROOT / 'ir'
    total = 0
    for split in ('train', 'val'):
        seq_dir = unzipped / split
        out_img = out / 'images' / split
        out_lbl = out / 'labels' / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for seq in sorted(seq_dir.iterdir()) if seq_dir.exists() else []:
            if not seq.is_dir():
                continue
            label_json = seq / 'IR_label.json'
            if not label_json.exists():
                continue
            import json
            anno = json.loads(label_json.read_text(encoding='utf-8'))
            exist = anno.get('exist', [])
            gt_rect = anno.get('gt_rect', [])
            frames = sorted(seq.glob('*.jpg'))
            # 按 json 下标与帧序号对齐（000001.jpg 的下标为 0）
            for i, frame in enumerate(frames):
                if i >= len(exist):
                    break
                if not exist[i]:
                    continue
                pred = gt_rect[i] if i < len(gt_rect) else None
                if not pred or len(pred) < 4:
                    continue
                stem = f'{seq.name}_{i:06d}'
                shutil.copy(frame, out_img / (stem + '.jpg'))
                img = cv2.imread(str(frame))
                h, w = img.shape[:2]
                write_label(out_lbl / (stem + '.txt'), [pred[:4]], w, h)
                total += 1
    write_data_yaml(out, 'ir')
    return {'数据集': 'Anti-UAV410(红外)', '图像数': total}


# ------------------------------------------------------------- SIRST-UAVB
def process_sirst():
    """SIRST-UAVB（红外小目标，官方 YOLO 标注）——按 train/val 划分拷贝。"""
    unzipped = extract_zip(config.SIRST_ZIP, config.TMP_ROOT)
    out = config.OUT_ROOT / 'ir_small'
    for split in ('train', 'val'):
        ids = [ln.strip() for ln in (unzipped / f'{split}.txt').read_text().splitlines() if ln.strip()]
        out_img = out / 'images' / split
        out_lbl = out / 'labels' / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for i in ids:
            img = unzipped / 'images' / 'all' / f'{i}.jpg'
            lbl = unzipped / 'labels' / split / f'{i}.txt'
            if img.exists() and lbl.exists():
                shutil.copy(img, out_img / img.name)
                shutil.copy(lbl, out_lbl / lbl.name)
    write_data_yaml(out, 'ir_small')
    n = len(list((out / 'images' / 'train').glob('*'))) + len(list((out / 'images' / 'val').glob('*')))
    return {'数据集': 'SIRST-UAVB(红外小目标)', '图像数': n}


# ------------------------------------------------------------- IRSTD-1k
def _mask_to_boxes(mask):
    """从二值掩码提取前景连通域 bbox（像素坐标）。"""
    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) if mask.ndim == 3 else mask
    _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 2 and h >= 2:
            boxes.append([x, y, w, h])
    return boxes


def process_irstd():
    """IRSTD-1k（红外小目标，掩码 PNG）——从掩码提取 bbox 转 YOLO。"""
    unzipped = extract_zip(config.IRSTD_ZIP, config.TMP_ROOT)
    out = config.OUT_ROOT / 'ir_small'
    img_dir = unzipped / 'IRSTD1k_Img'
    lbl_dir = unzipped / 'IRSTD1k_Label'
    # trainval 再按 8:2 划分 train / val；test 并入 val 作为独立验证
    trainval = [ln.strip() for ln in (unzipped / 'trainval.txt').read_text().splitlines() if ln.strip()]
    test = [ln.strip() for ln in (unzipped / 'test.txt').read_text().splitlines() if ln.strip()]
    split_names = trainval[:int(len(trainval) * 0.8)]
    split_val = trainval[int(len(trainval) * 0.8):] + test
    total = 0
    for split, names in (('train', split_names), ('val', split_val)):
        out_img = out / 'images' / split
        out_lbl = out / 'labels' / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for name in names:
            img_path = img_dir / f'{name}.png'
            lbl_path = lbl_dir / f'{name}.png'
            if not img_path.exists() or not lbl_path.exists():
                continue
            mask = cv2.imread(str(lbl_path), cv2.IMREAD_GRAYSCALE)
            boxes = _mask_to_boxes(mask)
            if not boxes:
                continue
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            # 先写标签，再复制图像
            stem = f'irstd_{name}'
            shutil.copy(img_path, out_img / (stem + '.png'))
            write_label(out_lbl / (stem + '.txt'), boxes, w, h)
            total += 1
    write_data_yaml(out, 'ir_small')
    return {'数据集': 'IRSTD-1k(红外小目标)', '图像数': total}


# ----------------------------------------------------------- Anti-UAV300 双光谱
def process_anti_uav300():
    """Anti-UAV300（红外+可见光成对视频）——抽帧、对齐、生成 rgb/ir/fused 与配对清单。"""
    import json

    out_rgb = config.OUT_ROOT / 'rgb'
    out_ir = config.OUT_ROOT / 'ir'
    out_fused = config.OUT_ROOT / 'fused'
    pairs = []
    counts = {'rgb': 0, 'ir': 0, 'fused': 0}

    def _vis_ok(idx):
        return idx < len(vis_rect) and (vis_exist[idx] if idx < len(vis_exist) else 1) \
            and vis_rect[idx] and len(vis_rect[idx]) >= 4 and vis_rect[idx][2] > 0 and vis_rect[idx][3] > 0

    def _ir_ok(idx):
        return idx < len(ir_rect) and (ir_exist[idx] if idx < len(ir_exist) else 1) \
            and ir_rect[idx] and len(ir_rect[idx]) >= 4 and ir_rect[idx][2] > 0 and ir_rect[idx][3] > 0

    for split in ('train', 'val', 'test'):
        # train -> train, val/test -> val
        target_split = 'train' if split == 'train' else 'val'
        seq_root = config.ANTI_UAV300 / split
        for seq in sorted(seq_root.iterdir()) if seq_root.exists() else []:
            if not seq.is_dir():
                continue
            vis_video = seq / 'visible.mp4'
            ir_video = seq / 'infrared.mp4'
            vis_json = seq / 'visible.json'
            ir_json = seq / 'infrared.json'
            if not (vis_video.exists() and ir_video.exists()):
                continue
            vis_anno = json.loads(vis_json.read_text(encoding='utf-8')) if vis_json.exists() else {}
            ir_anno = json.loads(ir_json.read_text(encoding='utf-8')) if ir_json.exists() else {}

            cap_v = cv2.VideoCapture(str(vis_video))
            cap_i = cv2.VideoCapture(str(ir_video))
            if not (cap_v.isOpened() and cap_i.isOpened()):
                cap_v.release(); cap_i.release()
                continue

            vis_exist = vis_anno.get('exist', [])
            vis_rect = vis_anno.get('gt_rect', [])
            ir_exist = ir_anno.get('exist', [])
            ir_rect = ir_anno.get('gt_rect', [])

            # 双路同时逐帧读取，按 FRAME_STEP 抽帧对齐（下标 idx 即视频帧号）
            idx = 0
            while True:
                ok_v, f_v = cap_v.read()
                ok_i, f_i = cap_i.read()
                if not ok_v or not ok_i:
                    break
                if idx % config.FRAME_STEP == 0:
                    stem = f'{seq.name}_{idx}'
                    vok, iok = _vis_ok(idx), _ir_ok(idx)
                    if vok:
                        r = vis_rect[idx]
                        img_p = out_rgb / 'images' / target_split / (stem + '.jpg')
                        img_p.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(img_p), f_v)
                        write_label(out_rgb / 'labels' / target_split / (stem + '.txt'),
                                    [r[:4]], f_v.shape[1], f_v.shape[0])
                        counts['rgb'] += 1
                    if iok:
                        r = ir_rect[idx]
                        img_p = out_ir / 'images' / target_split / (stem + '.jpg')
                        img_p.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(img_p), f_i)
                        write_label(out_ir / 'labels' / target_split / (stem + '.txt'),
                                    [r[:4]], f_i.shape[1], f_i.shape[0])
                        counts['ir'] += 1
                    # 融合 → fused（红外 resize 到可见光尺寸，标签用可见光坐标）
                    if vok:
                        r = vis_rect[idx]
                        ir_gray = cv2.cvtColor(f_i, cv2.COLOR_BGR2GRAY) if f_i.ndim == 3 else f_i
                        ir_resized = cv2.resize(ir_gray, (f_v.shape[1], f_v.shape[0]))
                        ir_gray3 = cv2.cvtColor(ir_resized, cv2.COLOR_GRAY2BGR)
                        fused = cv2.addWeighted(f_v, config.FUSE_ALPHA, ir_gray3, 1 - config.FUSE_ALPHA, 0)
                        img_p = out_fused / 'images' / target_split / (stem + '.jpg')
                        img_p.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(img_p), fused)
                        write_label(out_fused / 'labels' / target_split / (stem + '.txt'),
                                    [r[:4]], f_v.shape[1], f_v.shape[0])
                        counts['fused'] += 1
                    # 记录像素配对（可见光路径 + 红外路径），供特征级/决策级融合进一步使用
                    if vok and iok:
                        pairs.append((f'rgb/images/{target_split}/{stem}.jpg',
                                      f'ir/images/{target_split}/{stem}.jpg'))
                idx += 1
            cap_v.release(); cap_i.release()

    write_data_yaml(out_rgb, 'rgb')
    write_data_yaml(out_ir, 'ir')
    write_data_yaml(out_fused, 'fused')
    # 写配对清单（相对 data/ 根目录，两列：可见光 红外）
    pairs_file = config.OUT_ROOT / 'pairs.txt'
    with open(pairs_file, 'w', encoding='utf-8') as f:
        f.write('# visible_path  infrared_path（相对 data/ 根目录）\n')
        for vp, ip in pairs:
            f.write(f'{vp} {ip}\n')
    return {'数据集': 'Anti-UAV300(双光谱视频对)', '图像数': counts}


TASKS = {
    'dut': process_dut,
    'anti_uav410': process_anti_uav410,
    'sirst': process_sirst,
    'irstd': process_irstd,
    'anti_uav300': process_anti_uav300,
    'all': None,
}


def main():
    parser = argparse.ArgumentParser(description='双光谱反无人机数据集预处理')
    parser.add_argument('--task', choices=list(TASKS.keys()), default='all',
                        help='处理范围；all 表示全部')
    args = parser.parse_args()

    config.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    config.TMP_ROOT.mkdir(parents=True, exist_ok=True)

    tasks = [TASKS[t] for t in TASKS if args.task == 'all' and TASKS[t]] if args.task == 'all' \
        else [TASKS[args.task]]

    print('=' * 60)
    for fn in tasks:
        try:
            stat = fn()
            print(stat)
        except Exception as e:
            print(f'[跳过] {fn.__name__} 处理失败: {e}')
    print('=' * 60)
    print(f'输出目录: {config.OUT_ROOT}')


if __name__ == '__main__':
    main()
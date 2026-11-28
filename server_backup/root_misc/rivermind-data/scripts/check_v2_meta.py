# -*- coding: utf-8 -*-
"""校验完整 v2 导出产物的完整性与 metadata 语义。

为什么要单独跑这一步：v2 协议的全部主张都建立在 metadata 的 valid_rgb/valid_ir/kind
语义正确之上——如果 valid_* 标错，训练就会把"某模态没有目标"误当成"真实背景"，
论文里关于单模态可见帧的结论随之失效。所以这里逐帧交叉核对：
  1) metadata 的条目数是否等于各 split 的图像数；
  2) kind 分布是否与导出日志一致；
  3) kind=only_ir 的帧，labels/ 必须为空文件且 labels_ir/ 必须非空（反之亦然）；
  4) 不存在 valid_ir=True 却 labels_ir/ 为空的帧（空标注绝不能被当成 IR 真实背景）；
  5) kind=both 的帧，RGB 与 IR 的归一化框中心差有多大——用来佐证两模态像素坐标不共享
     （差得越小越可疑，说明可能又退化成"用可见光标签套红外图"）。
"""
import json
import random
from pathlib import Path

ROOT = Path('/root/rivermind-data/uav_data_v2')
SPLITS = ('train', 'val', 'test')
random.seed(0)


def load_yolo(p: Path):
    """读 YOLO 标注文件；空文件返回 None，否则返回第一个框 (cx, cy, w, h)。"""
    if not p.exists():
        return 'MISSING'
    txt = p.read_text(encoding='utf-8').strip()
    if not txt:
        return None
    parts = txt.split('\n')[0].split()
    return tuple(float(v) for v in parts[1:5])


def main() -> None:
    for split in SPLITS:
        img_dir = ROOT / 'images' / split
        lbl_dir = ROOT / 'labels' / split
        lbl_ir_dir = ROOT / 'labels_ir' / split
        meta_path = ROOT / 'metadata' / f'{split}.json'

        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        # 落盘结构为 {'version': 1, 'split': <split>, 'frames': {stem: {...}}}
        frames = meta.get('frames', meta) if isinstance(meta, dict) else meta
        print(f'===== {split} =====')
        print(f'wrapper keys={sorted(meta.keys()) if isinstance(meta, dict) else type(meta).__name__} '
              f'version={meta.get("version") if isinstance(meta, dict) else None} '
              f'split_field={meta.get("split") if isinstance(meta, dict) else None}')
        print(f'frames type={type(frames).__name__} entries={len(frames)}')

        if isinstance(frames, dict):
            sample_key = next(iter(frames))
            sample = frames[sample_key]
            print(f'sample key={sample_key!r}')
        else:
            sample = frames[0]
        print(f'sample value={json.dumps(sample, ensure_ascii=False)[:400]}')

        items = frames.items() if isinstance(frames, dict) else enumerate(frames)

        n_img = len(list(img_dir.glob('*.jpg')))
        kinds = {}
        bad = []
        combos = {}
        centers_diff = []
        n_checked = 0

        for key, rec in items:
            if not isinstance(rec, dict):
                continue
            stem = rec.get('stem') or rec.get('name') or (key if isinstance(key, str) else None)
            if stem is None:
                continue
            if stem.endswith('.jpg'):
                stem = stem[:-4]
            kind = rec.get('kind')
            vr, vi = rec.get('valid_rgb'), rec.get('valid_ir')
            kinds[kind] = kinds.get(kind, 0) + 1
            combos[(vr, vi)] = combos.get((vr, vi), 0) + 1

            if kind not in ('both', 'only_rgb', 'only_ir', 'background'):
                bad.append(f'{stem}: kind={kind!r}')
                continue

            rgb_box = load_yolo(lbl_dir / f'{stem}.txt')
            ir_box = load_yolo(lbl_ir_dir / f'{stem}.txt')

            if kind == 'only_ir':
                if rgb_box is not None:
                    bad.append(f'{stem}: only_ir 但 labels/ 非空')
                if ir_box in (None, 'MISSING'):
                    bad.append(f'{stem}: only_ir 但 labels_ir/ 空或缺失')
            elif kind == 'only_rgb':
                if ir_box is not None:
                    bad.append(f'{stem}: only_rgb 但 labels_ir/ 非空')
                if rgb_box in (None, 'MISSING'):
                    bad.append(f'{stem}: only_rgb 但 labels/ 空或缺失')
            elif kind == 'both':
                if rgb_box in (None, 'MISSING') or ir_box in (None, 'MISSING'):
                    bad.append(f'{stem}: both 但某侧标注空或缺失')
                elif isinstance(rgb_box, tuple) and isinstance(ir_box, tuple):
                    dx = abs(rgb_box[0] - ir_box[0])
                    dy = abs(rgb_box[1] - ir_box[1])
                    centers_diff.append((dx, dy))

            # valid_* 与标注存在性必须一致：valid=True 却空标注 = 把缺失标注当背景
            if vi and ir_box is None:
                bad.append(f'{stem}: valid_ir=True 但 labels_ir/ 为空')
            if vr and rgb_box is None:
                bad.append(f'{stem}: valid_rgb=True 但 labels/ 为空')

            n_checked += 1

        print(f'images on disk={n_img}  metadata checked={n_checked}')
        print(f'kind 分布={kinds}')
        print(f'(valid_rgb, valid_ir) 组合={combos}')
        if centers_diff:
            n = len(centers_diff)
            mx = sum(d[0] for d in centers_diff) / n
            my = sum(d[1] for d in centers_diff) / n
            mxv = max(d[0] for d in centers_diff)
            print(f'both 帧 RGB vs IR 归一化中心差: n={n} mean|dx|={mx:.4f} mean|dy|={my:.4f} max|dx|={mxv:.4f}')
        print(f'不一致条目数={len(bad)}')
        for b in bad[:10]:
            print(f'  BAD {b}')
    print('META_CHECK_DONE')


if __name__ == '__main__':
    main()
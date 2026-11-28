# -*- coding: utf-8 -*-
"""以人类可读的表格打印 results.csv 的关键指标（服务器无 column，故自带格式化）。

为什么需要它：results.csv 有 65 列，用 cut 取列要反复数编号，极易看错。本脚本固定挑出
论文真正要用的那几列——各头 mAP50-95、fusion_gain_over_rgb/ir，以及 both/only_* 子集分解——
并用 ★ 标出 fuse 头 fitness 最优的 epoch（即 best.pt 对应的那一行）。

用法：
    python show_results.py v2_N0_s0                 # 看最后 15 行
    python show_results.py v2_N0_s0 --all           # 看全部
    python show_results.py v2_N0_s0 --last 40       # 看最后 40 行
    python show_results.py v2_N0_s0 --raw           # 附带 loss 列
"""
import argparse
import csv
from pathlib import Path

RESTEST = Path('/root/rivermind-data/MutilModel_3485988898/ResTest')

# (显示名, CSV 列名, 显示宽度)
COLS = [
    ('epoch',        'epoch',                                         5),
    ('mAP50-95',     'metrics/mAP50-95(B)',                           9),
    ('rgb',          'metrics/rgb/metrics/mAP50-95(B)',               8),
    ('ir',           'metrics/ir/metrics/mAP50-95(B)',                8),
    ('fuse',         'metrics/fuse/metrics/mAP50-95(B)',              8),
    ('gain_rgb',     'metrics/fusion_gain_over_rgb',                  9),
    ('gain_ir',      'metrics/fusion_gain_over_ir',                   9),
    ('fuse_both',    'metrics/subset/fuse/both/metrics/mAP50-95(B)',  10),
    ('fuse_oRGB',    'metrics/subset/fuse/only_rgb/metrics/mAP50-95(B)', 10),
    ('rgb_oRGB',     'metrics/subset/rgb/only_rgb/metrics/mAP50-95(B)',  10),
    ('ir_oIR',       'metrics/subset/ir/only_ir/metrics/mAP50-95(B)',    9),
]

RAW_COLS = [
    ('box_fuse',  'train/box_loss_fuse',   9),
    ('cls_fuse',  'train/cls_loss_fuse',   9),
    ('dfl_fuse',  'train/dfl_loss_fuse',   9),
    ('lr_pg0',    'lr/pg0',                9),
]

FITNESS_COL = 'metrics/fuse/fitness'


def fmt(v, width):
    if v is None or v == '':
        return '-'.rjust(width)
    try:
        f = float(v)
    except ValueError:
        return str(v)[:width].rjust(width)
    return f'{f:>{width}.4f}' if abs(f) < 1000 else f'{f:>{width}.3e}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='run 名（如 v2_N0_s0）或 results.csv 的完整路径')
    ap.add_argument('--last', type=int, default=15)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--raw', action='store_true', help='附带 fuse 头 loss 与学习率')
    args = ap.parse_args()

    p = Path(args.run)
    if not p.exists():
        p = RESTEST / args.run / 'results.csv'
    if not p.exists():
        print(f'NOT FOUND: {p}')
        return

    with p.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f'{p}: 只有表头，还没有完成的 epoch（训练刚开始或第一轮未结束）')
        return

    # best epoch：按 fuse 头 fitness 取最大
    best_epoch = None
    try:
        best_epoch = max(rows, key=lambda r: float(r.get(FITNESS_COL) or 'nan'))['epoch']
    except (ValueError, KeyError):
        pass

    cols = COLS + (RAW_COLS if args.raw else [])
    show = rows if args.all else rows[-args.last:]

    print(f'file={p}')
    print(f'epochs_done={len(rows)}  best_epoch(fuse fitness)={best_epoch}')
    print()
    header = ' '.join(name.rjust(w) for name, _, w in cols)
    print(header)
    print('-' * len(header))
    for r in show:
        line = ' '.join(fmt(r.get(key), w) for _, key, w in cols)
        if best_epoch is not None and r.get('epoch') == best_epoch:
            line += '  ★'
        print(line)

    last = rows[-1]
    print()
    print('最新一行的增益（>0 表示融合优于单模态）：')
    for label, key in (('gain_over_rgb', 'metrics/fusion_gain_over_rgb'),
                       ('gain_over_ir', 'metrics/fusion_gain_over_ir')):
        print(f'  {label:14s} = {last.get(key, "-")}')
    print('TABLE_DONE')


if __name__ == '__main__':
    main()
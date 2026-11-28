# -*- coding: utf-8 -*-
"""双光谱反无人机检测模型微调、跨库评估与端侧导出脚本。

与 preprocess.py 配套。本课题不自建数据集，全部训练与评估均使用现成
公开反无人机数据集，对应文档 7.5 节的「任务分层」与「泛化评估」两步：

    任务分层  —— 检测类公开集训练/评估检测头（rgb / ir / fused / ir_small）；
                 跟踪序列的鸟机时序判别与轨迹关联不在本脚本范围。
    泛化评估  —— 各模态训练完成后，用 --eval-cross 在其余公开集上交叉验证，
                 刻画模型在不同模态、尺度与背景下的泛化边界。

单模态与图像级融合（fused 由 preprocess.py 生成）均可直接由 YOLO 训练；
特征级/决策级双光谱融合需改造检测头，本脚本在 --modal dual 处给出说明。

用法示例（在项目根目录执行，需先完成 python scripts\\preprocess.py --task all）：

    # 可见光基线（DUT + Anti-UAV300 可见光帧）
    python scripts\\finetune.py --modal rgb

    # 红外基线（Anti-UAV410 + Anti-UAV300 红外帧）
    python scripts\\finetune.py --modal ir

    # 双光谱图像级融合基线
    python scripts\\finetune.py --modal fused

    # 红外小目标增强（提升弱小点目标召回）
    python scripts\\finetune.py --modal ir_small

    # 在本模态验证集上评估 best.pt
    python scripts\\finetune.py --modal ir --eval

    # 跨数据集泛化评估（在全部公开集上交叉验证）
    python scripts\\finetune.py --modal ir --eval-cross

    # 导出 ONNX（FP16）供 RK3588 端侧部署
    python scripts\\finetune.py --modal fused --export

依赖：pip install ultralytics
"""
import argparse
import sys
from pathlib import Path

import config

try:
    import torch
    from ultralytics import YOLO
except ImportError as e:
    sys.exit(f'缺少依赖：{e}\n请先执行  pip install ultralytics')


# 模态 -> 预处理产出的 data yaml（相对 data/ 根目录）
MODAL_YAML = {
    'rgb': 'rgb/rgb.yaml',
    'ir': 'ir/ir.yaml',
    'fused': 'fused/fused.yaml',
    'ir_small': 'ir_small/ir_small.yaml',
}


def resolve_device(device):
    """无 CUDA 或指定 GPU 不可用时回退 cpu。"""
    if not torch.cuda.is_available():
        print('[设备] CUDA 不可用，回退 CPU')
        return 'cpu'
    if isinstance(device, int) and device >= torch.cuda.device_count():
        print(f'[设备] GPU {device} 不存在，回退 cuda:0')
        return 0
    return device


def data_yaml_path(modal: str) -> Path:
    y = config.OUT_ROOT / MODAL_YAML[modal]
    if not y.exists():
        sys.exit(f'[缺少预处理数据] 未找到 {y}\n请先执行  python scripts\\preprocess.py --task all')
    return y


def best_weights(modal: str, weights: str) -> str:
    """评估/导出时的默认权重：runs/<modal>_train/weights/best.pt。"""
    if weights:
        return weights
    cand = config.RUNS_ROOT / f'{modal}_train' / 'weights' / 'best.pt'
    if cand.exists():
        return str(cand)
    sys.exit(f'[缺少权重] 未找到 {cand}\n请先执行  python scripts\\finetune.py --modal {modal} 完成训练，'
             f'或用 --weights 显式指定')


def run_train(modal: str, weights: str, override: dict):
    data = data_yaml_path(modal)
    init = weights or config.BASE_WEIGHTS
    device = resolve_device(config.DEVICE)

    print(f'[训练] 模态={modal} 数据={data} 起始权重={init} 设备={device}')

    model = YOLO(init)
    kwargs = dict(
        data=str(data),
        epochs=config.EPOCHS,
        imgsz=config.IMG_SIZE,
        batch=config.BATCH,
        device=device,
        workers=config.WORKERS,
        patience=config.PATIENCE,
        lr0=config.LR0,
        project=str(config.RUNS_ROOT),
        name=f'{modal}_train',
        exist_ok=True,
    )
    kwargs.update(override)
    model.train(**kwargs)

    best = config.RUNS_ROOT / f'{modal}_train' / 'weights' / 'best.pt'
    print(f'[完成] 最佳权重：{best}')
    return best


def run_eval(modal: str, weights: str, cross: bool):
    """在本模态验证集（cross=False）或全部公开集（cross=True）上评估。"""
    init = best_weights(modal, weights)
    model = YOLO(init)
    device = resolve_device(config.DEVICE)

    targets = list(MODAL_YAML.keys()) if cross else [modal]
    print(f'[评估] 权重={init} 目标集={targets} 设备={device}')
    for m in targets:
        y = data_yaml_path(m)
        print(f'--- {m}: {y} ---')
        metrics = model.val(data=str(y), imgsz=config.IMG_SIZE, device=device,
                            project=str(config.RUNS_ROOT), name=f'eval_{modal}_on_{m}',
                            exist_ok=True)
        print(f'[{m}] mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}')


def run_export(modal: str, weights: str):
    """导出 ONNX（FP16/INT8）供 RK3588 部署，并给出 rknn 转换提示。"""
    best = best_weights(modal, weights)

    model = YOLO(best)
    kwargs = dict(
        format=config.EXPORT_FORMAT,
        imgsz=config.EXPORT_IMGSZ,
        half=config.EXPORT_HALF,
        int8=config.EXPORT_INT8,
        simplify=True,
    )
    if config.EXPORT_FORMAT == 'onnx':
        kwargs['opset'] = 12
    out = model.export(**kwargs)
    print(f'[导出] {out}')

    print(f'\n[rknn 转换提示] 将上面的 .onnx 拷贝到装有 rknn-toolkit2 的环境（x86 Ubuntu 或 RK3588 板端），')
    print('    按 rknn.config → rknn.load_onnx → rknn.build(do_quantization=...) → rknn.export_rknn 流程转换；')
    print(f'    目标平台: {config.RKNN_PLATFORM}；INT8 量化标定集可复用 data/{modal}/images/val')
    return out


def main():
    p = argparse.ArgumentParser(description='双光谱反无人机检测微调、评估与导出')
    p.add_argument('--modal', choices=list(MODAL_YAML.keys()) + ['dual'],
                   default='fused', help='模态：rgb/ir/fused/ir_small，或 dual（接口说明）')
    p.add_argument('--weights', default='',
                   help='起始权重（训练默认基线权重；评估/导出默认 best.pt）')
    p.add_argument('--eval', action='store_true', help='在本模态验证集上评估')
    p.add_argument('--eval-cross', action='store_true', help='在全部公开集上交叉评估泛化能力')
    p.add_argument('--export', action='store_true', help='导出 ONNX 供 RK3588 部署')
    p.add_argument('--epochs', type=int, default=None, help='覆盖训练轮数')
    p.add_argument('--batch', type=int, default=None, help='覆盖批大小')
    p.add_argument('--img-size', type=int, default=None, help='覆盖输入尺寸')
    args = p.parse_args()

    if args.modal == 'dual':
        print('[说明] 特征级/决策级双光谱融合需改造 YOLO 检测头（双流编码 + 融合层），'
              '不属于标准 YOLO 训练接口。')
        print('       图像级双光谱融合已由 preprocess.py 生成 fused 数据集，'
              '可直接用  --modal fused 训练；')
        print('       特征级融合的 PairedDataset 可由 data/pairs.txt 驱动，'
              '需在自定义训练脚本中实现，本脚本仅负责单模态与图像级融合基线。')
        return

    if args.eval or args.eval_cross:
        run_eval(args.modal, args.weights, cross=args.eval_cross)
        return

    if args.export:
        run_export(args.modal, args.weights)
        return

    override = {}
    if args.epochs is not None:
        override['epochs'] = args.epochs
    if args.batch is not None:
        override['batch'] = args.batch
    if args.img_size is not None:
        override['imgsz'] = args.img_size

    run_train(args.modal, args.weights, override)


if __name__ == '__main__':
    main()
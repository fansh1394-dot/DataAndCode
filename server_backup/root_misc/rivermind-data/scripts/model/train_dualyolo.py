# -*- coding: utf-8 -*-
"""双流检测网络训练（清单#8；报告 13.5 节，扩展自 finetune.py）。

损失：WIoU + 小目标尺度加权；
数据：DUT(RGB单模) : IR(Anti-UAV410+SIRST-UAVB+IRSTD-1k单模) : Anti-UAV300(双谱)
      = 1:1:2 混合采样；增强：DualSpecAugment（模态 dropout + 平移扰动）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

from model.model_dualyolo import build_dualyolo
from data.augment_dualspec import DualSpecAugment


def build_mixdataset():
    """构建 1:1:2 混合采样清单。

    TODO: 单模态样本另一模态填零张量（走 dropout 路径）；
          双谱样本从 config.OUT_ROOT / 'pairs.txt' 取配对帧
    TODO: 训练/验证划分沿用各数据集官方划分
    """
    raise NotImplementedError


def wiou_loss(pred_boxes, target_boxes, weight_scale: float = 2.0):
    """WIoU + 小目标尺度加权（目标面积越小权重越大）。"""
    raise NotImplementedError


def train(args):
    """主训练循环。

    TODO: 超参从 config 读取（EPOCHS/BATCH/LR0/PATIENCE/DEVICE），
          输出目录写 config.RUNS_ROOT
    TODO: 每 epoch 在 Anti-UAV300 验证集评 mAP50，同时评
          "模态缺失"条件下的召回保持率（退化鲁棒性是创新点一的核心证据）
    """
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == '__main__':
    main()

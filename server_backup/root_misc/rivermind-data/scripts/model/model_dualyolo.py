# -*- coding: utf-8 -*-
"""双流 YOLOv8n-Gate 检测网络（清单#7；报告 6.4、12.2、13.5 节，创新点一）。

结构：可见光/红外双骨干共享检测头；
浅层 P2/P3 门控双向融合（SE 式逐像素加权），深层 P4/P5 通道拼接 + 1x1 压缩；
保留 P2 高分辨率检测头覆盖 3-10 px 弱小目标。
融合模块参数量控制在 0.3 M 以内，全部算子 RKNN 兼容。
"""
import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    """P2/P3 门控融合：w = sigmoid(GAP(cat(a,b)))，输出 w*a + (1-w)*b。

    TODO: 门控分支两条 1x1 conv；forward 返回 (fused, w)
    TODO: w 供 explain_out 可解释输出与退化监测使用
    """

    def __init__(self, ch: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, rgb_feat, ir_feat):
        raise NotImplementedError


class ConcatFusion(nn.Module):
    """P4/P5 深层融合：通道拼接 + 1x1 卷积压缩回原通道数。"""

    def __init__(self, ch: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, rgb_feat, ir_feat):
        raise NotImplementedError


class DualStreamYOLO(nn.Module):
    """双流主干 + P2 检测头。

    TODO: 骨干复用 yolov8n 的 Conv/C2f 结构，两个分支均从 BASE_WEIGHTS 加载预训练
    TODO: ir 分支输入为按外参重采样到可见光坐标系的红灰度图（3 通道复制）
    TODO: forward(rgb, ir, qreg=1.0)——qreg < 0.3 时 ir 分支置零（推理期降级路径）
    """

    def __init__(self, n_classes: int = 1):
        super().__init__()
        raise NotImplementedError

    def forward(self, rgb, ir, qreg: float = 1.0):
        raise NotImplementedError


def build_dualyolo(weights: str = None, n_classes: int = 1) -> DualStreamYOLO:
    """构造网络并加载基线权重（可选）。"""
    raise NotImplementedError

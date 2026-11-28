# -*- coding: utf-8 -*-
"""鸟机判别器（清单#10；报告 5.3、6.5 节，创新点二）。

外观分支 ShuffleNetV2-0.5x（双谱小图输入）+ 时序分支 GRU，
输出三态开放集判别：无人机 / 鸟类 / 未知。
目标像素不足时外观线索失效，靠运动模式（扑翼频率、加速度）仍可判别。
"""
import torch
import torch.nn as nn


class AppearanceHead(nn.Module):
    """双谱裁剪小图 (3+3 通道) → ShuffleNetV2-0.5x → 128 维嵌入。"""

    def forward(self, rgb_patch, ir_patch):
        raise NotImplementedError


class MotionHead(nn.Module):
    """GRU 输入 [尺度膨胀率, 角速度, 纵横比, 亮度] 时序特征，窗口 16 帧。"""

    def forward(self, feat_seq):
        raise NotImplementedError


class BirdDroneDiscriminator(nn.Module):
    """外观 + 时序特征拼接 → 三分类 logits。

    TODO: 开放集规则：max_softmax < OPEN_THR 时输出"未知"，
          而非强行归入无人机或鸟类（报告 5.3 的要求）
    """

    OPEN_THR = 0.6

    def forward(self, rgb_patch, ir_patch, feat_seq):
        raise NotImplementedError

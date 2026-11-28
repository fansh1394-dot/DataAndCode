# -*- coding: utf-8 -*-
"""知识蒸馏（清单#9；报告 12.3.3 节）。

教师：YOLOv8s 双流版（同结构放大、精度优先）；学生：DualStreamYOLO(n)。
损失 = 硬标签检测损失 + 软标签 KL + P2/P3 特征对齐损失。
"""
import torch


class DistillTrainer:
    """教师冻结、只训学生。

    TODO: lambda_feat 随 epoch 从 0 线性升到目标值（先学语义再对齐浅层细节）
    """

    def __init__(self, teacher, student, lambda_hard=1.0, lambda_soft=0.5, lambda_feat=0.3):
        raise NotImplementedError

    def train_epoch(self, loader):
        raise NotImplementedError

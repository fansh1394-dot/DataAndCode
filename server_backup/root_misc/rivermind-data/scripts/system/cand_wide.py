# -*- coding: utf-8 -*-
"""广角值守候选生成（清单#14；报告 6.1、6.2 节）。

MOG2 背景 + 三帧差分 + 连通域输出运动 ROI；
时间过滤剔除闪烁与固定扰动；可选低阈值(0.15)轻量 YOLO 复核跳级。
"""
import cv2
import numpy as np


class CandidateGenerator:
    """TODO: MOG2(history=300, varThreshold=25) 学习率 -1 自动
    TODO: 连通域面积过滤 [4, 2000] px、宽高比 < 5（滤线状噪声）
    TODO: 同一 ROI 连续 N=3 帧出现才升级为候选（时间一致性）
    TODO: 传入 detect_model 时以 conf=0.15 复核，高置信候选直接跳级确认
    """

    def __init__(self, detect_model=None):
        raise NotImplementedError

    def update(self, wide_frame: np.ndarray):
        """返回候选列表 [(cx, cy, w, h, score), ...]。"""
        raise NotImplementedError

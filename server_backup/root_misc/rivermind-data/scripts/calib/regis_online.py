# -*- coding: utf-8 -*-
"""在线配准与质量评估（清单#3；报告 5.2、6.3 节）。

静态外参 + 在线微校正（特征点/ECC），输出配准质量分数 qreg ∈ [0,1]，
作为 det_fusion_infer 融合/降级决策的输入（创新点一推理侧）。
"""
import cv2
import numpy as np

# 与报告 6.4 节一致的融合策略阈值
QREG_FEAT = 0.6      # >= 0.6 特征级融合
QREG_DECISION = 0.3   # 0.3-0.6 决策级；< 0.3 单模态


def init_reference(ir_frame: np.ndarray) -> np.ndarray:
    """登记初始参考帧（云台稳定状态下采集）。"""
    raise NotImplementedError


def estimate_transform(ref: np.ndarray, ir_frame: np.ndarray) -> tuple:
    """估计当前红外帧到参考帧的修正变换，返回 (H, inlier_ratio, residual_px)。

    TODO: SIFT 匹配 + RANSAC 求 H；内点数 < 20 时退化 ECC（findTransformECC）
    """
    raise NotImplementedError


def compute_qreg(inlier_ratio: float, residual_px: float) -> float:
    """综合内点率与残差计算质量分数。

    TODO: qreg = clip(inlier_ratio * exp(-residual_px / 3.0), 0, 1)
    """
    raise NotImplementedError


class OnlineRegistrator:
    """滑动维护参考帧的在线配准器。

    TODO: qreg 连续 3 帧低于 QREG_DECISION 时置 degraded=True，
          供主循环触发模态退化事件与降级路径
    """

    def __init__(self):
        self.ref = None
        self.qreg = 1.0
        self.degraded = False

    def update(self, ir_frame: np.ndarray) -> float:
        """输入新红外帧，返回当前 qreg。"""
        raise NotImplementedError

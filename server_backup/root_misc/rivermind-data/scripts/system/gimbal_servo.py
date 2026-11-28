# -*- coding: utf-8 -*-
"""检测驱动视觉伺服（清单#18；报告 6.6、13.6 节）。

误差源：融合框中心相对画面中心；P 控制 → 云台角速度。
死区 0.5°、限幅 30°/s，靠近中心自动降增益防振荡；
qreg 低时改用更稳单模态的框中心作误差源。
"""


class GimbalServo:
    Kp = 8.0            # deg/s per deg，联调时标定
    DEAD_ZONE = 0.5     # deg
    MAX_RATE = 30.0     # deg/s

    def __init__(self, gimbal, intrinsics):
        """intrinsics 用于像素误差到角度误差的换算 (u-cx)/fx。"""
        raise NotImplementedError

    def step(self, box_center, frame_shape) -> bool:
        """输入当前目标框中心，下发云台速度指令；返回是否已入死区。"""
        raise NotImplementedError

# -*- coding: utf-8 -*-
"""二轴舵机云台驱动（清单#12；报告 13.4 节）。

组合A硬件：20kg 舵机二轴支架 + PCA9685（16 路 PWM）。
方位行程默认限 ±150° 防绞线。无编码器回读时按指令脉宽 +
速度积分做开环估计，误差计入 angle_solve 的不确定度预算。
"""
import time


class GimbalDriver:
    """PCA9685 舵机云台抽象。

    TODO: __init__(pca, ch_pan=0, ch_tilt=1, az_limits=(-150, 150), el_limits=(-20, 70))
    TODO: move_abs(az, el)——角度转脉宽（500-2500 us）下发指令并记录 t_cmd
    TODO: read_angle()——返回 (az, el, t_cmd) 开环估计值
    TODO: wait_settle(tolerance_deg=0.5, timeout=1.0)——等运动到位（13.4 指向延迟标定值）
    TODO: home()——回到现场标定的 pan0/tilt0 零位
    """

    def __init__(self):
        raise NotImplementedError

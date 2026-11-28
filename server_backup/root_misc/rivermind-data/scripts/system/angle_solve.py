# -*- coding: utf-8 -*-
"""方位俯仰解算（清单#19；报告 6.7 节）。

Az = Az_mount + pan + arctan((u - cx) / fx)
El = El_mount + tilt + arctan((v - cy) / fy)
误差预算 = 云台零位 + 安装倾角 + 开环估计 + 延迟残差，输出必须带误差区间。
"""


class AngleSolver:
    """TODO: __init__(intrinsics_yaml, mount_yaml)——安装偏角由现场标定写入
    TODO: solve(uv, pan, tilt) -> (az_deg, el_deg, sigma_az, sigma_el)
    TODO: 定期用远处已知地标复核零位（报告 9.3 的运维项）
    """

    def solve(self, uv, pan, tilt):
        raise NotImplementedError

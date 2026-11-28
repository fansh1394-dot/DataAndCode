# -*- coding: utf-8 -*-
"""栅格扫描规划（清单#15；报告 6.1、13.6 节）。

方位步进 ≤ 红外视场的 80%（256 热像 9 mm 镜头 HFOV 约 29° → 步进 23°），
俯仰 3 层（15°/30°/45°）覆盖近场高度带；蛇形排列减少空行程。
"""


def build_scan_table(az_range=(-150, 150), el_layers=(15, 30, 45), hfov_ir=29.0):
    """生成扫描航点表 [(az, el), ...]。

    TODO: 步进 = 0.8 * hfov_ir；层内蛇形、层间就近衔接
    """
    raise NotImplementedError


class SearchPlanner:
    """TODO: next() 返回下一航点；report_no_target() 推进航点
    TODO: 每个航点停稳后驻留 0.5 s，采 5-15 帧给候选生成（报告 13.6）
    """

    def next(self):
        raise NotImplementedError

    def report_no_target(self):
        raise NotImplementedError

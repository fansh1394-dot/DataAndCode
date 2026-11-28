# -*- coding: utf-8 -*-
"""双相机同步采集（清单#13；报告 9.1、13.4 节）。

USB 带宽不足以同时跑 4K+256 高帧率时降级为可见光 1080p/25。
时间戳对齐：取帧即打 t_mono；云台角由指令时间 + 角速度外推。
"""
from dataclasses import dataclass


@dataclass
class SyncedFrame:
    t: float           # 单调时钟时间戳
    rgb: object        # np.ndarray 或 None（采集失败时）
    ir: object
    pan: float         # 外推后的云台方位
    tilt: float
    sync_ok: bool      # 双谱时间差是否满足融合要求


class DualCapture:
    """双相机采集线程 + 时间对齐。

    TODO: 两个 VideoCapture 各自后台线程维护最新帧；read() 按 ir 帧时间取最近 rgb
    TODO: |Δt| > 20 ms 时 sync_ok=False，下游走决策级融合
    TODO: 云台角外推：pan(t) = pan_cmd + omega * (t - t_cmd)
    """

    def read(self) -> SyncedFrame:
        raise NotImplementedError

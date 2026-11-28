# -*- coding: utf-8 -*-
"""角度域多目标跟踪（清单#17；报告 6.6 节）。

ByteTrack 式级联匹配 + 卡尔曼滤波；状态向量
(方位, 俯仰, 角速度, 框尺度, 尺度膨胀率, 类别概率)。
失锁两级：短时局部窗加密检测；长时回搜索态 + 外观重识别恢复 ID。
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    track_id: int
    state: np.ndarray           # 6 维状态向量
    cov: np.ndarray
    history: list = field(default_factory=list)
    appearance: object = None   # 双谱外观嵌入（重识别用）
    status: str = 'tentative'   # tentative | active | lost


class TrackManager:
    """TODO: predict(dt)——卡尔曼匀角速模型外推
    TODO: associate(dets)——关联代价 = 角度距离 + IoU + 外观嵌入 + 类别一致性，
          高低置信两轮级联匹配（匈牙利，scipy.optimize.linear_sum_assignment）
    TODO: 尺度膨胀率 = d(log 框面积)/dt，滑动窗最小二乘估计
    TODO: lost 保持 5 s 后删除；恢复关联校验外观嵌入，
          避免把鸟类误接入无人机航迹（报告 6.6 的硬性要求）
    """

    def update(self, detections, t_now: float):
        """输入本帧检测，返回活跃轨迹列表。"""
        raise NotImplementedError

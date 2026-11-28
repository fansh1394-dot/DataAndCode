# -*- coding: utf-8 -*-
"""角度域威胁评估与告警（清单#20；报告 5.4、6.7、6.8 节，创新点三）。

角度围栏：保护区几何（跑道中心线、进近走廊）投影为站点视角的
方位扇区 × 俯仰带分层警戒；逼近趋势：尺度膨胀率 + 角速度三态判别；
四级风险引擎 + 事件录像（触发前 10 s 起录）。
"""
from dataclasses import dataclass
from enum import IntEnum


class RiskLevel(IntEnum):
    INFO = 0
    WATCH = 1
    ALERT = 2
    CRITICAL = 3


@dataclass
class AngleFence:
    """站点视角角度围栏。

    TODO: 由保护区方位角清单 + 站点位置生成扇区表（扇区边界、层级）
    TODO: hit_level(az, el) -> RiskLevel
    """

    def hit_level(self, az, el) -> RiskLevel:
        raise NotImplementedError


def approach_trend(scale_expansion: float, angvel: float) -> str:
    """三态逼近判别（报告 5.4）。

    膨胀率 > 阈值且角速度增大 -> 'approach'；
    膨胀率 ≈ 0 -> 'tangent'；膨胀率 < -阈值 -> 'recede'。
    """
    raise NotImplementedError


class RiskEngine:
    """TODO: evaluate(track, fence) -> (RiskLevel, actions, record_window)
    TODO: 规则参数外置 JSON 可配置，不预设处置权限（报告 6.8 合规要求）
    TODO: 告警附带尺寸先验粗略档位（近/中/远）并标注不确定度
    """

    def evaluate(self, track, fence):
        raise NotImplementedError

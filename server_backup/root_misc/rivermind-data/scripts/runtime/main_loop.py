# -*- coding: utf-8 -*-
"""事件驱动主循环（清单#21；报告 10.1 节）。

三态状态机 SEARCH → CONFIRM → TRACK，每环节允许空输出；
伪代码步骤：CandidateUpdate → AimAndSettle → DualDetect →
TrackUpdate → AngleThreat → RiskUpdate。
"""
import time


class SystemState:
    SEARCH = 'search'
    CONFIRM = 'confirm'
    TRACK = 'track'


class MainLoop:
    """组装全部在线模块并驱动状态机。

    TODO: __init__ 依次构建：CandidateGenerator / SearchPlanner / GimbalDriver /
          DualCapture / OnlineRegistrator / FusionInfer / TrackManager /
          GimbalServo / AngleSolver / RiskEngine / EvidenceLogger
    TODO: SEARCH——扫描表航点驻留检测，出候选转 CONFIRM
    TODO: CONFIRM——云台指向候选角，wait_settle 后双谱检测；
          可靠目标转 TRACK，确认失败则回 SEARCH
    TODO: TRACK——视觉伺服 + 航迹维护；短时失锁局部窗加密检测，
          长时失锁回 SEARCH（保留轨迹 5 s 供重识别恢复）
    TODO: 每帧证据写 explain_out.EvidenceLogger；告警触发事件录像
    """

    def __init__(self):
        raise NotImplementedError

    def run(self):
        raise NotImplementedError

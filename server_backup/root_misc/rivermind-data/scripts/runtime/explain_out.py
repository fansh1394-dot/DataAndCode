# -*- coding: utf-8 -*-
"""可解释证据链输出（清单#22；报告 10.2 节）。

每目标记录：双谱小窗、各模态概率、融合权重、qreg、过去数秒轨迹、
鸟机判别依据、围栏命中层级与逼近趋势、风险规则命中项。
"""
import json


class EvidenceLogger:
    """按轨迹记录证据并 JSONL 落盘（对接 9.2 节事件消息格式）。

    TODO: on_frame(track_id, frame_ev)——各模块每帧调用写入
    TODO: on_decision(track_id, rule_hits)——风险引擎命中项写入
    TODO: flush()——追加写 evidence.jsonl，供回放与人工复核
    """

    def flush(self):
        raise NotImplementedError

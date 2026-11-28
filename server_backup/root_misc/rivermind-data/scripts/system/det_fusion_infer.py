# -*- coding: utf-8 -*-
"""在线双谱检测推理（清单#16；报告 6.4 节，创新点一推理侧）。

qreg >= 0.6   特征级融合（双流网络前向）
qreg 0.3-0.6  单模态各自检测 + 决策级融合（置信加权）
qreg < 0.3    仅可见光单模态
任一模态退化时显式输出降级标志，接入风险分级链路。
"""
from dataclasses import dataclass

from calib.regis_online import OnlineRegistrator, QREG_FEAT, QREG_DECISION


@dataclass
class Detection:
    box: tuple        # (x, y, w, h) 像素
    conf: float
    modality: str     # 'fusion' | 'rgb' | 'ir' | 'decision'
    gate_w: float     # 门控权重（可解释输出用）


class FusionInfer:
    """TODO: __init__(dualyolo, single_det, registrator)

    TODO: detect(frame) 主路径：
          qreg >= QREG_FEAT -> dualyolo(rgb, ir, qreg)
          QREG_DECISION <= qreg < QREG_FEAT -> 两单模态检测 + 置信加权合并
          qreg < QREG_DECISION -> 仅 rgb 检测，置 degraded=True
    """

    def detect(self, frame):
        raise NotImplementedError

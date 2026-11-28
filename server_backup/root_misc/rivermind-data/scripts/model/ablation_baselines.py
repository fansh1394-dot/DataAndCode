# -*- coding: utf-8 -*-
"""消融基线配置（清单#11；报告 7.3 节）。

统一训练超参下对比，验证门控融合与模态鲁棒训练各自的贡献：
单RGB / 单IR / 早融合(图像级) / 双流无门控(纯拼接) / 双流无dropout / 完整版。
"""
from dataclasses import dataclass


@dataclass
class BaselineCfg:
    name: str
    modal: str               # 'rgb' | 'ir' | 'both'
    fusion: str              # 'early' | 'gate' | 'concat'
    modality_dropout: bool


BASELINES = [
    BaselineCfg('rgb-only',     'rgb',  'gate',   False),
    BaselineCfg('ir-only',      'ir',   'gate',   False),
    BaselineCfg('early-fusion', 'both', 'early',  False),
    BaselineCfg('dual-concat',  'both', 'concat', False),
    BaselineCfg('dual-gate',    'both', 'gate',   False),
    BaselineCfg('full',         'both', 'gate',   True),
]


def run_all():
    """按 BASELINES 逐个构建变体网络并训练。

    TODO: 结果汇总表（mAP50 / 退化召回保持率 / 参数量 / GFLOPs）
          写入 config.RUNS_ROOT / 'ablation'
    """
    raise NotImplementedError

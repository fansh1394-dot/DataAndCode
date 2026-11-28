# -*- coding: utf-8 -*-
"""统一评测基准（清单#24；报告 7.3、7.4 节）。

检测：mAP50/50-95、退化条件召回保持率（模态缺失/错位注入）、ECE；
跟踪：MOTA/IDF1、ID 切换密度、失锁重捕获时延；
系统：逼近趋势三态判别准确率、角度误差、72 h 连续运行漂移曲线。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def inject_degradation(rgb, ir, mode: str):
    """模态退化注入：mode ∈ {rgb_drop, ir_drop, ir_shift8, low_light}。"""
    raise NotImplementedError


def eval_detection(model, val_set):
    """正常 + 4 种退化条件下的 mAP50 与召回保持率表格。"""
    raise NotImplementedError


def eval_calibration(model, val_set):
    """可靠性图 + ECE（不确定性与真实错误的相关性，报告 7.4）。"""
    raise NotImplementedError


def eval_tracking(tracker, sequences):
    """MOTA / IDF1 / ID 切换密度 / 重捕获时延。

    TODO: 失锁由人为丢帧与遮挡注入制造，标注恢复时刻算时延
    """
    raise NotImplementedError


def eval_trend_angle(sequences, ground_truth):
    """逼近三态判别准确率；方位俯仰误差 vs 零位标定复核。"""
    raise NotImplementedError


def drift_curve_72h(log_dir: Path):
    """从长期运行日志聚合 mAP/虚警率随时间漂移曲线（报告 12.1 主张的验证）。"""
    raise NotImplementedError

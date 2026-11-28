# -*- coding: utf-8 -*-
"""RK3588 端侧部署（清单#23；报告 12.6-12.8 节，扩展 finetune.py 导出段）。

ONNX → RKNN，PTQ INT8（校准集 200-500 帧覆盖昼夜），检测头敏感层保 FP16；
端侧三线程流水线（采集 / 推理 / 叠加可视化）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def export_onnx(model, imgsz: int = 640) -> Path:
    """torch.onnx.export，config.EXPORT_HALF 控制 FP16。

    TODO: 导出前把训练专用算子替换为 RKNN 兼容实现（WIoU 仅训练期用）
    """
    raise NotImplementedError


def build_calibration_set(n: int = 300) -> list:
    """从 Anti-UAV300 / DUT 验证集分层抽帧，覆盖昼夜与天气条件。"""
    raise NotImplementedError


def convert_rknn(onnx_path: Path) -> Path:
    """rknn.config(mean_value, std_value, target_platform='rk3588')。

    TODO: config.EXPORT_INT8 为 True 时 load_calibration 启用 PTQ
    TODO: 输出逐层量化报告，余弦相似度 < 0.95 的层回退 FP16（检测头敏感层）
    """
    raise NotImplementedError


def bench_rknn(rknn_path: Path):
    """端侧验证（报告 12.8 验证表）：推理延迟、NPU 占用、
    INT8 与浮点模型的 mAP50 差值。"""
    raise NotImplementedError
